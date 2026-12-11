"""Cross-encoder re-ranker, plus fine-tuning with hard negatives.

Bi-encoder (Day 14):  question -> vector,  answer -> vector,  score = cosine.   Answers are embedded once, offline,
                       so searching 27k answers takes ~1 ms. But question and answer never "see" each other.
Cross-encoder:        [CLS] question [SEP] answer [SEP] -> transformer -> one relevance score.
                       Every word of the question can attend to every word of the answer: much more accurate,
                       but it must run once per (question, answer) pair, so it can only re-score a shortlist.
"""
import math
import random
import time

import torch
import torch.nn.functional as F

PRETRAINED_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name=PRETRAINED_RERANKER, max_length=256, device=None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.max_length = max_length
        self.name = model_name

    def _logits(self, queries, docs):
        enc = self.tokenizer(list(queries), list(docs), truncation="only_second", max_length=self.max_length,
                             padding=True, return_tensors="pt").to(self.device)
        out = self.model(**enc).logits
        return out[:, 0] if out.shape[1] == 1 else out[:, -1]   # 1 logit = relevance; 2 = take "relevant" class

    @torch.no_grad()
    def score(self, pairs, batch_size=64):
        scores = []
        use_amp = self.device == "cuda"
        for s in range(0, len(pairs), batch_size):
            q, d = zip(*pairs[s:s + batch_size])
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                scores.append(self._logits(q, d).float().cpu())
        return torch.cat(scores).numpy() if scores else []

    def rerank(self, query, candidate_ids, docs, top_k=None):
        scores = self.score([(query, docs[i]) for i in candidate_ids])
        order = sorted(range(len(candidate_ids)), key=lambda j: -scores[j])
        ranked = [candidate_ids[j] for j in order]
        return ranked[:top_k] if top_k else ranked

    def save(self, path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


# ---------------------------------------------------------------- hard negatives and fine-tuning
def mine_hard_negatives(train_questions, retrieved, n_neg=7, skip_top=2, depth=30, seed=0):
    """For each training question, take wrong answers that the retriever ranked highly.
    'Easy' random negatives teach little; these look right but aren't. We skip the very top non-gold hits
    (skip_top) because in Q&A data many of those are actually also correct (false negatives)."""
    rng = random.Random(seed)
    groups = []
    for q, ranking in zip(train_questions, retrieved):
        gold = set(q.answer_ids)
        wrong = [d for d in ranking[:depth] if d not in gold][skip_top:]
        if len(wrong) < n_neg:
            continue
        for pos in q.answer_ids[:1]:
            groups.append((q.text, pos, rng.sample(wrong, n_neg)))
    return groups


def listwise_loss(logits, group_size):
    """logits: (B * group_size,) with the positive first in each group. Softmax over each group, target = index 0."""
    logits = logits.view(-1, group_size)
    return F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))


def finetune_reranker(reranker, groups, docs, epochs=1, queries_per_batch=8, lr=2e-5, warmup_frac=0.1,
                      log_every=50, seed=0):
    model, device = reranker.model, reranker.device
    model.train()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    group_size = 1 + len(groups[0][2])
    steps_per_epoch = math.ceil(len(groups) / queries_per_batch)
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, int(total * warmup_frac))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, step, t0 = [], 0, time.time()
    for _ in range(epochs):
        order = groups[:]
        rng.shuffle(order)
        for s in range(0, len(order), queries_per_batch):
            batch = order[s:s + queries_per_batch]
            qs, ds = [], []
            for q, pos, negs in batch:
                for d in [pos] + negs:
                    qs.append(q)
                    ds.append(docs[d])
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = listwise_loss(reranker._logits(qs, ds).float(), group_size)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % log_every == 0 or step == total:
                history.append({"step": step, "loss": round(loss.item(), 4)})
                print(f"step {step}/{total} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return history, time.time() - t0
