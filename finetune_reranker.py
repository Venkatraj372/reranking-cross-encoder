"""Fine-tune the cross-encoder on InsuranceQA with hard negatives mined by the Day 14 bi-encoder.

Each training example is a group: 1 question, its correct answer, and 7 wrong answers that the bi-encoder
ranked highly (ranks ~3-30). Loss: softmax over the 8 scores, the correct answer should win.

    python finetune_reranker.py              # ~6 min on an RTX 3050
    python finetune_reranker.py --random-negatives   # ablation: easy random negatives instead
Output: models/reranker-insuranceqa (or models/reranker-random-negatives)
"""
import argparse
import json
import random
from pathlib import Path

from candidates import load_bi_encoder, tidy
from data import load_all
from reranker import PRETRAINED_RERANKER, CrossEncoderReranker, finetune_reranker, mine_hard_negatives

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=PRETRAINED_RERANKER)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--n-neg", type=int, default=7)
    ap.add_argument("--queries-per-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--random-negatives", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="use only N training questions (quick test)")
    args = ap.parse_args()

    answers, train, _ = load_all()
    if args.limit:
        train = train[:args.limit]
    docs = [tidy(a) for a in answers]

    if args.random_negatives:
        rng = random.Random(0)
        groups = []
        for q in train:
            gold = set(q.answer_ids)
            negs = [d for d in rng.sample(range(len(answers)), args.n_neg + 5) if d not in gold][:args.n_neg]
            groups.append((q.text, q.answer_ids[0], negs))
        out = ROOT / "models" / "reranker-random-negatives"
    else:
        print("mining hard negatives with the bi-encoder ...")
        bi, name = load_bi_encoder(answers)
        retrieved = bi.search([q.text for q in train], k=30)
        groups = mine_hard_negatives(train, retrieved, n_neg=args.n_neg)
        out = ROOT / "models" / "reranker-insuranceqa"
    print(f"{len(groups):,} training groups (1 correct + {args.n_neg} wrong answers each)")

    reranker = CrossEncoderReranker(args.base, max_length=args.max_length)
    history, secs = finetune_reranker(reranker, groups, docs, epochs=args.epochs,
                                      queries_per_batch=args.queries_per_batch, lr=args.lr)
    out.mkdir(parents=True, exist_ok=True)
    reranker.save(out)
    (out / "training_log.json").write_text(json.dumps({
        "base": args.base, "groups": len(groups), "n_neg": args.n_neg, "epochs": args.epochs,
        "negatives": "random" if args.random_negatives else "hard (bi-encoder ranks 3-30)",
        "train_time_s": round(secs, 1), "history": history}, indent=2), encoding="utf-8")
    print(f"saved {out} ({secs:.0f}s)")


if __name__ == "__main__":
    main()
