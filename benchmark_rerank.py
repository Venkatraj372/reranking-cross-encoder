"""Two-stage retrieval on InsuranceQA: does re-ranking help, how deep should it go, and what does it cost?

Stage 1: Day 14 fine-tuned bi-encoder (and BM25) -> top 100 candidates per question
Stage 2: cross-encoder re-scores the top k (k = 10, 20, 50, 100)
Rerankers: pretrained MS MARCO cross-encoder, and the InsuranceQA fine-tuned one (and the random-negatives
ablation, if you trained it).

    python benchmark_rerank.py               # ~8 min on an RTX 3050
    python benchmark_rerank.py --limit 300   # quicker
Outputs: results_rerank.json, examples.md, plots/*.png
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from candidates import load_bi_encoder, load_bm25, tidy
from data import load_all
from reranker import PRETRAINED_RERANKER, CrossEncoderReranker
from search import evaluate

ROOT = Path(__file__).parent
DEPTHS = (10, 20, 50, 100)


def score_candidates(reranker, queries, candidates, docs, batch_size=128):
    """Score every (question, candidate) pair once; returns an array (n_questions, n_candidates)."""
    pairs = [(q, docs[d]) for q, cand in zip(queries, candidates) for d in cand]
    t0 = time.time()
    flat = reranker.score(pairs, batch_size=batch_size)
    secs = time.time() - t0
    return np.asarray(flat).reshape(len(queries), -1), secs / len(pairs) * 1000


def rerank_at_depth(candidates, scores, depth):
    """Re-order the first `depth` candidates by cross-encoder score; keep the rest in stage-1 order."""
    out = []
    for cand, s in zip(candidates, scores):
        head = sorted(range(depth), key=lambda j: -s[j])
        out.append([cand[j] for j in head] + list(cand[depth:]))
    return out


def moved_examples(test, answers, stage1, reranked, n=4):
    ex = []
    for q, a, b in zip(test, stage1, reranked):
        g = set(q.answer_ids)
        ra = next((i + 1 for i, d in enumerate(a) if d in g), None)
        rb = next((i + 1 for i, d in enumerate(b) if d in g), None)
        if ra and rb == 1 and ra >= 5:
            ex.append({"question": q.text, "stage1_rank": ra, "reranked_rank": rb,
                       "stage1_top1": tidy(answers[a[0]])[:280], "correct_answer": tidy(answers[b[0]])[:280]})
        if len(ex) >= n:
            break
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    answers, _, test = load_all(limit_test=args.limit)
    docs = [tidy(a) for a in answers]
    queries, gold = [q.text for q in test], [q.answer_ids for q in test]
    print(f"{len(answers):,} answers | {len(test):,} test questions")

    bi, bi_name = load_bi_encoder(answers)
    bm25, _ = load_bm25(answers)
    t0 = time.time()
    cand_bi = bi.search(queries, k=100)
    bi_ms = (time.time() - t0) / len(queries) * 1000
    cand_bm25 = bm25.search(queries, k=100)

    results = {"data": {"answers": len(answers), "test_questions": len(test)}, "stage1": {}, "reranked": {},
               "depth_sweep": {}, "latency": {"bi_encoder_ms_per_query": round(bi_ms, 2)}}
    results["stage1"][f"{bi_name} (bi-encoder)"] = evaluate(cand_bi, gold)
    results["stage1"]["BM25"] = evaluate(cand_bm25, gold)
    for k, v in results["stage1"].items():
        print(f"stage 1  {k:34s} {v}")

    rerankers = {"pretrained MS MARCO cross-encoder": PRETRAINED_RERANKER}
    for label, folder in (("cross-encoder fine-tuned (hard negatives)", "reranker-insuranceqa"),
                          ("cross-encoder fine-tuned (random negatives)", "reranker-random-negatives")):
        if (ROOT / "models" / folder).exists():
            rerankers[label] = str(ROOT / "models" / folder)
    if len(rerankers) == 1:
        print("No fine-tuned reranker found: run `python finetune_reranker.py` first to include it.")

    best_label, best_rank = None, None
    for label, path in rerankers.items():
        rr = CrossEncoderReranker(path)
        scores, ms_pair = score_candidates(rr, queries, cand_bi, docs, args.batch_size)
        results["latency"][label] = {"ms_per_pair": round(ms_pair, 3),
                                     **{f"ms_per_query_depth_{d}": round(ms_pair * d, 1) for d in DEPTHS}}
        results["depth_sweep"][label] = {}
        for d in DEPTHS:
            ranking = rerank_at_depth(cand_bi, scores, d)
            results["depth_sweep"][label][d] = evaluate(ranking, gold)
        main_rank = rerank_at_depth(cand_bi, scores, 50)
        results["reranked"][f"{bi_name} top 50 -> {label}"] = evaluate(main_rank, gold)
        print(f"rerank   {label:34s} depth 50: {results['reranked'][f'{bi_name} top 50 -> {label}']}"
              f" | {ms_pair:.2f} ms/pair")
        if best_rank is None or results["depth_sweep"][label][50]["recall@1"] > \
                results["depth_sweep"][best_label][50]["recall@1"]:
            best_label, best_rank = label, main_rank
            best_path = path

    # BM25 candidates + best reranker: can a great reranker rescue a weaker first stage?
    rr = CrossEncoderReranker(best_path)
    s_bm25, _ = score_candidates(rr, queries, cand_bm25, docs, args.batch_size)
    results["reranked"][f"BM25 top 50 -> {best_label}"] = evaluate(rerank_at_depth(cand_bm25, s_bm25, 50), gold)

    results["best_reranker"] = best_label
    results["examples"] = moved_examples(test, answers, cand_bi, best_rank)
    out = "results_rerank.json" if not args.limit else "results_rerank_quick.json"
    (ROOT / out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_examples(results)
    from plots import make_plots
    make_plots(results, bi_name)
    print(f"saved {out}, examples.md, plots/")


def write_examples(results):
    lines = ["# Questions the re-ranker fixed", "",
             f"Correct answer was ranked 5th or lower by the bi-encoder, and moved to #1 by: {results['best_reranker']}", ""]
    for e in results["examples"]:
        lines += [f"**Q:** {e['question']}", "",
                  f"- bi-encoder rank of the correct answer: **{e['stage1_rank']}** → after re-ranking: **{e['reranked_rank']}**",
                  f"- *bi-encoder's #1 (wrong):* {e['stage1_top1']} …",
                  f"- *correct answer:* {e['correct_answer']} …", ""]
    (ROOT / "examples.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
