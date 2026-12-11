"""See the re-ranker at work on your own question: bi-encoder top 3 vs re-ranked top 3.

    python rerank_demo.py "my car was hit while parked, will my rates go up?"
"""
import argparse
from pathlib import Path

from candidates import load_bi_encoder, tidy
from data import load_answers
from reranker import PRETRAINED_RERANKER, CrossEncoderReranker

ROOT = Path(__file__).parent
FINETUNED = ROOT / "models" / "reranker-insuranceqa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()
    q = " ".join(args.question)

    answers, _ = load_answers()
    docs = [tidy(a) for a in answers]
    bi, name = load_bi_encoder(answers)
    cands = bi.search([q], k=args.depth)[0]
    rr = CrossEncoderReranker(str(FINETUNED) if FINETUNED.exists() else PRETRAINED_RERANKER)
    scores = rr.score([(q, docs[d]) for d in cands])
    reranked = [cands[j] for j in sorted(range(len(cands)), key=lambda j: -scores[j])]

    print(f"\nQ: {q}\n\n=== {name} (bi-encoder) top {args.k} ===")
    for i, d in enumerate(cands[:args.k], 1):
        print(f"{i}. {docs[d][:220]} …")
    print(f"\n=== after re-ranking {args.depth} candidates ({Path(rr.name).name}) ===")
    for i, d in enumerate(reranked[:args.k], 1):
        print(f"{i}. (was #{cands.index(d) + 1}) {docs[d][:220]} …")


if __name__ == "__main__":
    main()
