# Day 16 / 30: Re-ranking with Cross-Encoders: Two-Stage Retrieval on Insurance Q&A

[Day 14](https://github.com/Venkatraj372/semantic-search-insurance-qa)'s fine-tuned search put the right answer in the top 100 for 94% of questions, but ranked it **first** only 38% of the time. In [Day 15](https://github.com/Venkatraj372/rag-insurance-assistant)'s RAG, feeding the LLM more results to compensate made answers *less* grounded. The fix used by production search and RAG systems: **two-stage retrieval**.

```
Stage 1  bi-encoder (fast):      27,413 answers ─► top 100        ~1 ms   (vectors pre-computed, one matrix multiply)
Stage 2  cross-encoder (accurate):  top k of those ─► re-ordered   reads question + answer TOGETHER, once per pair
```

| | Bi-encoder (Day 14) | Cross-encoder (today) |
|---|---|---|
| Input | question and answer encoded **separately** | `[CLS] question [SEP] answer [SEP]` **together** |
| Interaction | only a cosine between two vectors | every question word attends to every answer word |
| Speed | answers embedded once; search all 27k in ~1 ms | must run per pair, so only for a shortlist |
| Use | retrieval | re-ranking |

What this project measures:
1. **How much does re-ranking help?** Pretrained MS MARCO cross-encoder vs one fine-tuned on InsuranceQA
2. **Hard vs random negatives:** fine-tune with wrong answers the retriever *almost* picked, vs random wrong answers
3. **How deep to re-rank?** Top 10 / 20 / 50 / 100: accuracy vs milliseconds per question
4. **Can a great re-ranker rescue a weak first stage?** BM25 candidates + the best re-ranker

Part of my **30 Days of AI** series. Previous: [Day 14 semantic search](https://github.com/Venkatraj372/semantic-search-insurance-qa) · [Day 15 RAG](https://github.com/Venkatraj372/rag-insurance-assistant) · [all repos](https://github.com/Venkatraj372?tab=repositories)

## Fine-tuning with hard negatives ([`reranker.py`](reranker.py))

Each training example: **1 question + its correct answer + 7 wrong answers that the Day 14 retriever ranked highly**. The model scores all 8, a softmax runs over the group, and the loss is cross-entropy with the correct answer as the target (listwise loss).

- **Hard negatives** come from the retriever's ranks ~3–30. They look relevant but aren't, so they teach the fine distinctions.
- **The top 2 wrong hits are skipped.** In Q&A data many of them are *also* valid answers (false negatives), and training the model to reject them would teach it the wrong thing.
- **Ablation:** the same training with random wrong answers (`--random-negatives`).

## Results

2,000 test questions, all 27,413 answers searched, RTX 3050 laptop GPU.

![Methods](plots/methods.png)

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Extra time per question |
|---|---|---|---|---|---|
| BM25 only | 23.0% | 42.0% | 49.9% | 0.311 | — |
| Fine-tuned bi-encoder only (Day 14) | 37.9% | 64.2% | 73.8% | 0.492 | — (0.85 ms total) |
| + pretrained MS MARCO cross-encoder (top 50) | 38.3% | 62.2% ⬇ | 71.9% ⬇ | 0.487 ⬇ | +61 ms |
| + cross-encoder fine-tuned, random negatives (top 50) | 41.0% | 66.0% | 74.4% | 0.516 | +77 ms |
| + cross-encoder fine-tuned, **hard negatives** (top 50) | 43.6% | 67.0% | 75.0% | 0.537 | +75 ms |
| **+ cross-encoder fine-tuned, hard negatives (top 20)** | **44.3%** | **67.5%** | **75.5%** | **0.543** | **+30 ms** |
| BM25 top 50 + fine-tuned cross-encoder | 40.3% | 58.7% | 62.9% | 0.480 | +75 ms |

### How deep to re-rank?

![Depth vs accuracy](plots/depth_vs_accuracy.png)

| Candidates re-ranked | 10 | 20 | 50 | 100 |
|---|---|---|---|---|
| Recall@1, hard-negative re-ranker | 44.1% | **44.3%** | 43.6% | 43.2% |
| Recall@1, pretrained MS MARCO | 39.4% | 38.7% | 38.3% | 37.9% |
| Time per question (fine-tuned) | 15 ms | 30 ms | 75 ms | 150 ms |

### What I learned

1. **An off-the-shelf re-ranker can make things worse.** The pretrained MS MARCO cross-encoder (trained on Bing web searches) barely moved recall@1 (37.9% → 38.3%) and *lowered* recall@5 (64.2% → 62.2%). Re-ranking deeper made it worse still. It was competing against a bi-encoder that had already been fine-tuned on insurance; a general model can't out-rank a specialised one.
2. **Fine-tuned on insurance, it works:** recall@1 rose from 37.9% to **44.3%**, so the right answer comes first for 15% more questions, for 30 ms extra per question.
3. **Hard negatives beat random negatives:** 43.6% vs 41.0% recall@1 with the same data, steps and model. Wrong answers that *almost* fooled the retriever teach the fine distinctions; random wrong answers are too easy.
4. **Deeper isn't better.** Re-ranking 20 candidates beat re-ranking 100 (44.3% vs 43.2%) and is 5x faster. Every extra candidate is another chance for a near-duplicate answer to out-score the labelled correct one.
5. **A great re-ranker can't fully rescue a weak first stage.** BM25 + re-ranker reached 40.3% recall@1 (up from 23%) but only 58.7% recall@5, below the bi-encoder alone (64.2%). If stage 1 never retrieves the right answer (BM25 misses 26% of them even in its top 100), stage 2 can't find it.

### Examples ([`examples.md`](examples.md))

| Question | Correct answer's rank: bi-encoder → re-ranked |
|---|---|
| What Basics Do I Need To Know About Disability Insurance? | **35 → 1** |
| What Is The Right Age To Buy Long Term Care Insurance? | **13 → 1** |
| Why Is Universal Life Insurance Bad? | 5 → 1 |
| Is Durable Medical Equipment Covered By Medicare? | 5 → 1 |

For the Medicare question, the bi-encoder's #1 talked *about* durable medical equipment. The re-ranker's #1 answers the actual question directly: "Yes, durable medical equipment is covered by Medicare Part B…"

**My own question** (`rerank_demo.py`): *"my car was hit while parked, will my rates go up?"* The bi-encoder's #1 was already right and stayed #1. The re-ranker pulled up a relevant answer from #12 ("It may not rise at all… you may lose a claims-free discount") but also one less relevant from #19 (suspending auto coverage). Re-ranking improves the averages; it doesn't make every individual result better.

### Limitations
- InsuranceQA has many near-duplicate answers but usually labels only one as correct, so some "wrong" top results are actually fine. All methods are penalised the same way.
- Latency was measured in batches on a laptop GPU. On CPU the cross-encoder is roughly 10–30x slower, which makes the choice of depth matter even more.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
# copy your Day 14 fine-tuned bi-encoder to models/minilm-insuranceqa

pytest -q                                          # 7 tests
python finetune_reranker.py                        # hard negatives (~6 min on an RTX 3050)
python finetune_reranker.py --random-negatives     # ablation (~5 min)
python benchmark_rerank.py                         # everything (~8 min)
python rerank_demo.py "my car was hit while parked, will my rates go up?"
```

## Files

| File | What it does |
|---|---|
| `reranker.py` | Cross-encoder scoring (batched, fp16 on GPU), hard-negative mining, listwise loss, fine-tuning loop |
| `candidates.py` | First stage: the Day 14 bi-encoder or BM25; text clean-up |
| `finetune_reranker.py` | Fine-tunes the cross-encoder with hard (or random) negatives |
| `benchmark_rerank.py` | Stage 1 vs re-ranked, depth sweep, latency, BM25 + re-ranker, examples |
| `rerank_demo.py` | Your question: top 3 before and after re-ranking |
| `plots.py` | Charts |
| `test_rerank.py` | Re-ranking only moves the head, mining excludes gold and skips likely false negatives, loss behaviour |
| `data.py`, `search.py` | InsuranceQA and the Day 14 search code |
| `CONCEPTS.md` | Notes and interview questions |

## Data and models
- [InsuranceQA V2](https://github.com/shuzi/insuranceQA) (Feng et al., ASRU 2015), research use, downloaded at run time.
- Re-ranker base: [`cross-encoder/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) (22M parameters, trained on Bing search queries).
