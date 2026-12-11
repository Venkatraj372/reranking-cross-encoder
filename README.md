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

<!-- RESULTS: filled in after running finetune_reranker.py + benchmark_rerank.py -->
_Run the steps below to fill in this section._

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
