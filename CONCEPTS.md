# Day 16: Core concepts

## 1. Retrieve, then re-rank
Search systems run as a funnel: cheap methods narrow millions of documents to hundreds, and expensive methods order the final few. The same pattern appears in web search, e-commerce, recommendations and RAG.
- **Stage 1 (recall):** BM25 and/or a bi-encoder plus a vector index. Goal: the right document is *somewhere* in the top k.
- **Stage 2 (precision):** a cross-encoder or LLM re-ranker. Goal: the right document is *first*.
- **The re-ranker can only re-order what stage 1 found.** Recall@k of stage 1 is the ceiling for stage 2.

## 2. Bi-encoder vs cross-encoder
- **Bi-encoder:** `sim(E(q), E(d))`. Documents are embedded offline, so it's fast and scalable, but the query and document only meet through one dot product ("late interaction" of a single vector).
- **Cross-encoder:** `f([q; d])`. Full attention between query and document tokens, so it's far more accurate and can handle negation, conditions and exact details. But it costs one forward pass per pair: O(k) per query, and nothing can be precomputed.
- **In between:** ColBERT (multi-vector late interaction: per-token embeddings with a MaxSim score), and LLM re-rankers (pointwise, pairwise or listwise prompting: the most accurate and the most expensive).

## 3. Training a re-ranker
- **Pointwise:** binary cross-entropy on (q, d, relevant?) pairs.
- **Pairwise:** margin loss so the positive beats one negative.
- **Listwise:** softmax over 1 positive + n negatives (used here). It directly optimises "put the right one first".
- **Negatives:** random negatives are easy and teach little. **Hard negatives** (retrieved but wrong) teach the hard distinctions. **False negatives** (unlabelled but actually relevant) are the main risk; mitigate by skipping the top few, using a stronger teacher model to filter, or deduplicating.
- **Distillation:** train a fast model to mimic a slow, accurate one (e.g. a cross-encoder teaching a bi-encoder).

## 4. Choosing the depth k
- A bigger k gives a higher recall ceiling, but latency grows linearly, and gains flatten after a point.
- Pick k where recall@k of stage 1 has plateaued and latency fits your budget (e.g. under 200 ms per query).
- Batch the pairs on the GPU, use fp16, truncate long documents, and cache scores for repeated queries.

## 5. Re-ranking in RAG
- Re-rank 50 candidates, then send the **top 3–5** to the LLM: shorter prompts, less noise, better grounding, lower cost.
- A re-ranker score can also serve as a **confidence threshold**: if even the best passage scores low, answer "I don't know" or escalate to a human.

## 6. Interview questions
1. Why not use a cross-encoder for the whole search?
2. Why is the re-ranker's performance capped by stage 1?
3. What are hard negatives, and what are false negatives? How do you handle them?
4. Pointwise vs pairwise vs listwise ranking losses?
5. How would you choose how many candidates to re-rank?
6. What is ColBERT, and where does it sit between bi- and cross-encoders?
7. How does re-ranking improve a RAG pipeline beyond accuracy?
