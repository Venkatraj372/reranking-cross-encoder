"""First-stage retrieval: the Day 14 fine-tuned bi-encoder (or BM25) returns a shortlist of candidates."""
from pathlib import Path
import re

from search import BM25, DenseSearch

ROOT = Path(__file__).parent
BI_ENCODER = ROOT / "models" / "minilm-insuranceqa"            # copy from your Day 14 / Day 15 folder
FALLBACK = "sentence-transformers/all-MiniLM-L6-v2"


def load_bi_encoder(answers, path=None):
    from sentence_transformers import SentenceTransformer
    path = str(path or (BI_ENCODER if BI_ENCODER.exists() else FALLBACK))
    if path == FALLBACK:
        print("Day 14 fine-tuned model not found in models/minilm-insuranceqa: using pretrained MiniLM")
    model = SentenceTransformer(path)
    model.max_seq_length = 256
    name = "fine-tuned MiniLM" if "insuranceqa" in path else Path(path).name
    return DenseSearch(model, cache_dir=ROOT / "cache", name=re.sub(r"[^A-Za-z0-9]+", "_", name)).fit(answers), name


def load_bm25(answers):
    return BM25().fit(answers), "BM25"


def tidy(text):
    """InsuranceQA text is tokenised ('do n't', 'policy .'). Cross-encoders were trained on normal text: undo it."""
    text = re.sub(r" ([.,!?;:%)])", r"\1", text)
    text = re.sub(r"\( ", "(", text)
    return text.replace(" n't", "n't").replace(" 's", "'s").replace(" 're", "'re").replace(" 've", "'ve")
