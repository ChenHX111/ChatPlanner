# /mnt/TPC_LLMAgent/agent/rag_simple.py
import json, os, math, numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from transformers import AutoTokenizer, AutoModel
import torch

# ---------------------------
# Utilities
# ---------------------------

def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n

def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # last_hidden_state: [B, T, H], attention_mask: [B, T]
    mask = attention_mask.unsqueeze(-1)  # [B, T, 1]
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)  # [B, H]
    counts = mask.sum(dim=1).clamp(min=1e-6)  # [B, 1]
    return summed / counts

# ---------------------------
# Embedding encoder (Transformers-only)
# ---------------------------

class HFTextEncoder:
    """
    Lightweight encoder for embedding RAG text using HF transformers.
    Works great with models like:
      - "BAAI/bge-small-en-v1.5" (384-d, fast)  <-- recommended default for English
      - "intfloat/e5-small-v2" (384-d)
    """
    def __init__(self, model_name_or_path: str, device: Optional[str] = None, dtype: Optional[torch.dtype] = None):
        # self.tok = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        # self.mdl = AutoModel.from_pretrained(model_name_or_path)
        # If a directory is passed, load strictly from disk (no network)
        local = os.path.isdir(str(model_name_or_path))
        
        # Optional sanity check for local folders
        if local:
            has_tok = any(os.path.isfile(os.path.join(model_name_or_path, f))
                          for f in ("tokenizer.json", "vocab.txt"))
            if not has_tok:
                raise FileNotFoundError(
                    f"Local embedding model at '{model_name_or_path}' is missing tokenizer files "
                    "(expected tokenizer.json or vocab.txt)."
                )
        
        self.tok = AutoTokenizer.from_pretrained(
            model_name_or_path,
            use_fast=True,
            local_files_only=local
        )
        self.mdl = AutoModel.from_pretrained(
            model_name_or_path,
            local_files_only=local
        )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            # bfloat16 on newer GPUs; else float16 on cuda; else float32 on cpu
            if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
                dtype = torch.bfloat16
            elif torch.cuda.is_available():
                dtype = torch.float16
            else:
                dtype = torch.float32
        self.device = device
        self.dtype = dtype
        self.mdl.to(self.device, dtype=(None if dtype == torch.float32 else dtype))  # fp32 CPU ok
        self.mdl.eval()

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 64, max_length: int = 512,
               normalize: bool = True, query_prefix: str = "") -> np.ndarray:
        """
        Returns shape [N, D] numpy embeddings. If normalize=True, vectors are L2-normalized.
        query_prefix: for E5/BGE, you can use 'query: ' for queries and 'passage: ' for docs (optional).
        """
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            if query_prefix:
                batch = [query_prefix + t for t in batch]
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out_h = self.mdl(**enc).last_hidden_state  # [B,T,H]
            pooled = _mean_pool(out_h, enc["attention_mask"])  # [B,H]
            pooled = pooled.float()  # stabilize
            out.append(pooled.cpu().numpy())
        embs = np.concatenate(out, axis=0) if out else np.zeros((0, 1), dtype=np.float32)
        if normalize and embs.size > 0:
            embs = _l2_normalize(embs)
        return embs

# ---------------------------
# On-disk embedding index
# ---------------------------

@dataclass
class EmbeddingMeta:
    ids: List[str]
    texts: List[str]
    # you can add per-doc metadata fields here if you want later

class EmbeddingIndex:
    """
    Stores normalized embeddings (float32) and metadata in NPZ + sidecar JSON.
    """
    def __init__(self, npz_path: str, meta_json_path: str):
        self.npz_path = npz_path
        self.meta_json_path = meta_json_path
        self.embeddings: Optional[np.ndarray] = None  # [N,D], L2-normalized
        self.meta: Optional[EmbeddingMeta] = None

    def load(self):
        data = np.load(self.npz_path)
        self.embeddings = data["embeddings"].astype(np.float32)
        with open(self.meta_json_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        self.meta = EmbeddingMeta(ids=m["ids"], texts=m["texts"])
        # Ensure normalized
        self.embeddings = _l2_normalize(self.embeddings)

    def save(self, embeddings: np.ndarray, meta: EmbeddingMeta):
        os.makedirs(os.path.dirname(self.npz_path), exist_ok=True)
        np.savez_compressed(self.npz_path, embeddings=embeddings.astype(np.float32))
        with open(self.meta_json_path, "w", encoding="utf-8") as f:
            json.dump({"ids": meta.ids, "texts": meta.texts}, f, ensure_ascii=False)

# ---------------------------
# Builders
# ---------------------------

def build_index_from_jsonl(
    jsonl_path: str,
    out_dir: str,
    encoder: HFTextEncoder,
    doc_prefix: str = "",
    batch_size: int = 64,
    field_candidates: Optional[List[str]] = None,
    include_output: bool = False,
) -> Tuple[str, str]:
    """
    Reads JSONL and extracts text from the first available field in `field_candidates`.
    Defaults to trying: ["text", "content", "instruction"].
    If include_output=True and an 'output' field exists, append it.
    Produces: out_dir/rag_index.npz + out_dir/rag_meta.json
    """
    if field_candidates is None:
        field_candidates = ["text", "content", "instruction"]

    os.makedirs(out_dir, exist_ok=True)
    ids, texts = [], []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            t = ""
            for fn in field_candidates:
                val = obj.get(fn)
                if isinstance(val, str) and val.strip():
                    t = val.strip()
                    break
            if not t:
                continue
            if include_output:
                out = obj.get("output")
                if isinstance(out, str) and out.strip():
                    # optional: keep raw JSON (often helpful for preference keywords)
                    t = f"{t}\n{out.strip()}"
            i = str(obj.get("id") if obj.get("id") is not None else len(ids))
            ids.append(i)
            texts.append(t)

    # Embed docs
    embs = encoder.encode(texts, batch_size=batch_size, query_prefix=doc_prefix, normalize=True)

    # Save
    npz_path = os.path.join(out_dir, "rag_index.npz")
    meta_path = os.path.join(out_dir, "rag_meta.json")
    EmbeddingIndex(npz_path, meta_path).save(embs, EmbeddingMeta(ids=ids, texts=texts))
    return npz_path, meta_path

# ---------------------------
# Retrievers
# ---------------------------

class EmbeddingRetriever:
    """
    Cosine-similarity retriever using on-disk NPZ + HF encoder for queries.
    """
    def __init__(self, index_npz: str, index_meta_json: str,
                 model_name_or_path: str,
                 query_prefix: str = "", device: Optional[str] = None):
        self.idx = EmbeddingIndex(index_npz, index_meta_json)
        self.idx.load()
        self.encoder = HFTextEncoder(model_name_or_path, device=device)
        self.query_prefix = query_prefix

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if not query.strip():
            return []
        if self.idx.embeddings is None or self.idx.embeddings.size == 0:
            raise ValueError("RAG index is empty: no embeddings loaded. Rebuild the index.")
        q = self.encoder.encode([query], normalize=True, query_prefix=self.query_prefix)  # [1,D]
        if q.shape[1] != self.idx.embeddings.shape[1]:
            raise ValueError(
                f"Embedding dim mismatch (query {q.shape[1]} vs index {self.idx.embeddings.shape[1]}). "
                f"Rebuild index with the SAME model and prefix settings."
            )
        sims = (q @ self.idx.embeddings.T).ravel()  # cosine (both normalized)
        topk = np.argsort(-sims)[:top_k]
        return [{"id": self.idx.meta.ids[i], "text": self.idx.meta.texts[i], "score": float(sims[i])} for i in topk]

# Keep TF-IDF (fast baseline, no deps). Optional hybrid below.
from sklearn.feature_extraction.text import TfidfVectorizer

class SimpleTfidfRetriever:
    def __init__(self, jsonl_path: str, min_df: int = 1, max_features: int = 20000):
        self.docs: List[Dict] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    t = (obj.get("text") or obj.get("content") or "").strip()
                    if not t: continue
                    self.docs.append({"id": obj.get("id") or str(len(self.docs)), "text": t})
                except Exception:
                    pass
        corpus = [d["text"] for d in self.docs]
        self.vec = TfidfVectorizer(min_df=min_df, max_features=max_features)
        self.mat = self.vec.fit_transform(corpus) if corpus else None

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.mat is None or not query.strip():
            return []
        qv = self.vec.transform([query])
        sims = (qv @ self.mat.T).toarray().ravel()
        idx = np.argsort(-sims)[:top_k]
        return [{"id": self.docs[i]["id"], "text": self.docs[i]["text"], "score": float(sims[i])} for i in idx]

class CombinedRetriever:
    """
    Merge two retrievers (e.g., embedding + tfidf). Scores are min-max normalized and linearly combined.
    """
    def __init__(self, retr_a, retr_b, alpha: float = 0.7):
        self.retr_a = retr_a
        self.retr_b = retr_b
        self.alpha = alpha  # weight for retr_a

    def _norm_scores(self, items: List[Dict]) -> Dict[str, float]:
        if not items: return {}
        scores = np.array([it["score"] for it in items], dtype=np.float32)
        lo, hi = float(scores.min()), float(scores.max())
        if hi - lo < 1e-9:
            return {it["id"]: 0.5 for it in items}
        return {it["id"]: (float(it["score"]) - lo) / (hi - lo) for it in items}

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        A = self.retr_a.search(query, top_k=top_k*4)  # overfetch a bit
        B = self.retr_b.search(query, top_k=top_k*4)
        na, nb = self._norm_scores(A), self._norm_scores(B)
        texts = {}
        ids = set()
        for it in A + B:
            texts[it["id"]] = it["text"]
            ids.add(it["id"])
        combined = []
        for i in ids:
            sa = na.get(i, 0.0); sb = nb.get(i, 0.0)
            score = self.alpha * sa + (1 - self.alpha) * sb
            combined.append({"id": i, "text": texts[i], "score": float(score)})
        combined.sort(key=lambda x: -x["score"])
        return combined[:top_k]
