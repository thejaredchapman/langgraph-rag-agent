"""
FAISS retriever — vector search over indexed documentation.

Reuses the same embedding + indexing approach as ask-the-docs:
  - text-embedding-3-small via OpenAI API
  - L2-normalized vectors → IndexFlatIP (inner product = cosine for normalized)
  - Index persisted to data/index.faiss + data/metadata.json

Build the index first:
  python ingest.py --docs-dir ./docs --repo my-docs
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional

from openai import OpenAI
from agent.state import Document

DATA_DIR  = Path(__file__).parent.parent / "data"
INDEX_PATH = DATA_DIR / "index.faiss"
META_PATH  = DATA_DIR / "metadata.json"


class FAISSRetriever:
    def __init__(
        self,
        embed_model: str = "text-embedding-3-small",
        index_path: Path = INDEX_PATH,
        meta_path: Path  = META_PATH,
    ):
        self._client = OpenAI()
        self._model  = embed_model
        self._index  = None
        self._meta: list[dict] = []
        self._load(index_path, meta_path)

    def _load(self, index_path: Path, meta_path: Path) -> None:
        try:
            import faiss
            if index_path.exists() and meta_path.exists():
                self._index = faiss.read_index(str(index_path))
                self._meta  = json.loads(meta_path.read_text())
        except ImportError:
            pass  # faiss not installed — search returns empty

    def _embed(self, text: str) -> np.ndarray:
        resp = self._client.embeddings.create(model=self._model, input=text)
        vec  = np.array(resp.data[0].embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def search(self, query: str, k: int = 5) -> list[Document]:
        if self._index is None or not self._meta:
            return []

        q_vec = self._embed(query).reshape(1, -1)
        effective_k = min(k, self._index.ntotal)
        distances, indices = self._index.search(q_vec, effective_k)

        results: list[Document] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self._meta):
                continue
            chunk = self._meta[idx]
            results.append(Document(
                text=chunk["text"],
                source=chunk.get("source", "unknown"),
                score=float(dist),
            ))
        return results
