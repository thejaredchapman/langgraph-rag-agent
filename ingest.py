#!/usr/bin/env python3
"""
Ingest docs into a FAISS index for the LangGraph RAG agent.

Usage:
  python ingest.py --docs-dir ./docs --repo my-docs
  python ingest.py --docs-dir ./docs --repo my-docs --append
"""

import argparse
import json
from pathlib import Path

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path("data")
EXTENSIONS = (".md", ".mdx", ".rst", ".txt", ".py")


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    if len(text) <= size:
        return [text.strip()] if text.strip() else []
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start: start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks


def embed_batch(texts: list[str], client: OpenAI, model: str) -> list[np.ndarray]:
    vectors = []
    for i in range(0, len(texts), 100):
        batch = texts[i: i + 100]
        resp  = client.embeddings.create(model=model, input=batch)
        for item in sorted(resp.data, key=lambda x: x.index):
            vec  = np.array(item.embedding, dtype=np.float32)
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm > 0 else vec)
        print(f"  Embedded {min(i + 100, len(texts))}/{len(texts)} chunks", end="\r")
    print()
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-dir",  required=True)
    parser.add_argument("--repo",      default=None)
    parser.add_argument("--data-dir",  default="data")
    parser.add_argument("--model",     default="text-embedding-3-small")
    parser.add_argument("--append",    action="store_true")
    args = parser.parse_args()

    try:
        import faiss
    except ImportError:
        print("Error: run `pip install faiss-cpu` first.")
        return

    docs_dir  = Path(args.docs_dir).resolve()
    data_dir  = Path(args.data_dir)
    repo      = args.repo or docs_dir.name
    idx_path  = data_dir / "index.faiss"
    meta_path = data_dir / "metadata.json"

    files = [p for p in docs_dir.rglob("*") if p.is_file() and p.suffix in EXTENSIONS]
    print(f"Found {len(files)} files in {docs_dir}")

    chunks, metadata = [], []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for chunk in chunk_text(text):
            chunks.append(chunk)
            metadata.append({"text": chunk, "source": str(path.relative_to(docs_dir)), "repo": repo})

    print(f"Generated {len(chunks)} chunks")
    if not chunks:
        return

    client  = OpenAI()
    vectors = embed_batch(chunks, client, args.model)
    matrix  = np.vstack(vectors)
    dim     = matrix.shape[1]

    data_dir.mkdir(exist_ok=True)

    if args.append and idx_path.exists():
        index    = faiss.read_index(str(idx_path))
        existing = json.loads(meta_path.read_text())
        index.add(matrix)
        combined = existing + metadata
    else:
        index    = faiss.IndexFlatIP(dim)
        index.add(matrix)
        combined = metadata

    faiss.write_index(index, str(idx_path))
    meta_path.write_text(json.dumps(combined, indent=2))
    print(f"Indexed {index.ntotal} total chunks → {data_dir}/")


if __name__ == "__main__":
    main()
