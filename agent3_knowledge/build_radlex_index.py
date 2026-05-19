import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from typing import List

import faiss
import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config


def main() -> None:
    from sentence_transformers import SentenceTransformer

    # Device selection (used by SentenceTransformer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Load SapBERT / sentence-transformers model
    model = SentenceTransformer(config.SAPBERT_MODEL, device=device)

    # 2. Read and clean RadLex terms
    df = pd.read_csv(config.RADLEX_CSV)
    if "term" not in df.columns:
        raise KeyError("Column 'term' not found in radlex_terms.csv")

    terms: List[str] = df["term"].dropna().astype(str).tolist()
    terms = [t for t in terms if len(str(t).strip()) >= 3]
    print(f"Terms to index: {len(terms)}")

    # 3. Encode in batches
    embeddings = (
        model.encode(
            terms,
            batch_size=128,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        .astype("float32")
    )
    print(f"Embeddings shape: {embeddings.shape}")

    # 4. Normalize and build FAISS index
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    # 5. Save index and terms
    os.makedirs(os.path.dirname(config.RAD_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, config.RAD_INDEX_PATH)
    np.save(config.RAD_TERMS_NPY, np.array(terms, dtype=object))

    # 6. Verify sizes and print in MB
    idx_size_bytes = os.path.getsize(config.RAD_INDEX_PATH)
    terms_size_bytes = os.path.getsize(config.RAD_TERMS_NPY)
    assert idx_size_bytes > 1000, "RadLex index file too small."
    assert terms_size_bytes > 100, "RadLex terms .npy file too small."

    idx_mb = idx_size_bytes / (1024 * 1024)
    terms_mb = terms_size_bytes / (1024 * 1024)
    print(f"RadLex index size: {idx_mb:.2f} MB")
    print(f"RadLex terms size: {terms_mb:.2f} MB")

    # 7. Sanity check with three queries
    print("Running sanity check...")
    queries = [
        "lung opacity",
        "heart enlargement",
        "pleural fluid",
    ]
    for q in queries:
        q_emb = (
            model.encode([q], convert_to_numpy=True)
            .astype("float32")
        )
        faiss.normalize_L2(q_emb)
        scores, idxs = index.search(q_emb, 3)
        print(f"Query: '{q}'")
        for rank, (idx, score) in enumerate(zip(idxs[0], scores[0]), start=1):
            print(f"  Top {rank}: {terms[idx]} (score={score:.4f})")


if __name__ == "__main__":
    index_exists = os.path.exists(config.RAD_INDEX_PATH) and os.path.getsize(
        config.RAD_INDEX_PATH
    ) > 1000
    terms_exist = os.path.exists(config.RAD_TERMS_NPY) and os.path.getsize(
        config.RAD_TERMS_NPY
    ) > 100

    if index_exists and terms_exist:
        resp = input("Index exists. Rebuild? [y/n]: ").strip().lower()
        if resp != "y":
            print("Skipped.")
            sys.exit(0)

    main()

