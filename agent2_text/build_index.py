import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from typing import List

import faiss
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import config


def embed_text(text: str, tokenizer, model, device: str) -> np.ndarray:
    """
    Embed a single piece of text using CXR-BERT.
    Returns a (1, dim) float32 numpy array.
    """
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
        emb = out.last_hidden_state[:, 0, :].cpu().numpy()
    return emb.astype("float32")


def main() -> None:
    from transformers import AutoModel, AutoTokenizer

    # Device selection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # 1. Load CXR-BERT model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.TEXT_MODEL, trust_remote_code=True
    )
    model = AutoModel.from_pretrained(
        config.TEXT_MODEL, trust_remote_code=True
    )
    model.to(device).eval()

    # 2. Read findings from data/index_set.csv (NOT reports.csv)
    df = pd.read_csv(config.INDEX_CSV)
    if "findings" not in df.columns:
        raise KeyError("Column 'findings' not found in data/index_set.csv")

    reports_list = df["findings"].fillna("").astype(str).tolist()
    reports_list = [t.strip() for t in reports_list if t.strip()]
    print(f"Total reports to index: {len(reports_list)}")

    # 3. Encode in batches of 32 with tqdm
    batch_size = 32
    all_embs: List[np.ndarray] = []

    for start in tqdm(
        range(0, len(reports_list), batch_size), desc="Encoding text embeddings"
    ):
        batch_texts = reports_list[start : start + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
            emb = out.last_hidden_state[:, 0, :].cpu().numpy().astype("float32")
        all_embs.append(emb)

    if not all_embs:
        raise RuntimeError("No text embeddings were created; check input data.")

    all_embs_arr = np.vstack(all_embs).astype("float32")
    print(f"Embeddings shape: {all_embs_arr.shape}")

    # 4. Normalize and build FAISS index
    faiss.normalize_L2(all_embs_arr)
    dim = all_embs_arr.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(all_embs_arr)

    # 5. Saving
    os.makedirs(os.path.dirname(config.TXT_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, config.TXT_INDEX_PATH)
    np.save(config.TXT_REPORTS_NPY, np.array(reports_list, dtype=object))

    # 6. Verify sizes and print in MB
    idx_size_bytes = os.path.getsize(config.TXT_INDEX_PATH)
    reports_size_bytes = os.path.getsize(config.TXT_REPORTS_NPY)
    assert idx_size_bytes > 1000, "Text index file too small."
    assert reports_size_bytes > 100, "Text reports .npy file too small."

    idx_mb = idx_size_bytes / (1024 * 1024)
    reports_mb = reports_size_bytes / (1024 * 1024)
    print(f"Index size: {idx_mb:.2f} MB")
    print(f"Reports list size: {reports_mb:.2f} MB")

    # 7. Sanity check: simple query
    print("Running sanity check...")
    query = "bilateral pleural effusion"
    q_emb = embed_text(query, tokenizer, model, device)
    faiss.normalize_L2(q_emb)
    scores, idxs = index.search(q_emb, 3)

    for rank, (idx, score) in enumerate(zip(idxs[0], scores[0]), start=1):
        snippet = reports_list[idx][:80].replace("\n", " ")
        print(f"  {rank}: {snippet}... (score={score:.4f})")


if __name__ == "__main__":
    index_exists = os.path.exists(config.TXT_INDEX_PATH) and os.path.getsize(
        config.TXT_INDEX_PATH
    ) > 1000
    reports_exist = os.path.exists(config.TXT_REPORTS_NPY) and os.path.getsize(
        config.TXT_REPORTS_NPY
    ) > 100

    if index_exists and reports_exist:
        resp = input("Index exists. Rebuild? [y/n]: ").strip().lower()
        if resp != "y":
            print("Skipped.")
            sys.exit(0)

    main()

