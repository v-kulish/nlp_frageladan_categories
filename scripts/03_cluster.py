#!/usr/bin/env python3
"""
03_cluster.py

Run clustering for:
- TF-IDF (KMeans + HDBSCAN)  [uses SVD-reduced TF-IDF]
- E5   (KMeans + HDBSCAN)

Inputs:
  --texts           path to qna_texts.jsonl or .csv (must have id,text)
  --tfidf-dir       directory from TF-IDF step (expects tfidf.npz and optionally doc_svd.npy)
Outputs:
  CSV with columns: id, text, kmeans_tfidf, hdbscan_tfidf, kmeans_e5, hdbscan_e5

Example:
  python 03_cluster.py \
    --texts data/raw/frageladan/exports/qna_texts.jsonl \
    --tfidf-dir artifacts_tfidf \
    --out frageladan_clusters.csv \
    --k 30 --hdbscan-min-size 25 --hdbscan-min-samples 5 \
    --embeddings-cache e5_embeddings.npy

Dependencies:
  pip install pandas numpy scipy scikit-learn hdbscan sentence-transformers torch
"""
import argparse, os, json, csv
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

# Helper functions to load texts and vectors
def load_texts(path: str):
    p = Path(path)
    ids, texts = [], []
    if p.suffix.lower() == ".jsonl":
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                ids.append(str(o.get("id")))
                texts.append(str(o.get("text", "")))
    elif p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        if not {"id","text"}.issubset(df.columns):
            raise ValueError("CSV must have columns: id,text")
        ids = df["id"].astype(str).tolist()
        texts = df["text"].astype(str).tolist()
    else:
        raise ValueError("Unsupported texts format; use .jsonl or .csv")
    return ids, texts

def maybe_load_tfidf_svd(tfidf_dir: Path, n_components: int):
    # Try loading precomputed SVD matrix first
    doc_svd_path = tfidf_dir / "doc_svd.npy"
    if doc_svd_path.exists():
        return np.load(doc_svd_path)
    # If not found, compute it on the fly from the sparse TF-IDF matrix
    X = load_npz(tfidf_dir / "tfidf.npz")
    from sklearn.decomposition import TruncatedSVD
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    Xr = svd.fit_transform(X)
    return Xr.astype(np.float32)

# Function to get E5 embeddings
def load_e5_embeddings(texts, cache_path=None, use_cpu=False):
    # Load from cache if available to save time
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    
    # Otherwise using SentenceTransformers
    from sentence_transformers import SentenceTransformer
    import torch
    device = "cpu" if use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
    
    # Adding prefix as required by E5 model
    prefixed = [f"passage: {t}" for t in texts]
    embs = model.encode(prefixed, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    embs = embs.astype(np.float32)
    
    if cache_path:
        np.save(cache_path, embs)
    return embs

# Wrappers for clustering algorithms
def cluster_kmeans_dense(X, k=30):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    return km.fit_predict(X)

def cluster_hdbscan_dense(X, min_cluster_size=25, min_samples=5):
    # HDBSCAN helps find density-based clusters and identifies noise (-1)
    import hdbscan
    cl = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                         min_samples=min_samples,
                         metric="euclidean",
                         prediction_data=True)
    return cl.fit_predict(X)

# Main execution logic
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True, help="Path to qna_texts.jsonl or .csv (id,text)")
    ap.add_argument("--tfidf-dir", required=True, help="Directory with tfidf.npz (and optional doc_svd.npy)")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--k", type=int, default=30, help="KMeans k")
    ap.add_argument("--hdbscan-min-size", type=int, default=25)
    ap.add_argument("--hdbscan-min-samples", type=int, default=5)
    ap.add_argument("--tfidf-svd-components", type=int, default=100, help="SVD size if doc_svd.npy not present")
    ap.add_argument("--embeddings-cache", default=None, help="Optional .npy cache for E5 embeddings")
    ap.add_argument("--cpu", action="store_true", help="Force CPU for E5 embeddings")
    args = ap.parse_args()

    tfidf_dir = Path(args.tfidf_dir)

    # 1. Loading texts
    ids, texts = load_texts(args.texts)
    n_docs = len(ids)

    # 2. Getting TF-IDF vectors (SVD reduced)
    tfidf_reduced = maybe_load_tfidf_svd(tfidf_dir, n_components=args.tfidf_svd_components)
    if tfidf_reduced.shape[0] != n_docs:
        raise RuntimeError(f"Row count mismatch: texts={n_docs}, tfidf_reduced={tfidf_reduced.shape[0]}.")

    # 3. Clustering on TF-IDF
    kmeans_tfidf = cluster_kmeans_dense(tfidf_reduced, k=args.k)
    hdbscan_tfidf = cluster_hdbscan_dense(tfidf_reduced,
                                          min_cluster_size=args.hdbscan_min_size,
                                          min_samples=args.hdbscan_min_samples)

    # 4. Getting E5 embeddings
    embs = load_e5_embeddings(texts, cache_path=args.embeddings_cache, use_cpu=args.cpu)
    if embs.shape[0] != n_docs:
        raise RuntimeError("E5 embeddings count mismatch with texts.")
    
    # 5. Clustering on E5
    kmeans_e5 = cluster_kmeans_dense(embs, k=args.k)
    hdbscan_e5 = cluster_hdbscan_dense(embs,
                                       min_cluster_size=args.hdbscan_min_size,
                                       min_samples=args.hdbscan_min_samples)

    # 6. Saving results to CSV
    out = pd.DataFrame({
        "id": ids,
        "text": texts,
        "kmeans_tfidf": kmeans_tfidf,
        "hdbscan_tfidf": hdbscan_tfidf,
        "kmeans_e5": kmeans_e5,
        "hdbscan_e5": hdbscan_e5,
    })
    out.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[ok] wrote {args.out} with {len(out)} rows.")

if __name__ == "__main__":
    main()
