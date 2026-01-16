#!/usr/bin/env python3
"""
04_visualize.py

Create 2D maps for:
- TF-IDF  -> (doc_svd.npy or SVD(100)) -> UMAP 2D
- E5      -> UMAP 2D

Saves four PNGs (KMeans/HDBSCAN overlays for both representations) and an
augmented CSV with coordinates.

Usage:
  python 04_visualize.py \
    --clusters frageladan_clusters.csv \
    --tfidf-dir artifacts_tfidf \
    --out-dir viz \
    --embeddings-cache e5_embeddings.npy

Dependencies:
  pip install pandas numpy scipy scikit-learn umap-learn matplotlib
"""
import argparse, os, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.decomposition import TruncatedSVD
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def umap_2d(X, random_state=42, n_neighbors=15, min_dist=0.1):
    # Reducing high-dimensional vectors to 2D
    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist, random_state=random_state)
    return reducer.fit_transform(X)

def load_embeddings_cache(cache_path):
    if cache_path and os.path.exists(cache_path):
        return np.load(cache_path)
    raise FileNotFoundError("E5 embeddings cache not found. Please run step 03 first.")

def load_tfidf_reduced(tfidf_dir: Path, n_components: int = 100):
    doc_svd = tfidf_dir / "doc_svd.npy"
    if doc_svd.exists():
        return np.load(doc_svd)
    # If SVD wasn't saved, computing it on the fly
    X = load_npz(tfidf_dir / "tfidf.npz")
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    Xr = svd.fit_transform(X)
    return Xr.astype(np.float32)

def ensure_same_order(cluster_ids, tfidf_ids_path):
    # Checking alignment between the CSV interactions and TF-IDF matrix rows
    tfidf_ids = Path(tfidf_ids_path).read_text(encoding="utf-8").splitlines()
    if len(tfidf_ids) != len(cluster_ids):
        raise RuntimeError(f"Row count mismatch: clusters={len(cluster_ids)} vs tfidf_ids={len(tfidf_ids)}")
    if tfidf_ids != list(map(str, cluster_ids)):
        raise RuntimeError("ID order mismatch. Need to rebuild if data changed.")

def scatter(coords, labels, title, out_png):
    # Plotting 2D points with colors based on labels
    plt.figure(figsize=(8, 8))
    plt.scatter(coords[:, 0], coords[:, 1], s=6, alpha=0.7,
                c=labels if labels is not None else None)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", required=True, help="CSV from step 03 with id,text and four cluster columns")
    ap.add_argument("--tfidf-dir", required=True, help="Directory with TF-IDF artifacts (tfidf.npz, doc_ids.txt, optional doc_svd.npy)")
    ap.add_argument("--out-dir", required=True, help="Output directory for PNGs and CSV")
    ap.add_argument("--embeddings-cache", default="e5_embeddings.npy", help="Path used in step 03")
    ap.add_argument("--umap-neighbors", type=int, default=15)
    ap.add_argument("--umap-min-dist", type=float, default=0.1)
    ap.add_argument("--tfidf-svd-components", type=int, default=100, help="If doc_svd.npy missing, SVD size to compute")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tfidf_dir = Path(args.tfidf_dir)

    # 1. Reading cluster labels from CSV
    clus_df = pd.read_csv(args.clusters)
    ids = clus_df["id"].astype(str).tolist()

    # 2. Verifying row order matches
    ensure_same_order(ids, tfidf_dir / "doc_ids.txt")

    # 3. Getting TF-IDF vectors
    tfidf_reduced = load_tfidf_reduced(tfidf_dir, n_components=args.tfidf_svd_components)

    # 4. Running UMAP on TF-IDF
    tfidf_coords = umap_2d(tfidf_reduced, n_neighbors=args.umap_neighbors, min_dist=args.umap_min_dist)
    scatter(tfidf_coords, clus_df.get("kmeans_tfidf", None),
            "TF-IDF → (SVD) → UMAP (KMeans)",
            os.path.join(args.out_dir, "tfidf_umap_kmeans.png"))
    scatter(tfidf_coords, clus_df.get("hdbscan_tfidf", None),
            "TF-IDF → (SVD) → UMAP (HDBSCAN)",
            os.path.join(args.out_dir, "tfidf_umap_hdbscan.png"))

    # 5. Running UMAP on E5 embeddings
    embs = load_embeddings_cache(args.embeddings_cache)
    if embs.shape[0] != len(ids):
        raise RuntimeError("E5 embeddings count mismatch with clusters rows.")
    e5_coords = umap_2d(embs, n_neighbors=args.umap_neighbors, min_dist=args.umap_min_dist)
    scatter(e5_coords, clus_df.get("kmeans_e5", None),
            "E5 embeddings → UMAP (KMeans)",
            os.path.join(args.out_dir, "e5_umap_kmeans.png"))
    scatter(e5_coords, clus_df.get("hdbscan_e5", None),
            "E5 embeddings → UMAP (HDBSCAN)",
            os.path.join(args.out_dir, "e5_umap_hdbscan.png"))

    # 6. Saving coordinates
    out = clus_df.copy()
    out["tfidf_x"], out["tfidf_y"] = tfidf_coords[:, 0], tfidf_coords[:, 1]
    out["e5_x"], out["e5_y"] = e5_coords[:, 0], e5_coords[:, 1]
    out_csv = os.path.join(args.out_dir, "frageladan_with_coords.csv")
    out.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved figures and {out_csv}")

if __name__ == "__main__":
    main()
