#!/usr/bin/env python3
# scripts/05_export_clusters.py
import argparse
import os
import pandas as pd

METHODS = {
    "tfidf_kmeans":   "kmeans_tfidf",
    "tfidf_hdbscan":  "hdbscan_tfidf",
    "e5_kmeans":      "kmeans_e5",
    "e5_hdbscan":     "hdbscan_e5",
}

def make_summary(df: pd.DataFrame, col: str) -> pd.DataFrame:
    total = len(df)
    counts = df[col].value_counts(dropna=False).sort_index()
    # The index should be named 'cluster' before resetting
    counts = counts.rename("count")
    counts.index.name = "cluster"
    out = counts.reset_index()  # -> columns: ['cluster', 'count']
    out["fraction"] = out["count"] / total
    out["is_noise"] = (out["cluster"] == -1) if ("hdbscan" in col) else False
    return out[["cluster", "count", "fraction", "is_noise"]].sort_values("cluster")

def main():
    ap = argparse.ArgumentParser(description="Export per-method cluster summaries and assignments.")
    ap.add_argument("--in", dest="clusters_csv", default="frageladan_clusters.csv",
                    help="Input CSV with id,text and cluster columns (default: frageladan_clusters.csv)")
    ap.add_argument("--out-dir", default="cluster_exports",
                    help="Directory to save outputs (default: cluster_exports)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.clusters_csv)

    required = {"id", "text", *METHODS.values()}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in {args.clusters_csv}: {sorted(missing)}")

    # 1. Saving summary statistics (count and percentage per cluster)
    for method_name, col in METHODS.items():
        summary = make_summary(df, col)
        out_path = os.path.join(args.out_dir, f"{method_name}_summary.csv")
        summary.to_csv(out_path, index=False, encoding="utf-8")
        print(f"[ok] wrote {out_path}")

    # 2. Saving detailed assignments (ID, Text, Cluster) for manual review
    for method_name, col in METHODS.items():
        assign = df[["id", "text", col]].rename(columns={col: "cluster"})
        out_path = os.path.join(args.out_dir, f"{method_name}_assignments.csv")
        assign.to_csv(out_path, index=False, encoding="utf-8")
        print(f"[ok] wrote {out_path}")

    print("[done] All exports complete.")

if __name__ == "__main__":
    main()
