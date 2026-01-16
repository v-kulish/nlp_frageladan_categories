#!/usr/bin/env python3
"""
scripts/06_report.py

Generates a final report with:
1. Breakdown of Themes (TF-IDF + KMeans k=6) vs E5 + KMeans (k=6) vs HDBSCAN.
2. Parameter sensitivity analysis (Min/Max DF, SVD components, HDBSCAN params).
3. Visualizations of the sensitivity analysis.

Usage:
  python scripts/06_report.py --texts data/raw/frageladan/exports/qna_texts.jsonl --out-dir report_out
"""


import sys
import argparse
import importlib.util
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import silhouette_score
from collections import Counter

# Helper for dynamic imports
def import_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

# Loading the other scripts as modules
current_dir = Path(__file__).parent
tfidf_script = import_script("tfidf_vectors", current_dir / "02_tfidf_vectors.py")
cluster_script = import_script("cluster", current_dir / "03_cluster.py")

def get_top_terms(cluster_labels, docs_tokens, k=5):
    # Extract common terms for each cluster
    cluster_docs = {}
    for i, label in enumerate(cluster_labels):
        if label not in cluster_docs:
            cluster_docs[label] = []
        cluster_docs[label].extend(docs_tokens[i])
    
    themes = {}
    for label, tokens in cluster_docs.items():
        if label == -1: continue # skip noise
        counts = Counter(tokens)
        themes[label] = [t for t, c in counts.most_common(k)]
    return themes

def run_main_analysis(texts, ids, tfidf_maker, e5_embs, args):
    print("\n--- Running Main Analysis (k=6) ---")
    
    # 1. TF-IDF + KMeans
    print("Running TF-IDF + KMeans (k=6)...")
    if tfidf_maker.doc_svd is None:
         tfidf_maker.reduce_svd()
    
    tfidf_vecs = tfidf_maker.doc_svd
    km_tfidf = cluster_script.cluster_kmeans_dense(tfidf_vecs, k=6)
    
    # Finding themes
    themes_tfidf = get_top_terms(km_tfidf, tfidf_maker.docs_tokens, k=6)
    
    # 2. E5 + KMeans
    print("Running E5 + KMeans (k=6)...")
    km_e5 = cluster_script.cluster_kmeans_dense(e5_embs, k=6)
    themes_e5 = get_top_terms(km_e5, tfidf_maker.docs_tokens, k=6)
    
    # 3. HDBSCAN
    print("Running HDBSCAN...")
    hdb_tfidf = cluster_script.cluster_hdbscan_dense(tfidf_vecs, min_cluster_size=25, min_samples=5)
    
    # Calculating metrics
    sil_tfidf = silhouette_score(tfidf_vecs, km_tfidf)
    sil_e5 = silhouette_score(e5_embs, km_e5)
    
    # Noise ratio
    noise_ratio = (hdb_tfidf == -1).sum() / len(hdb_tfidf)
    
    report = []
    report.append(f"## Clustering Performance (k=6)")
    report.append(f"- **TF-IDF + KMeans**: Silhouette Score = {sil_tfidf:.3f}")
    report.append(f"- **E5 + KMeans**: Silhouette Score = {sil_e5:.3f}")
    report.append(f"- **HDBSCAN**: Noise Ratio = {noise_ratio:.1%}, Clusters Found = {len(set(hdb_tfidf)) - (1 if -1 in hdb_tfidf else 0)}")
    
    report.append("\n## Themes (TF-IDF + KMeans k=6)")
    for label in sorted(themes_tfidf.keys()):
        terms = ", ".join(themes_tfidf[label])
        report.append(f"- **Cluster {label}**: {terms}")

    report.append("\n## Themes (E5 + KMeans k=6)")
    for label in sorted(themes_e5.keys()):
        terms = ", ".join(themes_e5[label])
        report.append(f"- **Cluster {label}**: {terms}")
        
    return "\n".join(report)

def run_sensitivity_hdbscan(tfidf_vecs, out_dir):
    print("\n--- Running HDBSCAN Sensitivity ---")
    results = []
    min_sizes = [10, 20, 30, 40, 50, 60]
    min_samples_list = [5, 10, 15]
    
    for ms in min_sizes:
        for m_samp in min_samples_list:
            labels = cluster_script.cluster_hdbscan_dense(tfidf_vecs, min_cluster_size=ms, min_samples=m_samp)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            noise_ratio = (labels == -1).sum() / len(labels)
            results.append({
                "min_cluster_size": ms,
                "min_samples": m_samp,
                "n_clusters": n_clusters,
                "noise_ratio": noise_ratio
            })
            
    df = pd.DataFrame(results)
    
    # 1. Plot Noise Ratio
    plt.figure(figsize=(10, 5))
    for m_samp in min_samples_list:
        sub = df[df["min_samples"] == m_samp]
        plt.plot(sub["min_cluster_size"], sub["noise_ratio"], marker='o', label=f"Min Samples {m_samp}")
    
    plt.title("HDBSCAN Sensitivity: Noise Ratio")
    plt.ylabel("Noise Ratio")
    plt.xlabel("Min Cluster Size")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / "hdbscan_sensitivity_noise.png")
    plt.close()

    # 2. Plot Cluster Count
    plt.figure(figsize=(10, 5))
    for m_samp in min_samples_list:
        sub = df[df["min_samples"] == m_samp]
        plt.plot(sub["min_cluster_size"], sub["n_clusters"], marker='s', label=f"Min Samples {m_samp}")
        
    plt.title("HDBSCAN Sensitivity: Number of Clusters")
    plt.ylabel("Number of Clusters")
    plt.xlabel("Min Cluster Size")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / "hdbscan_sensitivity_clusters.png")
    plt.close()
    
    return df

def run_sensitivity_svd(maker, out_dir):
    print("\n--- Running SVD Sensitivity ---")
    # Using the sparse matrix to re-run SVD with different components
    results = []
    components_list = [50, 100, 200, 300]
    
    # Backup
    original_svd = maker.doc_svd
    
    max_components = min(maker.X.shape)
    valid_components = [c for c in components_list if c < max_components]
    if not valid_components:
        valid_components = [max_components - 1] if max_components > 1 else [1]
        
    for n_comp in valid_components:
        maker.svd_components = n_comp
        maker.reduce_svd() # Re-runs SVD
        
        # Checking silhouette score with fixed k=6
        labels = cluster_script.cluster_kmeans_dense(maker.doc_svd, k=6)
        sil = silhouette_score(maker.doc_svd, labels)
        
        results.append({
            "n_components": n_comp,
            "silhouette_k6": sil
        })
    
    # Restore
    maker.doc_svd = original_svd
    
    df = pd.DataFrame(results)
    
    plt.figure(figsize=(8, 5))
    plt.plot(df["n_components"], df["silhouette_k6"], marker='o')
    plt.title("SVD Sensitivity: Silhouette Score (k=6)")
    plt.ylabel("Silhouette Score")
    plt.xlabel("SVD Components")
    plt.grid(True, alpha=0.3)
    plt.savefig(out_dir / "svd_sensitivity.png")
    plt.close()
    
    return df



# Swedish stopwords
STOPWORDS_SV = {
    "och", "det", "att", "i", "en", "jag", "hon", "han", "inte", "men", "som", "för", "med", "till", 
    "den", "är", "var", "de", "på", "av", "man", "eller", "om", "men", "ska", "ett", "vid", "kan", 
    "nu", "ut", "när", "så", "har", "från", "vi", "du", "här", "där", "alla", "sitt", "sig", "också",
    "under", "vad", "om", "än", "får", "mot", "vill", "hur", "allt", "mycket", "sedan", "över", "s", "t",
    "n", "även", "något", "några", "någon"
}

def filter_stopwords(docs_tokens, stopwords):
    return [[t for t in toks if t not in stopwords] for toks in docs_tokens]

def run_tfidf_variations(maker, ids, texts, out_dir):
    print("\n--- Running TF-IDF Qualitative Variations ---")
    
    variations = [
        {
            "name": "Strict DF (max_df=0.1)",
            "params": {"min_df": 5, "max_df_ratio": 0.1, "ngram_max": 1, "use_stopwords": False}
        },
        {
            "name": "Stopwords Removed + max_df=0.3",
            "params": {"min_df": 5, "max_df_ratio": 0.3, "ngram_max": 1, "use_stopwords": True}
        },
        {
            "name": "Bigrams + Stopwords Removed + max_df=0.3",
            "params": {"min_df": 5, "max_df_ratio": 0.3, "ngram_max": 2, "use_stopwords": True}
        }
    ]
    
    report_lines = []
    
    # Backup original tokens
    original_tokens = maker.docs_tokens
    
    for v in variations:
        name = v["name"]
        p = v["params"]
        print(f"Running variation: {name}")
        
        # Setting config
        maker.min_df = p["min_df"]
        maker.max_df_ratio = p["max_df_ratio"]
        maker.ngram_max = p["ngram_max"]
        
        # Filtering tokens if requested
        if p["use_stopwords"]:
            maker.docs_tokens = filter_stopwords(original_tokens, STOPWORDS_SV)
        else:
            maker.docs_tokens = original_tokens
            
        # Re-running pipeline
        maker.build_vocab()
        maker.build_tfidf()
        # Cap SVD if needed
        max_k = min(maker.X.shape)
        maker.svd_components = min(100, max_k - 1) if max_k > 1 else 1
        maker.reduce_svd()
        
        # Clustering
        labels = cluster_script.cluster_kmeans_dense(maker.doc_svd, k=6)
        
        # Extracting themes
        themes = get_top_terms(labels, maker.docs_tokens, k=6)
        
        # Appending to report
        report_lines.append(f"\n### Variation: {name}")
        # Metrics
        sil = silhouette_score(maker.doc_svd, labels)
        report_lines.append(f"- Silhouette Score: {sil:.3f}")
        report_lines.append("- Themes:")
        
        for label in sorted(themes.keys()):
            terms = ", ".join(themes[label])
            report_lines.append(f"  - **Cluster {label}**: {terms}")

    return "\n".join(report_lines)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts", default="data/raw/frageladan/exports/qna_texts.jsonl")
    parser.add_argument("--out-dir", default="report_out")
    parser.add_argument("--test", action="store_true", help="Run on subset/quick mode")
    args = parser.parse_args()
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Loading texts
    ids, texts = cluster_script.load_texts(args.texts)
    if args.test:
        ids = ids[:100]
        texts = texts[:100]
        print("Running in TEST mode (100 docs)")

    # Initializing TF-IDF logic
    temp_tfidf_dir = out_dir / "temp_tfidf"
    temp_tfidf_dir.mkdir(parents=True, exist_ok=True)

    maker = tfidf_script.CreateTFIDF(
        input_jsonl=args.texts,
        out_dir=temp_tfidf_dir, # temporary artifacts
        svd_components=100, # default
        min_df=5,
        max_df_ratio=0.7
    )
    
    if args.test:
        # Overriding for test mode
        maker.doc_ids = ids
        maker.docs_tokens = [tfidf_script.normalize_and_tokenize(t) for t in texts]
        print("[test] Overriding docs with subset")
    else:
        maker.load_docs()

    maker.build_vocab()
    maker.build_tfidf()
        
    # Loading E5
    e5_cache_path = "e5_embeddings.npy"
    if args.test: 
        e5_cache_path = None # Don't use full cache for subset
        
    e5_embs = cluster_script.load_e5_embeddings(texts, cache_path=e5_cache_path)
    
    # --- Main Analysis ---
    main_report = run_main_analysis(texts, ids, maker, e5_embs, args)
    
    # --- Qualitative Variations (NEW) ---
    var_report = run_tfidf_variations(maker, ids, texts, out_dir)
    
    # --- Sensitivity ---
    # Resetting to defaults before sensitivity analysis
    maker.docs_tokens = [tfidf_script.normalize_and_tokenize(t) for t in texts]
    maker.min_df = 5
    maker.max_df_ratio = 0.7
    maker.ngram_max = 1
    maker.build_vocab()
    maker.build_tfidf()
        
    # 1. HDBSCAN
    if maker.doc_svd is None: 
        max_k = min(maker.X.shape)
        maker.svd_components = min(100, max_k - 1) if max_k > 1 else 1
        maker.reduce_svd()

    df_hdb = run_sensitivity_hdbscan(maker.doc_svd, out_dir)
    
    # 2. SVD
    df_svd = run_sensitivity_svd(maker, out_dir)
    
    # Writing Final Report
    with open(out_dir / "report_summary.md", "w") as f:
        f.write("# Final Analysis Report\n\n")
        f.write(main_report)
        f.write("\n\n## Qualitative TF-IDF Analysis\n")
        f.write(var_report)
        f.write("\n\n## Sensitivity Analysis\n")
        f.write("### HDBSCAN Sensitivity\n")
        f.write(df_hdb.to_string(index=False))
        f.write("\n\n### SVD Sensitivity\n")
        f.write(df_svd.to_string(index=False))
        
    print(f"\nReport generated at {out_dir / 'report_summary.md'}")
    print(f"Visualizations saved to {out_dir}")

if __name__ == "__main__":
    main()
