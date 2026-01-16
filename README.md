# Swedish FAQ Clustering Project

## Description
This project analyzes and clusters Frequently Asked Questions (FAQs) from the Swedish "Frågelådan" dataset. The goal is to explore different clustering techniques (TF-IDF vs. E5 Embeddings, K-Means vs. HDBSCAN) to identify recurring themes and semantic groups within the data.

## Project Structure

```
├── data/                  # Data storage
│   ├── raw/               # Raw JSON downloads from the API
│   └── ...
├── scripts/               # Python scripts for the analysis pipeline
│   ├── 01_fetch_frageladan.py
│   ├── 02_tfidf_vectors.py
│   ├── 03_cluster.py
│   ├── 04_visualize.py
│   ├── 05_export_clusters.py
│   └── 06_report.py
├── artifacts_tfidf/       # Saved TF-IDF vectorizer and SVD components
├── cluster_exports/       # CSV files containing cluster content summaries
├── report_final/          # Final analysis report and visualizations
└── requirements.txt       # Python dependencies
```

## Pipeline Execution

The analysis is divided into sequential steps. Run the scripts in the following order:

1.  **Fetch Data**
    Downloads the FAQ data from the source API and converts it to a structured JSONL/CSV format.
    ```bash
    python scripts/01_fetch_frageladan.py --base <URL>
    ```

2.  **Generate TF-IDF Vectors**
    Preprocesses text and creates TF-IDF vectors, identifying important keywords.
    ```bash
    python scripts/02_tfidf_vectors.py --input data/raw/frageladan/exports/qna_texts.jsonl
    ```

3.  **Run Clustering**
    Performs K-Means and HDBSCAN clustering using both TF-IDF features and E5 embeddings.
    ```bash
    python scripts/03_cluster.py --texts data/raw/frageladan/exports/qna_texts.jsonl --tfidf-dir artifacts_tfidf --out frageladan_clusters.csv
    ```

4.  **Visualize Results**
    Generates UMAP plots to visualize the clusters in a 2D space.
    ```bash
    python scripts/04_visualize.py --csv frageladan_clusters.csv --tfidf-dir artifacts_tfidf --out-dir viz
    ```

5.  **Export Summaries**
    Creates readable CSV files summarizing the content of each cluster.
    ```bash
    python scripts/05_export_clusters.py --csv frageladan_clusters.csv --tfidf-dir artifacts_tfidf --out-dir cluster_exports
    ```

6.  **Generate Report**
    Produces the final Markdown report and sensitivity analysis plots.
    ```bash
    python scripts/06_report.py --texts data/raw/frageladan/exports/qna_texts.jsonl --out-dir report_final
    ```

## Evaluation
The final report (`report_final/report_summary.md`) contains:
- Silhouette Scores for clustering performance comparison.
- Top keywords (Themes) for identifying cluster topics.
- Sensitivity analysis for HDBSCAN parameters and SVD components.
