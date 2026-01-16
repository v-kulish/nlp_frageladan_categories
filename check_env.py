
import sys
import os
sys.path.append(os.path.join(os.getcwd(), 'scripts'))

try:
    import pandas as pd
    import numpy as np
    import scipy.sparse as sp
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    import hdbscan
    # Check local modules
    from scripts import 02_tfidf_vectors as tfidf_script
    from scripts import 03_cluster as cluster_script
    print("Imports successful")
except ImportError as e:
    print(f"Import failed: {e}")
except SyntaxError:
    # Python doesn't like '02_...' as module name in import statement usually
    print("Syntax error on import - likely the numbered filenames.")

# Check files
from pathlib import Path
if Path("data/raw/frageladan/exports/qna_texts.jsonl").exists():
    print("Data file exists")
else:
    print("Data file MISSING")

if Path("e5_embeddings.npy").exists():
    print("E5 embeddings exist")
