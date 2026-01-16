#!/usr/bin/env python3
# scripts/02_tfidf_vectors.py
import os
import re
import json
import math
import gzip
import argparse
import numpy as np
import scipy.sparse as sp
from collections import defaultdict
from pathlib import Path
from sklearn.decomposition import TruncatedSVD

# Helper to removing weird punctuation/whitespace
PUNCT_WS_RE = re.compile(r"[^0-9A-Za-zÅÄÖåäöÉéÈèÛûÜüËëÏïÀàÁáÓóÖöØøÆæÇçÑñŒœßĞğİıŞşÂâÊêÎîÔôÛû]+")

def normalize_and_tokenize(text: str, lower: bool = True):
    if text is None:
        return []
    if lower:
        text = text.lower()
    # remove newlines -> space
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    # remove punctuation -> space
    text = PUNCT_WS_RE.sub(" ", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text.split() if text else []

class CreateTFIDF:
    def __init__(self,
                 input_jsonl: str,
                 out_dir: str = "artifacts_tfidf",
                 svd_components: int = 300,
                 min_df: int = 5,
                 max_df_ratio: float = 0.7,
                 ngram_max: int = 1,
                 lower: bool = True):
        # Configuration for the TF-IDF pipeline
        self.input_jsonl = input_jsonl
        self.out_dir = Path(out_dir)
        self.svd_components = svd_components
        self.min_df = min_df
        self.max_df_ratio = max_df_ratio
        self.ngram_max = ngram_max
        self.lower = lower

        self.doc_ids = []
        self.docs_tokens = []   # list of token lists
        self.vocab = None       # list[str]
        self.vocab_index = None # dict[str -> int]
        self.X = None           # csr_matrix (docs x terms)
        self.idf = None         # np.ndarray [terms]
        self.doc_svd = None     # np.ndarray (docs x svd_components)

    def _generate_ngrams(self, toks):
        if self.ngram_max <= 1:
            for t in toks:
                yield t
        else:
            for n in range(1, self.ngram_max + 1):
                for i in range(0, len(toks) - n + 1):
                    yield " ".join(toks[i:i+n])

    # Loading documents
    def load_docs(self):
        ids, texts = [], []
        with open(self.input_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ids.append(str(obj.get("id")))
                texts.append(str(obj.get("text", "")))
        self.doc_ids = ids
        self.docs_tokens = [normalize_and_tokenize(t, lower=self.lower) for t in texts]
        print(f"[load] {len(self.doc_ids)} documents loaded from {self.input_jsonl}")

    # Building vocabulary (filtering by Min/Max DF)
    def build_vocab(self):
        N = len(self.docs_tokens)
        df_counts = defaultdict(int)
        for toks in self.docs_tokens:
            seen = set(self._generate_ngrams(toks))
            for tok in seen:
                df_counts[tok] += 1

        vocab = []
        max_df = self.max_df_ratio * N
        for tok, df in df_counts.items():
            if df >= self.min_df and df <= max_df:
                vocab.append(tok)

        vocab.sort()
        self.vocab = vocab
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}
        print(f"[vocab] {len(self.vocab)} terms kept "
              f"(min_df={self.min_df}, max_df_ratio={self.max_df_ratio})")

        # Calculating IDF with smoothing
        idf = np.zeros(len(self.vocab), dtype=np.float32)
        for w, j in self.vocab_index.items():
            df = df_counts[w]
            idf[j] = math.log((N + 1) / (df + 1)) + 1.0
        self.idf = idf

    # Creating the sparse matrix
    def build_tfidf(self):
        indptr = [0]
        indices = []
        data = []
        for toks in self.docs_tokens:
            tf_counts = defaultdict(int)
            for tok in self._generate_ngrams(toks):
                j = self.vocab_index.get(tok)
                if j is not None:
                    tf_counts[j] += 1
            if tf_counts:
                # Calculating TF * IDF for this doc
                js = np.fromiter(tf_counts.keys(), dtype=np.int32)
                vals = np.fromiter(tf_counts.values(), dtype=np.float32) * self.idf[js]
                # L2 normalizing the row
                norm = np.linalg.norm(vals)
                if norm > 0:
                    vals = vals / norm
                indices.extend(js.tolist())
                data.extend(vals.tolist())
            indptr.append(len(indices))

        X = sp.csr_matrix((np.array(data, dtype=np.float32),
                           np.array(indices, dtype=np.int32),
                           np.array(indptr, dtype=np.int32)),
                          shape=(len(self.docs_tokens), len(self.vocab)),
                          dtype=np.float32)
        self.X = X
        print(f"[tfidf] matrix shape: {self.X.shape} (docs x terms)")

    # Reducing dimensions with SVD (LSA)
    def reduce_svd(self):
        if self.svd_components and self.svd_components > 0:
            svd = TruncatedSVD(n_components=self.svd_components, random_state=42)
            self.doc_svd = svd.fit_transform(self.X)
            print(f"[svd] reduced to {self.doc_svd.shape[1]} dims; explained variance sum="
                  f"{svd.explained_variance_ratio_.sum():.3f}")
            
            np.save(self.out_dir / "svd_explained_variance_ratio.npy",
                    svd.explained_variance_ratio_.astype(np.float32))
        else:
            self.doc_svd = None
            print("[svd] skipped")

    # Saving everything for the next steps
    def save(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # 1. Sparse TF-IDF
        sp.save_npz(self.out_dir / "tfidf.npz", self.X)
        # 2. Vocab & IDF
        (self.out_dir / "vocab.txt").write_text("\n".join(self.vocab), encoding="utf-8")
        np.save(self.out_dir / "idf.npy", self.idf)
        (self.out_dir / "doc_ids.txt").write_text("\n".join(self.doc_ids), encoding="utf-8")
        # 3. Dense Matrix (if SVD was run)
        if self.doc_svd is not None:
            np.save(self.out_dir / "doc_svd.npy", self.doc_svd.astype(np.float32))

        # Metadata
        meta = {
            "num_docs": len(self.doc_ids),
            "num_terms": len(self.vocab),
            "min_df": self.min_df,
            "max_df_ratio": self.max_df_ratio,
            "ngram_max": self.ngram_max,
            "lower": self.lower,
            "svd_components": self.svd_components,
            "source": str(self.input_jsonl),
        }
        (self.out_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[save] wrote artifacts to {self.out_dir}")

    # Execution pipeline
    def run(self):
        self.load_docs()
        self.build_vocab()
        self.build_tfidf()
        self.reduce_svd()
        self.save()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build TF-IDF matrix and reduce with SVD.")
    ap.add_argument("--in", dest="input_jsonl",
                    default="data/raw/frageladan/exports/qna_texts.jsonl")
    ap.add_argument("--out-dir", dest="out_dir", default="artifacts_tfidf")
    ap.add_argument("--svd-components", type=int, default=300)
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--max-df", type=float, default=0.7)
    ap.add_argument("--ngram-max", type=int, default=1)
    ap.add_argument("--no-lower", action="store_true", help="Do NOT lowercase")
    args = ap.parse_args()

    maker = CreateTFIDF(
        input_jsonl=args.input_jsonl,
        out_dir=args.out_dir,
        svd_components=args.svd_components,
        min_df=args.min_df,
        max_df_ratio=args.max_df,
        ngram_max=args.ngram_max,
        lower=(not args.no_lower),
    )
    maker.run()
