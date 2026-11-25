"""Phase B: retrieve lexical and semantic product rankings and combine them with RRF.

This module uses the product indexes built in Phase A. 

"""
from __future__ import annotations
import argparse

import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np


DEFAULT_BM25_INDEX = "outputs/indexes/evaluable/products_bm25.sqlite"
DEFAULT_DENSE_DIR = "outputs/indexes/evaluable/products_dense"
DEFAULT_QRELS = "data/processed/evaluable/query_product_labels.parquet"


#text tokenization for FTS queries
#returns a list of lowercased tokens.
def tokenize(text):
    return re.findall(r'[^\W_]+', text.lower(), flags=re.UNICODE)

#full-text search query generation for SQLite FTS5
def fts_query(text):
    toks = tokenize(text)
    if not toks: return None
    #Every token is quoted, so FTS operators in user input are never executed.
    return ' OR '.join('"' + tok.replace('"','""') + '"' for tok in toks)

#example query : Wireless Bluetooth Headphones for Running!
#after tokenization and FTS query generation, it becomes:['wireless', 'bluetooth', 'headphones', 'for', 'running']
#after FTS query generation, it becomes: '"wireless" OR "bluetooth" OR "headphones" OR "for" OR "running"'


#function to connect to SQLite database, with optional read-only mode
def connection(path, readonly=False):
    if readonly:
        db = sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro', uri=True)
    else:
        db = sqlite3.connect(str(path))
    db.execute('PRAGMA busy_timeout=30000') #in case of database lock, wait for 30 seconds before raising an error
    return db

#parameters are: db connection, query string, and k (number of results to return)
def bm25_retrieve(db, query, k):
    #query turns into a FTS query expression
    expression=fts_query(query)
    if not expression: return []

#BM25 field weights (in index column order): product_id=0, title=4,
#brand=1.5, color=1, bullets=1.5, description=1.
#Higher weights increase a field's contribution to the relevance score
#The title receives the highest weight, while brand and bullet points
#are given intermediate importance. These weights are manually assigned

    res=db.execute('''SELECT product_id, bm25(products,0,4,1.5,1,1.5,1) AS rank_score
                      FROM products WHERE products MATCH ? ORDER BY rank_score LIMIT ?''',(expression,k))
    return [(pid,float(-score)) for pid,score in res.fetchall()]

bm25_connection = connection




def load_model(name, device):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device=device)

#open a FAISS index and its associated product ID mapping, and set the number of probes for approximate search
def open_index(index_dir, nprobe, threads):
    root = Path(index_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    faiss.omp_set_num_threads(threads)
    index = faiss.read_index(str(root / manifest["index"]))
    index.nprobe = nprobe
    ids = np.load(root / manifest["id_mapping"], mmap_mode="r")
    if len(ids) != index.ntotal or len(ids) != manifest["products"]:
        raise ValueError("Incoerenza indice / product_ids / manifest")
    return index, ids, manifest

#retrieve the top-k most similar products to a query using a dense vector index and a sentence transformer model
def dense_retrieve(index, ids, model, query, k):
    qv = np.asarray(model.encode([query], normalize_embeddings=True), dtype="float32")
    distances, offsets = index.search(qv, k)
    #return a list of tuples containing the product ID and its corresponding similarity score for the top-k results
    return [(str(ids[int(i)]), float(score)) for i, score in zip(offsets[0], distances[0]) if i >= 0]

#implementation of Reciprocal Rank Fusion (RRF) to combine two ranked lists of products,
#  where absent items contribute zero to the final score. 
# The function takes in two ranked lists (bm25_results and dense_results), 
# a parameter rrf_k that controls the influence of rank positions, and top_k 
# which specifies the number of top results to return. The function returns a 
# sorted list of product IDs and their corresponding RRF scores, limited to the top_k results.
def reciprocal_rank_fusion(bm25_results, dense_results, rrf_k=60, top_k=10):
    """Rank fusion: rank positions start at 1, absent items contribute zero."""
    scores = defaultdict(float)
    for ranking in (bm25_results, dense_results):
        seen = set()
        for rank, (product_id, _raw_score) in enumerate(ranking, start=1):
            pid = str(product_id)
            if pid not in seen:
                scores[pid] += 1.0 / (rrf_k + rank)
                seen.add(pid)
    # Deterministic ties independent of dict iteration order.
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

class HybridRetriever:
    #constructor for the HybridRetriever class, which initializes the BM25 and dense retrieval components
    def __init__(self, bm25_index, dense_index_dir, nprobe, threads, device):
        self.db = bm25_connection(bm25_index, readonly=True)
        try:
            self.index, self.ids, manifest = open_index(dense_index_dir, nprobe, threads)
            self.model = load_model(manifest["model"], device)
            self.model_name = manifest["model"]
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()
#search function that retrieves product rankings using both BM25 and 
# dense retrieval methods, and combines the results using Reciprocal Rank Fusion (RRF)
    def search(self, query, candidate_k, top_k, rrf_k):
        bm25 = bm25_retrieve(self.db, query, candidate_k)
        dense = dense_retrieve(self.index, self.ids, self.model, query, candidate_k)
        return reciprocal_rank_fusion(bm25, dense, rrf_k=rrf_k, top_k=top_k)

def main():
    """Run BM25, Dense Retrieval and RRF from the command line."""

    parser = argparse.ArgumentParser(
        description="FEB-RAG Phase B: hybrid product retrieval using BM25, FAISS and RRF."
    )

    parser.add_argument(
        "--query",
        required=True,
        help="Search query."
    )
    parser.add_argument(
        "--bm25-index",
        default=DEFAULT_BM25_INDEX,
        help="Path to the BM25 SQLite index."
    )
    parser.add_argument(
        "--dense-index-dir",
        default=DEFAULT_DENSE_DIR,
        help="Directory containing the FAISS index."
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=200,
        help="Number of products retrieved by each retrieval method."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of final RRF-ranked products."
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF rank smoothing constant."
    )
    parser.add_argument(
        "--nprobe",
        type=int,
        default=64,
        help="Number of FAISS IVF lists searched per query."
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Number of FAISS CPU threads."
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
        help="Device used for MiniLM query encoding."
    )

    args = parser.parse_args()

    # Validate the parameters before loading indexes.
    if args.candidate_k < 1 or args.top_k < 1:
        parser.error("--candidate-k and --top-k must be positive")
    if args.rrf_k < 0 or args.nprobe < 1 or args.threads < 1:
        parser.error("--rrf-k must be non-negative; --nprobe and --threads must be positive")

    # Load the existing product indexes and embedding model.
    retriever = HybridRetriever(
        bm25_index=args.bm25_index,
        dense_index_dir=args.dense_index_dir,
        nprobe=args.nprobe,
        threads=args.threads,
        device=args.device
    )

    try:
        # Retrieve and fuse the two rankings.
        results = retriever.search(
            query=args.query,
            candidate_k=args.candidate_k,
            top_k=args.top_k,
            rrf_k=args.rrf_k
        )

        print(f"\nQuery: {args.query}")
        print(f"BM25/Dense candidate_k: {args.candidate_k}")
        print(f"RRF k: {args.rrf_k}")
        print("\nTOP RRF RESULTS")

        for rank, (product_id, score) in enumerate(results, start=1):
            print(f"{rank:3d}. {product_id} | RRF={score:.6f}")

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
