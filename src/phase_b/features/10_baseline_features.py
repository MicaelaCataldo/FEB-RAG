"""Phase B: compute the 14 retrieval and product-metadata features for LambdaMART.

"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

FEATURES = [
    "bm25_score", "dense_score", "bm25_rank_inv", "dense_rank_inv",
    "rrf_score", "title_overlap", "brand_overlap", "color_overlap",
    "bullets_overlap", "description_overlap", "title_length",
    "description_length", "in_bm25", "in_dense",
]


#function used to compute the unique lowercase alphanumeric tokens from a value
def tokens(value):
    """Return unique lowercase alphanumeric tokens from a value."""
    return set(re.findall(r"[^\W_]+", str(value or "").lower(), flags=re.UNICODE))


def overlap(query_tokens, value):
    """Return the fraction of query tokens also found in a metadata field."""
    if not query_tokens:
        return 0.0
            #overlap is computed as the number of query tokens that are also found in the metadata 
            # field divided by the total number of query tokens. If there are no query tokens, 
            # the overlap is defined to be 0.0 to avoid division by zero.
    return len(query_tokens & tokens(value)) / len(query_tokens)


#function to compute the 14 original baseline features
def metadata_for_products(path: str, ids: list[str]) -> dict[str, dict]:
    """Load metadata for the requested product IDs from the product Parquet file."""
    if not ids:
        return {}
    con = duckdb.connect()
    try:
        data = pd.DataFrame({'product_id': ids})
        con.register('requested', data)
        sql = """
            SELECT p.product_id, p.product_title, p.product_brand, p.product_color,
                   p.product_bullet_point, p.product_description
            FROM read_parquet(?) p
            INNER JOIN requested r ON p.product_id = r.product_id
        """
        rows = con.execute(sql, [str(Path(path).resolve())]).fetchdf().to_dict('records')
        if len(rows) != len(ids):
            missing = set(ids) - {str(r['product_id']) for r in rows}
            raise ValueError(
                f'Missing metadata for {len(missing)} products, examples: {sorted(missing)[:5]}'
            )
        return {str(row['product_id']): row for row in rows}
    finally:
        con.close()

#function to compute the 14 original baseline features
def str_value(value):
    """Convert missing and list-valued metadata to a stable string."""
    if value is None:
        return ''
    if isinstance(value, (list, tuple, np.ndarray)):
        return ' '.join(str_value(v) for v in value)
    try:
        if bool(pd.isna(value)):
            return ''
    except (TypeError, ValueError):
        pass
    return str(value)

# Retrieval scores and ranks are computed by the hybrid retriever
# and passed through the dataset preparation pipeline.
# This function combines them with product metadata to build
# the 14 numerical features used by the baseline model.
def product_features(query: str, base: dict, meta: dict) -> dict:
    """Compute the 14 original baseline features"""
    q = tokens(query)
    title = str_value(meta['product_title'])
    description = str_value(meta['product_description'])
    bullet = str_value(meta['product_bullet_point'])
    rank_b = base['bm25_rank']
    rank_d = base['dense_rank']
    return {
        #metadata features are computed based on the overlap between the query tokens and 
        # the product metadata fields, as well as the length of the title and description. 
        # The retrieval features include the BM25 and dense scores, their inverse ranks, and the RRF score. 
        # The in_bm25 and in_dense features indicate whether the product was retrieved by the respective retrieval methods.
        'bm25_score': float(base['bm25_score']),
        'dense_score': float(base['dense_score']),
        'bm25_rank_inv': 1.0 / rank_b if rank_b else 0.0,
        'dense_rank_inv': 1.0 / rank_d if rank_d else 0.0,
        'rrf_score': float(base['rrf_score']),
        'title_overlap': overlap(q, title),
        'brand_overlap': overlap(q, str_value(meta['product_brand'])),
        'color_overlap': overlap(q, str_value(meta['product_color'])),
        'bullets_overlap': overlap(q, bullet),
        'description_overlap': overlap(q, description),
        'title_length': float(len(str(title))),
        'description_length': float(len(str(description))),
        'in_bm25': float(rank_b > 0),
        'in_dense': float(rank_d > 0),
    }
