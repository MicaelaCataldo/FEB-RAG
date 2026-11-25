"""Create a reproducible 1,000-query validation split from ESCI training queries.
The validation queries are sampled uniformly at random without replacement from the official training queries, 
and the official test queries are left untouched.
The output is a Parquet file containing the selected query IDs, along with a manifest JSON file describing the 
sampling process and the resulting split sizes. 
The SHA256 digest of the validation query IDs is included in the manifest for reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qrels",
        type=Path,
        default=Path("data/processed/evaluable/query_product_labels.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/splits/validation_queries.parquet"),
    )
    parser.add_argument("--n-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

#initial checks
    if args.n_queries <= 0:
        parser.error("--n-queries must be positive")
    if not args.qrels.is_file():
        parser.error(f"Input Parquet not found: {args.qrels}")

    manifest_path = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest_path.exists():
        parser.error("Validation split or manifest already exists; refusing to overwrite")

    #read the official qrels and validate the splits 
    #we do not load every column, only the query_id and split columns are needed for this operation
    qrels = pd.read_parquet(args.qrels, columns=["query_id", "split"])
    if qrels[["query_id", "split"]].isna().any().any():
        raise ValueError("Found missing query IDs or split values")
    
#ids are split into train and test sets
    train_ids = set(qrels.loc[qrels["split"].eq("train"), "query_id"].astype(str))
    test_ids = set(qrels.loc[qrels["split"].eq("test"), "query_id"].astype(str))

    unknown_splits = set(qrels["split"].astype(str)) - {"train", "test"}
    if unknown_splits:
        raise ValueError(f"Unexpected official splits: {sorted(unknown_splits)}")
    if train_ids & test_ids:
        raise ValueError("Query IDs overlap between official train and test splits")
    if len(train_ids) <= args.n_queries:
        raise ValueError("Not enough training queries to reserve validation queries")

    # Sorting before sampling makes selection independent of Parquet row order.
    sorted_train_ids = np.array(sorted(train_ids), dtype=object)
    rng = np.random.default_rng(args.seed)
    # Sample validation queries uniformly at random without replacement from the official training queries.
    selected = sorted(rng.choice(sorted_train_ids, size=args.n_queries, replace=False).tolist())
    if len(selected) != args.n_queries or len(set(selected)) != args.n_queries:
        raise AssertionError("Validation IDs are not unique")
    if set(selected) & test_ids:
        raise AssertionError("Validation IDs intersect the official test split")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary output exists: {temporary}")

    pd.DataFrame({"query_id": selected}).to_parquet(temporary, index=False)
    temporary.replace(args.output)

    digest = hashlib.sha256("\n".join(selected).encode("utf-8")).hexdigest()
    report = {
        "source_qrels": str(args.qrels.resolve()),
        "official_train_query_count": len(train_ids),
        "official_test_query_count": len(test_ids),
        "validation_query_count": len(selected),
        "remaining_training_query_count": len(train_ids) - len(selected),
        "sampling": "uniform random without replacement over sorted unique train query IDs",
        "seed": args.seed,
        "validation_ids_sha256": digest,
        "output": str(args.output.resolve()),
        "test_split_untouched": True,
    }
    manifest_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    manifest_tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_tmp.replace(manifest_path)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
