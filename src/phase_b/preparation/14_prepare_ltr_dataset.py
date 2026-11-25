"""Prepare ESCI judged-candidate LambdaMART datasets with 23 feature columns.

The same feature rows are used by Baseline (14 columns), BaselineReviews
(19 columns), and BaselineReviewsUserFeedback (23 columns). Query-level Parquet
shards and gzipped evidence bundles support restart without recomputation.
ESCI labels are targets, never predictors. Test judgments remain untouched.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# Import the retrieval, feature extraction, and utility modules.
retrieval = importlib.import_module('src.phase_b.retrieval.09_product_hybrid')
baseline = importlib.import_module('src.phase_b.features.10_baseline_features')
reviews = importlib.import_module('src.phase_b.features.11_review_features')
feedback_module = importlib.import_module('src.phase_b.features.12_user_feedback_features')
utils = importlib.import_module('src.phase_b.features.13_feature_utils')

# Import the sentence-aware Review Knowledge Base.
review_kb_module = importlib.import_module('src.phase_a.indexing.08_review_kb_sentence_aware')


FEATURES = baseline.FEATURES + reviews.REVIEW_FEATURES + feedback_module.USER_FEATURES
GRADES = {'E': 3, 'S': 2, 'C': 1, 'I': 0}
LOG = logging.getLogger('febrag.prepare_ltr')


def file_fingerprint(path: Path) -> dict:
    """Record basic input identity to prevent accidental checkpoint reuse."""
    stat = path.stat()
    return {'path': str(path.resolve()), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'validation', 'test'), required=True)
    parser.add_argument('--limit', type=int, default=0, help='0 means entire split')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bundle-dir', type=Path, default=None)
    parser.add_argument('--qrels', type=Path, default=Path('data/processed/evaluable/query_product_labels.parquet'))
    parser.add_argument('--validation-queries', type=Path, default=Path('data/splits/validation_queries.parquet'))
    parser.add_argument('--products', type=Path, default=Path('data/processed/evaluable/products.parquet'))
    parser.add_argument('--bm25-index', type=Path, default=Path('outputs/indexes/evaluable/products_bm25.sqlite'))
    parser.add_argument('--dense-index-dir', type=Path, default=Path('outputs/indexes/evaluable/products_dense'))
    parser.add_argument('--kb-dir', type=Path, default=Path('outputs/indexes/evaluable/reviews_sentence_aware'))
    parser.add_argument('--candidate-k', type=int, default=200)
    parser.add_argument('--rrf-k', type=int, default=60)
    parser.add_argument('--nprobe', type=int, default=128)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.limit < 0 or args.candidate_k < 1 or args.rrf_k < 0 or args.nprobe < 1 or args.threads < 1:
        parser.error('Invalid limit/candidate-k/rrf-k/nprobe/threads')
    output = args.output
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    bundle_dir = args.bundle_dir or Path(str(output) + '.bundles')
    parts_dir = Path(str(output) + '.parts')

# Validate the input splits and qrels before creating output directories
    valid_ids = set(pd.read_parquet(args.validation_queries, columns=['query_id'])['query_id'].astype(str))
    if len(valid_ids) != 1000:
        raise ValueError(f'Expected 1000 distinct validation IDs; got {len(valid_ids)}')
    #data frame containing query_id, query, product_id, esci_label, split
    df = pd.read_parquet(args.qrels, columns=['query_id', 'query', 'product_id', 'esci_label', 'split'])
    df['query_id'] = df['query_id'].astype(str)
    df['product_id'] = df['product_id'].astype(str)
    # Check that the official train/test split is respected and that validation queries 
    # are a subset of the official train queries.


# Identify the official ESCI training and test query sets, then select
# the requested partition while keeping validation queries separate
# from the training data.
    official_train = set(df.loc[df['split'].eq('train'), 'query_id'])
    official_test = set(df.loc[df['split'].eq('test'), 'query_id'])
# Perform consistency checks to ensure that:
# - Validation queries belong to the official training split.
# - Training, validation, and test query sets do not overlap.
# - The selected split is not empty and contains no duplicate query-product pairs.
# - All relevance labels belong to the expected ESCI categories (E, S, C, I).
# - Each query ID is associated with a single query text.
# - The validation split contains exactly the predefined 1,000 query IDs.
# - The official test split contains exactly 7,423 distinct queries.
    if valid_ids - official_train or valid_ids & official_test or official_train & official_test:
        raise ValueError('Invalid split: query overlap or validation not contained in official train')
    if args.split == 'test':
        df = df.loc[df['split'].eq('test')].copy()
    else:
        df = df.loc[df['split'].eq('train') & df['query_id'].isin(valid_ids).eq(args.split == 'validation')].copy()
    if df.empty or df.duplicated(['query_id', 'product_id']).any():
        raise ValueError('Empty split or duplicate query/product pairs')
    if not set(df['esci_label']).issubset(GRADES):
        raise ValueError('Unknown ESCI labels')
    if df.groupby('query_id')['query'].nunique().max() != 1:
        raise ValueError('Multiple query texts for one ID')
    if args.split == 'validation' and set(df['query_id']) != valid_ids:
        raise ValueError('Incomplete validation query set')
    if args.split == 'test' and df['query_id'].nunique() != 7423:
        raise ValueError('Expected 7423 official test queries')
    
# Finally, group the selected query-product pairs by query ID for
# query-level feature extraction, optionally limiting the number
# of queries processed.
    groups = list(df.groupby('query_id', sort=True))
    if args.limit:
        groups = groups[:args.limit]

    # Fail before creating output directories if the requested KB is incomplete
    utils.complete_kb(str(args.kb_dir))
    kb_manifest_path = args.kb_dir / 'manifest.json'
    inputs = {
        'qrels': file_fingerprint(args.qrels),
        'validation': file_fingerprint(args.validation_queries),
        'products': file_fingerprint(args.products),
        'bm25': file_fingerprint(args.bm25_index),
        'dense_manifest': file_fingerprint(args.dense_index_dir / 'manifest.json'),
        'kb_manifest': file_fingerprint(kb_manifest_path),
    }
    config = {
        'split': args.split, 'limit': args.limit,
        'query_ids_sha256': hashlib.sha256('\n'.join(qid for qid, _ in groups).encode()).hexdigest(),
        'query_count': len(groups), 'inputs': inputs, 'features': FEATURES,
        'grades': GRADES, 'candidate_k': args.candidate_k, 'rrf_k': args.rrf_k,
        'nprobe': args.nprobe, 'threads': args.threads, 'device': args.device,
        'top_k_per_product': 5, 'bundle_dir': str(bundle_dir.resolve()),
        'source_revision': 'sentence_aware_kb_v1',
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    parts_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = parts_dir / 'checkpoint.json'
    if checkpoint.exists():
        if json.loads(checkpoint.read_text(encoding='utf-8')) != {'signature': signature, 'config': config}:
            raise ValueError('Checkpoint does not match this extraction configuration')
    else:
        if any(parts_dir.iterdir()) or any(bundle_dir.iterdir()):
            raise RuntimeError('Existing shards/bundles without a matching checkpoint')
        utils.atomic_json(checkpoint, {'signature': signature, 'config': config})

    pending = []
    for qid, group in groups:
        stem = Path(utils.safe_file_id(qid)).stem
        part = parts_dir / (stem + '.parquet')
        bundle = bundle_dir / (stem + '.json.gz')
        if not (part.exists() and bundle.exists()):
            pending.append((qid, group, part, bundle))
    LOG.info('Split %s: %d total queries, %d pending', args.split, len(groups), len(pending))

    if pending:
        # Compute feedback once, then join by product ID without changing qrels rows.
        feedback = feedback_module.load_product_feedback(args.products)
        feedback['product_id'] = feedback['product_id'].astype(str)
        #dictionary mapping product_id to feedback features for quick lookup
        lookup = feedback.set_index('product_id').to_dict('index')
        ranker = retrieval.HybridRetriever(str(args.bm25_index), str(args.dense_index_dir), args.nprobe, args.threads, args.device)
        kb = None
        try:
            # Compute features and evidence bundles for each query-product group, writing
            # each query's features to a Parquet shard and each query's evidence to a gzipped JSON bundle. 
            # The evidence bundles are used for both feature extraction and later evidence-based reranking.
            kb = review_kb_module.ReviewKB(str(args.kb_dir), device=args.device)
            for n, (qid, group, part, bundle) in enumerate(pending, start=1):
                query = str(group['query'].iloc[0])
                ids = sorted(group['product_id'].tolist())
                if len(ids) > 900:
                    raise ValueError(f'Query {qid} contains {len(ids)} judged products. KB supports at most 900')
                labels = dict(zip(group['product_id'], group['esci_label']))
                #bm25 retrieval 
                lexical = retrieval.bm25_retrieve(ranker.db, query, args.candidate_k)
                #dense retrieval 
                semantic = retrieval.dense_retrieve(ranker.index, ranker.ids, ranker.model, query, args.candidate_k)
                #reciprocal rank fusion of bm25 and dense retrieval results
                fused = retrieval.reciprocal_rank_fusion(lexical, semantic, args.rrf_k, args.candidate_k)
                bm = {str(pid): (r, float(score)) for r, (pid, score) in enumerate(lexical, start=1)}
                de = {str(pid): (r, float(score)) for r, (pid, score) in enumerate(semantic, start=1)}
                rrf_ranks = {str(pid): r for r, (pid, _) in enumerate(fused, start=1)}
                rrf_scores = {str(pid): float(score) for pid, score in fused}
                metadata = baseline.metadata_for_products(str(args.products), ids)
                evidence = kb.search(query, ids, top_k_per_product=5)
                rows, bundles = [], []
                #for each product in the query group, compute features and create evidence bundles
                for pid in ids:
                    if pid not in lookup:
                        raise ValueError(f'Missing feedback for {pid}')
                    b_rank, b_score = bm.get(pid, (0, 0.0))
                    d_rank, d_score = de.get(pid, (0, 0.0))
                    base = {'bm25_rank': b_rank, 'bm25_score': b_score,
                            'dense_rank': d_rank, 'dense_score': d_score,
                            'rrf_score': rrf_scores.get(pid, 0.0)}
                    row = {'query_id': qid, 'product_id': pid,
                           'rrf_rank': rrf_ranks.get(pid, args.candidate_k + 1),
                           'label': labels[pid], 'gain': GRADES[labels[pid]]}
                    # Compute features from product metadata, review evidence, and user feedback
                    row.update(baseline.product_features(query, base, metadata[pid]))
                    row.update(reviews.review_features(evidence.get(pid, []), 5))
                    row.update(lookup[pid])
                    if not np.isfinite(np.array([row[f] for f in FEATURES], dtype='float64')).all():
                        raise ValueError(f'Non-finite feature for {qid}/{pid}')
                    rows.append(row)
                    # Create a safe metadata dictionary for the evidence bundle, 
                    # ensuring that missing fields are handled gracefully
                    safe_meta = {k: baseline.str_value(metadata[pid].get(k)) for k in (
                        'product_title', 'product_brand', 'product_color',
                        'product_bullet_point', 'product_description')}
                    # Create a bundle for each product, including query ID, query text, 
                    # product ID, metadata, retrieval scores, evidence used for features, and computed features
                    bundles.append({
                        'query_id': qid, 'query': query, 'product_id': pid,
                        'metadata': safe_meta,
                        'retrieval': {'bm25_rank': b_rank, 'bm25_score': b_score,
                                      'dense_rank': d_rank, 'dense_score': d_score,
                                      'rrf_rank': rrf_ranks.get(pid, args.candidate_k + 1),
                                      'rrf_score': rrf_scores.get(pid, 0.0)},
                        'reviews_used_for_features': evidence.get(pid, [])[:5],
                        'features': {feature: float(row[feature]) for feature in FEATURES},
                        'provenance': 'feature_extraction_same_query_same_candidate',
                    })
                    # Write the feature rows to a Parquet shard and the evidence bundles to a 
                    # gzipped JSON file, using temporary files to ensure atomic writes. 
                    # Log progress every 100 queries or at the end of processing.
                tmp_bundle = bundle.with_suffix(bundle.suffix + '.tmp')
                with gzip.open(tmp_bundle, 'wt', encoding='utf-8') as stream:
                    json.dump({'query_id': qid, 'query': query, 'items': bundles}, stream, ensure_ascii=False)
                tmp_bundle.replace(bundle)
                tmp_part = part.with_suffix(part.suffix + '.tmp')
                pq.write_table(pa.Table.from_pylist(rows), tmp_part, compression='zstd')
                tmp_part.replace(part)
                # Log progress every 100 queries or at the end of processing
                if n % 100 == 0 or n == len(pending):
                    LOG.info('Completed %d/%d pending queries; last=%s, judged_products=%d', n, len(pending), qid, len(ids))
        finally:
            if kb is not None:
                kb.close()
            ranker.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output.with_suffix(output.suffix + '.building')
    writer = None
    try:
        for qid, _ in groups:
            stem = Path(utils.safe_file_id(qid)).stem
            table = pq.read_table(parts_dir / (stem + '.parquet'))
            if writer is None:
                writer = pq.ParquetWriter(temp_output, table.schema, compression='zstd')
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise RuntimeError('No feature data generated')
    temp_output.replace(output)
    # Write a manifest file describing the dataset, including the number of queries, 
    # rows, features, gain mapping, configuration signature, bundle directory, protocol, 
    # validation method, and evidence source. The manifest is written atomically to prevent partial writes.
    result = {'split': args.split, 'queries': len(groups),
              'rows': pq.read_metadata(output).num_rows, 'features': FEATURES,
              'feature_count': len(FEATURES), 'gain_mapping': GRADES,
              'config_signature': signature, 'bundle_dir': str(bundle_dir.resolve()),
              'protocol': 'ESCI judged-candidate reranking; global retrieval; missing scores set to zero',
              'validation': '1000 unique official-train query IDs. seed 42 (external split manifest)',
              'evidence': 'Same top five review chunks used for features and evidence bundles'}
    utils.atomic_json(output.with_suffix('.manifest.json'), result)
    print(json.dumps({'file': str(output), **result}, indent=2), flush=True)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    main()
