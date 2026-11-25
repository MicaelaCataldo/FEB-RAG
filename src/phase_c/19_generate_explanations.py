"""Generate review-grounded explanations using frozen Phase B test rankings.

"""
from __future__ import annotations

import argparse
import gzip
import importlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

utils = importlib.import_module('src.phase_b.features.13_feature_utils')
reviews = importlib.import_module('src.phase_b.features.11_review_features')
ExplanationGenerator = importlib.import_module('src.phase_c.18_explanation_model').ExplanationGenerator

MODELS = ('Baseline', 'BaselineReviews', 'BaselineReviewsUserFeedback')
REVIEW_FEATURES = tuple(reviews.REVIEW_FEATURES)
LOG = logging.getLogger('febrag.phase_c')

#function to find the evidence bundle for a query
def bundle_path_for(query_id: str, bundle_dir: Path) -> Path:
    """Use the hashed filenames written by Phase B's safe_file_id helper."""
    return bundle_dir / (Path(utils.safe_file_id(query_id)).stem + '.json.gz')

#function to load the evidence bundle 
def load_bundle(query_id: str, bundle_dir: Path) -> dict:
    path = bundle_path_for(query_id, bundle_dir)
    if not path.is_file():
        raise FileNotFoundError(f'Missing evidence bundle for query {query_id}: {path}')
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        data = json.load(handle)
    if str(data.get('query_id')) != query_id or not isinstance(data.get('items'), list):
        raise ValueError(f'Invalid evidence bundle structure for query {query_id}')
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=MODELS, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--limit', type=int, default=0, help='0 = complete official test; otherwise first N sorted query IDs')
    parser.add_argument('--features', type=Path, default=Path('outputs/ltr/esci_judged_test.parquet'))
    parser.add_argument('--evaluation-dir', type=Path, default=Path('outputs/evaluation/lambdamart'))
    parser.add_argument('--sample-manifest', type=Path, default=None)
    parser.add_argument('--qrels', type=Path, default=Path('data/processed/evaluable/query_product_labels.parquet'))
    parser.add_argument('--bundle-dir', type=Path, default=Path('outputs/ltr/esci_judged_test.parquet.bundles'))
    parser.add_argument('--output-root', type=Path, default=Path('outputs/evaluation/phase_c_comparison'))
    parser.add_argument('--top-k', type=int, default=1)
    parser.add_argument('--evidence-per-item', type=int, default=3)
    parser.add_argument('--model-name', default='Qwen/Qwen2.5-3B-Instruct')
    parser.add_argument('--max-new-tokens', type=int, default=200)
    parser.add_argument('--max-claims', type=int, default=3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threads', type=int, default=4, help='Retained CLI compatibility; no inference in Phase C runner')
    parser.add_argument('--no-llm', action='store_true')
    args = parser.parse_args()

    if not (1 <= args.top_k <= 5 and 1 <= args.evidence_per_item <= 5 and 1 <= args.max_claims <= 4):
        parser.error('top-k/evidence-per-item/max-claims out of bounds')
    if args.limit < 0 or args.threads < 1:
        parser.error('limit must be nonnegative and threads must be positive')
    if args.limit and args.sample_manifest:
        parser.error('Choose either --limit or --sample-manifest, not both')

    predictions_path = args.evaluation_dir / f'{args.variant}.test_predictions.parquet'
    if not predictions_path.is_file() or not args.features.is_file() or not args.qrels.is_file():
        parser.error('Missing Phase B predictions, LTR test features, or ESCI query labels')

    # The prediction Parquet stores the frozen Phase B scores for every judged pair.
    #load predictions
    predictions = pd.read_parquet(predictions_path, columns=['query_id', 'product_id', 'prediction'])
    predictions[['query_id', 'product_id']] = predictions[['query_id', 'product_id']].astype(str)
    #check predictions 
    if predictions.empty or predictions.duplicated(['query_id', 'product_id']).any():
        raise ValueError('Empty or duplicate Phase B predictions')
    if predictions[['query_id', 'product_id', 'prediction']].isna().any().any():
        raise ValueError('Missing prediction identifiers or scores')
    if not np.isfinite(predictions['prediction'].to_numpy(dtype='float64')).all():
        raise ValueError('Invalid prediction scores')
    available_ids = set(predictions['query_id'])
    if len(available_ids) != 7423:
        raise ValueError(f'Expected 7423 official TEST query IDs, got {len(available_ids)}')

    if args.sample_manifest is not None:
        source_manifest = json.loads(args.sample_manifest.read_text(encoding='utf-8'))
        ids = list(map(str, source_manifest['query_ids']))
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= available_ids:
            raise ValueError('Sample manifest has empty, duplicate, or unknown test query IDs')
    else:
        ids = sorted(available_ids)
        if args.limit:
            ids = ids[:args.limit]
    id_set = set(ids)

    

    # Define the columns to load: identifiers, RRF rank, and review-based features.
    feature_cols = ['query_id', 'product_id', 'rrf_rank', *REVIEW_FEATURES]

    # Load the selected columns from the original Phase B feature dataset.
    feature_df = pd.read_parquet(args.features, columns=feature_cols)

    # Convert query and product identifiers to strings for consistent matching.
    feature_df[['query_id', 'product_id']] = feature_df[['query_id', 'product_id']].astype(str)

    # Keep only the feature rows belonging to the selected test queries.
    feature_df = feature_df[feature_df['query_id'].isin(id_set)].copy()

    # Keep only the LambdaMART predictions belonging to the same selected queries.
    predictions = predictions[predictions['query_id'].isin(id_set)].copy()

    # Check that each query-product pair appears only once in the feature dataset.
    if feature_df.duplicated(['query_id', 'product_id']).any():
        # Stop execution if duplicate query-product pairs are found.
        raise ValueError('Duplicate query-product keys in Phase B features')

    # Join LambdaMART predictions with Phase B features using query and product IDs.
    # Require a one-to-one match and add a temporary column indicating match status.
    df = predictions.merge(feature_df, on=['query_id', 'product_id'], how='left', validate='one_to_one', indicator=True)

    # Verify that every prediction matches a feature row and that both datasets contain the same number of pairs.
    if not df['_merge'].eq('both').all() or len(df) != len(feature_df):
        # Stop if predictions and feature data do not contain exactly the same candidate pairs.
        raise ValueError('Frozen predictions and Phase B test features differ in candidate pairs')

    # Check for missing values in the RRF rank and review-based features.
    if df[feature_cols[2:]].isna().any().any():
        # Stop if any required feature value is missing.
        raise ValueError('Missing RRF rank or review features')

    # Check that all RRF ranks and review-based feature values are finite numbers.
    if not np.isfinite(df[feature_cols[2:]].to_numpy(dtype='float64')).all():
        # Stop if any feature contains an infinite or otherwise non-finite value.
        raise ValueError('Non-finite RRF ranks or review features')

    # Remove the temporary merge-status column after completing the consistency checks.
    df = df.drop(columns=['_merge'])

    # Verify that all selected query IDs are still present after merging the datasets.
    if set(df['query_id']) != id_set:
        # Stop if one or more selected queries are missing.
        raise ValueError('Sample queries missing from Phase B test data')

    # Load query identifiers, original query texts, and dataset split labels from ESCI.
    qdf = pd.read_parquet(args.qrels, columns=['query_id', 'query', 'split'])

    # Convert query identifiers to strings to match the other datasets.
    qdf['query_id'] = qdf['query_id'].astype(str)

    # Keep only records from the official test split belonging to the selected queries.
    qdf = qdf.loc[qdf['split'].eq('test') & qdf['query_id'].isin(id_set)].copy()

    # Verify that each query ID is associated with exactly one distinct non-null query text.
    if qdf.groupby('query_id')['query'].nunique().max() != 1:
        # Stop if conflicting query texts are found or no valid query texts are available.
        raise ValueError('Conflicting query texts for a test query')

    # Remove repeated query IDs and build a dictionary mapping each query ID to its text.
    query_map = dict(qdf.drop_duplicates('query_id')[['query_id', 'query']].itertuples(index=False, name=None))

    # Check that all selected queries are present and have a non-empty text string.
    if set(query_map) != id_set or any(not isinstance(query_map[q], str) or not query_map[q].strip() for q in ids):
        # Stop if any selected query is missing or contains an invalid or empty text.
        raise ValueError('Some official TEST query texts are missing')

    # The evaluator sorts judged pairs by product_id and uses a STABLE argsort
    # by prediction score. Sorting by score then product_id reproduces that tie rule.
    ranked = {
        qid: group.sort_values(['prediction', 'product_id'], ascending=[False, True], kind='stable')
        for qid, group in df.groupby('query_id', sort=False)
    }

    # Keep review feature-parity checks
    # missing review evidence is allowed
    # and produces an explicit abstention in the explanation generator.
    for i, qid in enumerate(ids, start=1):
        bundle = load_bundle(qid, args.bundle_dir)
        #dictionary associating each query id to its bundle
        lookup = {str(item['product_id']): item for item in bundle['items']}
        #check for duplicates 
        if len(lookup) != len(bundle['items']):
            raise ValueError(f'Duplicate bundle product IDs for query {qid}')
        #product selection
        for _, row in ranked[qid].head(args.top_k).iterrows():
            product_id = str(row['product_id'])
            if product_id not in lookup: #check for missing evidence bundles 
                raise ValueError(f'Missing evidence bundle item for {qid}/{product_id}')
            source = lookup[product_id]
            # Empty review evidence is allowed: the generator will abstain
            for feature in REVIEW_FEATURES:
                delta = abs(float(row[feature]) - float(source['features'][feature]))
                if delta > 1e-4:
                    raise ValueError(f'Review evidence feature drift: {qid}/{product_id}/{feature}: {delta}')
        if i % 500 == 0:
            LOG.info(' %d/%d queries verified', i, len(ids))

    selected_products = sum(min(args.top_k, len(ranked[qid])) for qid in ids)
    print(f' OK: {args.variant}, queries={len(ids)}, selected_products={selected_products}', flush=True)
    if args.dry_run:
        for qid in ids[:10]:
            print(qid, ranked[qid].head(args.top_k)['product_id'].tolist())
        if len(ids) > 10:
            print(f'... and {len(ids) - 10} further query IDs (validated).')
        return

    dest = args.output_root / args.variant
    dest.mkdir(parents=True, exist_ok=True)
    destination_manifest = dest / 'sample_manifest.json'
    run_manifest = {
        'protocol': 'ESCI judged-candidate test; Phase C matched-query comparison',
        'variant': args.variant, 'query_ids': ids, 'sample_size': len(ids),
        'ranking_source': str(predictions_path.resolve()),
        'feature_source': str(args.features.resolve()),
        'historical_bundle_dir': str(args.bundle_dir.resolve()),
        'generation_model': args.model_name, 'planning_mode': 'evidence',
        'max_new_tokens': args.max_new_tokens, 'max_claims': args.max_claims,
        'top_k': args.top_k, 'evidence_per_item': args.evidence_per_item,
        'use_llm': not args.no_llm,
        'evidence_note': 'Review feature parity verified (1e-4). Retrieval scores are not textual evidence.',
    }


    if destination_manifest.exists():
        if json.loads(destination_manifest.read_text(encoding='utf-8')) != run_manifest:
            raise ValueError('Existing manifest differs; select another output root')
    else:
        if any(dest.glob('query_*.json')):
            raise ValueError('Existing query results without run manifest')
        utils.atomic_json(destination_manifest, run_manifest)

#find interrupted experiment and restart from checkpoint
    pending = [(qid, dest / utils.safe_file_id(qid)) for qid in ids]
    pending = [(qid, path) for qid, path in pending if not path.exists()]
    print(f'PENDING {len(pending)} / {len(ids)}', flush=True)
    if not pending:
        return
#qwen initialization
    explainer = ExplanationGenerator(
        model_name=args.model_name, device=args.device, use_llm=not args.no_llm,
    )
    #iterate over queries to elaborate
    for index, (qid, path) in enumerate(pending, start=1):
        #load evidence bundle
        bundle = load_bundle(qid, args.bundle_dir)
        lookup = {str(item['product_id']): item for item in bundle['items']}
        query = query_map[qid]
        candidates = ranked[qid]
        recommendations = []
        for rank, (_, row) in enumerate(candidates.head(args.top_k).iterrows(), start=1):
            product_id = str(row['product_id'])
            source = lookup[product_id]
            title = source['metadata']['product_title']
            evidence = source['reviews_used_for_features'][:args.evidence_per_item]
            #explanation generation
            explanation = explainer.explain(
                query=query, product_id=product_id, title=title, evidence=evidence,
                variant=args.variant, max_new_tokens=args.max_new_tokens,
                max_claims=args.max_claims,
            )
            recommendations.append({
                'rank': rank, 'product_id': product_id, 'title': title,
                'ltr_score': float(row['prediction']), 'rrf_rank': int(row['rrf_rank']),
                'evidence': evidence, 'evidence_bundle': source,
                'explanation_type': ('abstained' if explanation['abstained'] else
                                     'review_fallback' if explanation.get('used_template_fallback') else
                                     'fluent_review_grounded_candidate'),
                'explanation': explanation['explanation'], 'explanation_details': explanation,
            })
            #save results
        utils.atomic_json(path, {
            'query_id': qid, 'query': query, 'variant': args.variant,
            'planning_mode': 'evidence', 'protocol': 'ESCI judged-candidate ranking',
            'candidate_count': len(candidates), 'top_k': len(recommendations),
            'explanation_notice': 'Fluent explanations cite retrieved reviews; citation checks do not guarantee entailment.',
            'recommendations': recommendations,
        })
        LOG.info('COMPLETED %d/%d variant=%s query=%s', index, len(pending), args.variant, qid)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    main()
