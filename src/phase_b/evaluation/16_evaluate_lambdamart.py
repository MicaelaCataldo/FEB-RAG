"""Evaluate the three frozen LambdaMART models on the official ESCI test split.

This script performs inference only: it never fits or updates any model.
It uses exactly the metric definitions from 15_train_lambdamart.py, including
ESCI gains [0, 1, 3, 7], binary relevance E/S, macro-averaging by query,
and zero-valued metrics for queries without E/S positives.

Outputs are saved per model to preserve rankings, per-query measurements,
and a reproducible test evaluation manifest. No existing file is overwritten.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

training = importlib.import_module('src.phase_b.training.15_train_lambdamart')
MODEL_NAMES = tuple(training.FEATURE_SETS)
METRIC_NAMES = ('ndcg@5', 'ndcg@10', 'map@10', 'mrr@10', 'precision@10', 'recall@10')

#function to write JSON atomically, so that if the process 
# is interrupted, we don't leave a half-written file.
def write_json_atomic(path: Path, data: dict) -> None:
    """Write a JSON document using a temporary file in the same directory."""
    temporary = path.with_name(path.name + '.tmp')
    if temporary.exists():
        raise FileExistsError(f'Temporary output already exists: {temporary}')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', type=Path, default=Path('outputs/ltr/esci_judged_test.parquet'))
    parser.add_argument('--model-dir', type=Path, default=Path('outputs/models/ltr/esci_judged'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/evaluation/lambdamart'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--expected-test-queries', type=int, default=7423)
    args = parser.parse_args()
    if args.threads < 1 or args.expected_test_queries < 1:
        parser.error('threads and expected-test-queries must be positive')

    # Confirm inputs exist before making output files.
    if not args.test.is_file():
        parser.error(f'Test Parquet not found: {args.test}')
    model_manifests: dict[str, dict] = {}
    #for each model variant, check that the frozen model and its manifest exist and are consistent
    for name in MODEL_NAMES:
        path = args.model_dir / f'{name}.manifest.json'
        model = args.model_dir / f'{name}.txt'
        if not path.is_file() or not model.is_file():
            parser.error(f'Missing frozen model or manifest: {name}')
        information = json.loads(path.read_text(encoding='utf-8'))
        if information.get('variant') != name or information.get('features') != training.FEATURE_SETS[name]:
            raise ValueError(f'{name}: model manifest feature mismatch')
        if information.get('label_mapping') != {'E': 3, 'S': 2, 'C': 1, 'I': 0}:
            raise ValueError(f'{name}: unexpected ESCI label mapping')
        model_manifests[name] = information

    #target output files: CSV, JSON, and manifest. Refuse to overwrite any existing file.
    targets = [args.output_dir / 'test_metrics.csv', args.output_dir / 'test_metrics.json',
               args.output_dir / 'test_evaluation.manifest.json']
    for name in MODEL_NAMES:
        targets += [args.output_dir / f'{name}.test_predictions.parquet',
                    args.output_dir / f'{name}.test_per_query.parquet']
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError('Refusing to overwrite existing results: ' + ', '.join(existing))

    # Read the test data and validate its structure and content.
    needed = ['query_id', 'product_id', 'gain'] + training.ALL_FEATURES
    test = training.validate_input(pd.read_parquet(args.test, columns=needed), 'test')
    query_count = int(test.query_id.nunique())
    if query_count != args.expected_test_queries:
        raise ValueError(f'Expected {args.expected_test_queries} test queries, found {query_count}')
    if not test['query_id'].isin(set(test['query_id'])).all():
        raise RuntimeError('Unexpected query identifiers')
    print(f'TEST: {query_count} queries, {len(test)} judged pairs', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[str, dict] = {}
    #for each model variant, load the frozen model, predict on the test set, and evaluate metrics
    for name in MODEL_NAMES:
        features = training.FEATURE_SETS[name]
        # Load the frozen LightGBM model and check that its feature names match the manifest
        booster = lgb.Booster(model_file=str(args.model_dir / f'{name}.txt'))
        model_feature_names = booster.feature_name()
        # Check that the model's feature names and order match the manifest's feature names
        if len(model_feature_names) != len(features) or model_feature_names != features:
            raise ValueError(f'{name}: stored model feature names/order differ from manifest')
        # Predict on the test set using the frozen model and validate the predictions
        predictions = np.asarray(
            booster.predict(test[features].astype('float32'), num_threads=args.threads),
            dtype=np.float64,
        )
        # Validate that the predictions are finite and match the test set length
        if len(predictions) != len(test) or not np.isfinite(predictions).all():
            raise ValueError(f'{name}: invalid test predictions')

        # Reuse precisely the validation's per-query metric implementation
        metrics, prediction_df, per_query = training.evaluate_validation(test, predictions)
        metrics['test_queries'] = metrics.pop('validation_queries')
        metrics['test_rows'] = metrics.pop('validation_rows')
        if len(per_query) != query_count or len(prediction_df) != len(test):
            raise RuntimeError(f'{name}: incomplete evaluation outputs')
        if not set(METRIC_NAMES).issubset(per_query.columns):
            raise ValueError(f'{name}: missing test metrics')
        prediction_path = args.output_dir / f'{name}.test_predictions.parquet'
        per_query_path = args.output_dir / f'{name}.test_per_query.parquet'
        prediction_df.to_parquet(prediction_path, index=False)
        per_query.to_parquet(per_query_path, index=False)
        reports[name] = metrics
        print(f'{name}: {json.dumps(metrics, sort_keys=True)}', flush=True)

    first = pd.read_parquet(args.output_dir / f'{MODEL_NAMES[0]}.test_per_query.parquet', columns=['query_id'])
    canonical = set(first.query_id.astype(str))
    #for each subsequent model, check that the query IDs match the first model's query IDs
    for name in MODEL_NAMES[1:]:
        ids = pd.read_parquet(args.output_dir / f'{name}.test_per_query.parquet', columns=['query_id'])
        if set(ids.query_id.astype(str)) != canonical:
            raise RuntimeError(f'{name}: test query IDs do not match other models')

    pd.DataFrame([{'model': name, **reports[name]} for name in MODEL_NAMES]).to_csv(
        args.output_dir / 'test_metrics.csv', index=False
    )
    write_json_atomic(args.output_dir / 'test_metrics.json', reports)
    write_json_atomic(args.output_dir / 'test_evaluation.manifest.json', {
        'protocol': 'ESCI judged-candidate reranking',
        'test_source': str(args.test.resolve()),
        'test_rows': len(test), 'test_queries': query_count,
        'models': {name: {
            'model_path': str((args.model_dir / f'{name}.txt').resolve()),
            'feature_names': training.FEATURE_SETS[name],
            'training_manifest': str((args.model_dir / f'{name}.manifest.json').resolve()),
        } for name in MODEL_NAMES},
        'metrics': list(METRIC_NAMES),
        'gain_mapping': {'E': 3, 'S': 2, 'C': 1, 'I': 0},
        'label_gain': training.LABEL_GAIN,
        'binary_relevance': ['E', 'S'],
        'metric_definition': ('Exact same implementation as training validation: macro average over '
                              'all queries; no-positive binary metrics set to zero; P@k divides by k; '
                              'NDCG=0 when IDCG=0.'),
        'threads': args.threads,
        'no_retraining': True,
    })
    print('TEST EVALUATION COMPLETE', flush=True)


if __name__ == '__main__':
    main()
