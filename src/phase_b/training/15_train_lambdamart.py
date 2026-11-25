"""Train three progressively richer LambdaMART models on ESCI judged candidates.

Models share the same judged query-product pairs, group filtering, training
hyperparameters and validation split. Only their input feature sets differ.
The validation set is used for reporting, not model fitting or early stopping.
The untouched official ESCI test is evaluated separately after model selection.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


baseline = importlib.import_module('src.phase_b.features.10_baseline_features')
reviews = importlib.import_module('src.phase_b.features.11_review_features')
feedback = importlib.import_module('src.phase_b.features.12_user_feedback_features')

FEATURE_SETS = {
    'Baseline': list(baseline.FEATURES),
    'BaselineReviews': list(baseline.FEATURES) + list(reviews.REVIEW_FEATURES),
    'BaselineReviewsUserFeedback': (
        list(baseline.FEATURES) + list(reviews.REVIEW_FEATURES)
        + list(feedback.USER_FEATURES)
    ),
}
ALL_FEATURES = FEATURE_SETS['BaselineReviewsUserFeedback']
LABEL_GAIN = [0, 1, 3, 7]

#function to validate input data, compute ranking metrics, and evaluate validation set
def validate_input(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Check schema, duplicates, finite predictors, and ESCI relevance labels."""
    if frame.empty:
        raise ValueError(f'{name}: empty input')
    if frame[['query_id', 'product_id', 'gain']].isna().any().any():
        raise ValueError(f'{name}: missing query/product/label values')
    if frame.duplicated(['query_id', 'product_id']).any():
        raise ValueError(f'{name}: duplicated query-product pairs')
    labels = pd.to_numeric(frame['gain'], errors='raise')
    if not labels.isin([0, 1, 2, 3]).all():
        raise ValueError(f'{name}: unexpected ESCI relevance grades')
    values = frame[ALL_FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f'{name}: NaN or infinite feature value')
    frame = frame.copy()
    frame['query_id'] = frame['query_id'].astype(str)
    frame['product_id'] = frame['product_id'].astype(str)
    frame['gain'] = labels.astype(np.int32)
    return frame.sort_values(['query_id', 'product_id'], kind='stable').reset_index(drop=True)

#function to compute ranking metrics at k for a given set of labels and scores
def ranking_metrics_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> dict[str, float]:
    """Per-query metrics on ESCI judged candidates.

    NDCG uses LightGBM's label_gain [0,1,3,7].
    The binary metrics consider Exact and Substitute relevant. 
    Queries with no E/S positives contribute 0 to MAP, MRR, precision and recall. 
    For NDCG, zero ideal DCG gives 0.
    Precision@k uses denominator k even if fewer than k judged items exist.
    """
    order = np.argsort(-scores, kind='stable')
    ranked = labels[order]
    top = ranked[:k]
    gains = np.asarray(LABEL_GAIN, dtype=np.float64)
    discounts = np.log2(np.arange(2, len(top) + 2, dtype=np.float64))
    dcg = float((gains[top] / discounts).sum())
    ideal = np.sort(labels)[::-1][:k]
    idcg = float((gains[ideal] / discounts).sum())
    ndcg = dcg / idcg if idcg > 0 else 0.0

    total_relevant = int((labels >= 2).sum())
    hits = top >= 2
    n_hits = int(hits.sum())
    p_at_k = n_hits / k
    r_at_k = n_hits / total_relevant if total_relevant else 0.0
    hit_positions = np.flatnonzero(hits)
    mrr = 1.0 / (int(hit_positions[0]) + 1) if len(hit_positions) else 0.0
    if total_relevant:
        precisions = np.cumsum(hits) / np.arange(1, len(top) + 1)
        ap = float((precisions * hits).sum() / min(total_relevant, k))
    else:
        ap = 0.0
    return {
        f'ndcg@{k}': ndcg,
        f'map@{k}': ap,
        f'mrr@{k}': mrr,
        f'precision@{k}': p_at_k,
        f'recall@{k}': r_at_k,
    }

#function to evaluate validation set and compute metrics
def evaluate_validation(valid: pd.DataFrame, scores: np.ndarray) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute macro-averaged metrics and retain scores for later comparisons."""
    if len(scores) != len(valid) or not np.isfinite(scores).all():
        raise ValueError('Invalid validation predictions')
    #predictions DataFrame contains query_id, product_id, gain, and prediction score
    predictions = valid[['query_id', 'product_id', 'gain']].copy()
    predictions['prediction'] = scores
    per_query = []
    #for each query_id, compute ranking metrics at k and store in per_query list
    for query_id, group in predictions.groupby('query_id', sort=False):
        labels = group['gain'].to_numpy(dtype=np.int32)
        query_scores = group['prediction'].to_numpy(dtype=np.float64)
        # Keep NDCG@5 and all @10 ranking metrics defined in the protocol
        m = {'query_id': query_id, 'judged_products': len(group),
             'positive_products': int((labels >= 2).sum())}
        m.update({key: value for key, value in ranking_metrics_at_k(labels, query_scores, 5).items()
                  if key.startswith('ndcg@')})
        m.update(ranking_metrics_at_k(labels, query_scores, 10))
        per_query.append(m)
    query_df = pd.DataFrame(per_query)
    metrics = {c: float(query_df[c].mean()) for c in query_df.columns
               if c.startswith(('ndcg@', 'map@', 'mrr@', 'precision@', 'recall@'))}
    metrics['validation_queries'] = int(len(query_df))
    metrics['validation_rows'] = int(len(predictions))
    metrics['queries_with_es_positives'] = int((query_df['positive_products'] > 0).sum())
    # Return overall metrics, predictions DataFrame, and per-query metrics DataFrame
    return metrics, predictions, query_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=Path('outputs/ltr/esci_judged_train.parquet'))
    parser.add_argument('--validation', type=Path, default=Path('outputs/ltr/esci_judged_validation.parquet'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/models/ltr/esci_judged'))
    parser.add_argument('--variants', nargs='+', choices=list(FEATURE_SETS), default=list(FEATURE_SETS))
    parser.add_argument('--trees', type=int, default=300)
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--num-leaves', type=int, default=31)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.trees < 1 or args.learning_rate <= 0 or args.num_leaves < 2 or args.threads < 1:
        parser.error('Invalid LightGBM hyperparameters')
    if len(args.variants) != len(set(args.variants)):
        parser.error('Duplicate variants')
    if args.train.resolve() == args.validation.resolve():
        parser.error('Training and validation files must differ')

    required = ['query_id', 'product_id', 'gain'] + ALL_FEATURES
    print('Loading train and validation Parquet files...', flush=True)
    train = validate_input(pd.read_parquet(args.train, columns=required), 'train')
    valid = validate_input(pd.read_parquet(args.validation, columns=required), 'validation')
    if set(train['query_id']) & set(valid['query_id']):
        raise ValueError('Train/validation query overlap')

    original_train_queries = int(train['query_id'].nunique())
    # A query with only one relevance grade supplies no pairwise ranking signal
    variations = train.groupby('query_id', sort=False)['gain'].nunique()
    keep = variations.index[variations > 1]
    train = train.loc[train['query_id'].isin(keep)].reset_index(drop=True)
    if train.empty:
        raise ValueError('No training groups with differing relevance grades')
    groups = train.groupby('query_id', sort=False).size().tolist()
    if sum(groups) != len(train):
        raise RuntimeError('Invalid LightGBM ranking groups')
    print(f'Train: {len(groups)} useful query groups / {original_train_queries} original, '
          f'{len(train)} labelled pairs. Validation: {valid.query_id.nunique()} queries, '
          f'{len(valid)} labelled pairs.', flush=True)

    # Fail before training rather than overwriting previous experiments
    targets = []
    for name in args.variants:
        stem = args.output_dir / name
        targets.extend([stem.with_suffix('.txt'), stem.with_suffix('.manifest.json'),
                        stem.with_suffix('.validation_predictions.parquet'),
                        stem.with_suffix('.validation_per_query.parquet')])
    if any(path.exists() for path in targets):
        existing = [str(path) for path in targets if path.exists()]
        raise FileExistsError('Output already exists; no overwriting: ' + ', '.join(existing))
    args.output_dir.mkdir(parents=True, exist_ok=True)

#for each requested model variant, train a LambdaMART model and evaluate on validation set
    for name in args.variants:
        columns = FEATURE_SETS[name]
        print(f'\nTRAIN {name}: {len(columns)} features, {args.trees} trees', flush=True)
        model = lgb.LGBMRanker(
            objective='lambdarank', n_estimators=args.trees,
            learning_rate=args.learning_rate, num_leaves=args.num_leaves,
            label_gain=LABEL_GAIN, random_state=args.seed,
            verbosity=-1, n_jobs=args.threads,
        )
        #model.fit() expects a 1D array of group sizes for ranking
        # train[columns] is the feature matrix, train['gain'] is the target labels
        model.fit(train[columns].astype(np.float32), train['gain'], group=groups)
        scores = model.predict(valid[columns].astype(np.float32), num_threads=args.threads)
        metrics, preds, per_query = evaluate_validation(valid, np.asarray(scores))
        stem = args.output_dir / name
        model_path = stem.with_suffix('.txt')
        manifest_path = stem.with_suffix('.manifest.json')
        model.booster_.save_model(str(model_path))
        preds.to_parquet(stem.with_suffix('.validation_predictions.parquet'), index=False)
        per_query.to_parquet(stem.with_suffix('.validation_per_query.parquet'), index=False)
        manifest = {
            'variant': name, 'features': columns, 'feature_count': len(columns),
            'model_path': str(model_path), 'train_source': str(args.train.resolve()),
            'validation_source': str(args.validation.resolve()),
            'training_query_groups': len(groups), 'training_rows': len(train),
            'original_train_queries': original_train_queries,
            'discarded_uniform_grade_query_groups': original_train_queries - len(groups),
            'validation_metrics': metrics,
            'hyperparameters': {'objective': 'lambdarank', 'trees': args.trees,
                                'learning_rate': args.learning_rate,
                                'num_leaves': args.num_leaves, 'seed': args.seed,
                                'threads': args.threads, 'label_gain': LABEL_GAIN},
            'label_mapping': {'E': 3, 'S': 2, 'C': 1, 'I': 0},
            'binary_relevance': ['E', 'S'],
            'evaluation_notes': ('Macro-average over all validation query groups; no-positive groups '
                                 'score zero on binary metrics; P@k denominator k; '
                                 'NDCG uses gains [0,1,3,7] and zero when IDCG=0.'),
            'protocol': 'ESCI judged-candidate reranking; no test set used in training',
            'note': ('User feedback consists of product-level aggregates, '
                     'not query-user-specific personalisation.'),
        }
        temp = manifest_path.with_suffix(manifest_path.suffix + '.tmp')
        temp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
        temp.replace(manifest_path)
        print(f'SAVED {name}: {model_path}', flush=True)
        print('Validation:', json.dumps(metrics, sort_keys=True), flush=True)
    print('\nALL REQUESTED TRAINING RUNS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
