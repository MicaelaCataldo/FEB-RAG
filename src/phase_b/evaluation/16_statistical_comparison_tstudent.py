"""Two-sided paired Student t-tests for Phase B LambdaMART ranking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MODELS = ('Baseline', 'BaselineReviews', 'BaselineReviewsUserFeedback')
#pairs of models to compare for statistical significance
PAIRS = (
    ('Baseline', 'BaselineReviews'),
    ('BaselineReviews', 'BaselineReviewsUserFeedback'),
    ('Baseline', 'BaselineReviewsUserFeedback'),
)
# Metric used for statistical comparisons
PRIMARY_METRIC = 'ndcg@10'

#holm correction is a method for controlling the family-wise error rate when performing multiple hypothesis tests
#we basically want to reduce the chance of false positives when we are testing multiple hypotheses at once
def holm_correction(pvalues: list[float]) -> list[float]:
    """Family-wise error rate control using Holm's step-down adjustment."""
    #sort the p-values in ascending order and keep track of their original indices
    values = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(values, kind='stable')
    #variable initialization: 
    # adjusted is an array to hold the adjusted p-values, 
    # running is a variable to keep track of the maximum adjusted p-value seen so far, 
    # and total is the total number of p-values
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    #for each p-value in the sorted order, compute the adjusted p-value using Holm's method
    for rank, original_index in enumerate(order):
        #compute the adjusted p-value as (total - rank) * original p-value,
        # and update the running maximum to ensure monotonicity
        running = max(running, (total - rank) * float(values[original_index]))
        adjusted[original_index] = min(1.0, running)
    return adjusted.tolist()

#write_json_atomic is a utility function that writes a JSON object to a file atomically,
#meaning that it first writes to a temporary file and then renames it to the target file
def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + '.tmp')
    if tmp.exists():
        raise FileExistsError(f'Existing temporary file: {tmp}')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir', type=Path, default=Path('outputs/evaluation/lambdamart'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/evaluation/lambdamart/statistics_tstudent_final'))
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--expected-test-queries', type=int, default=7423)
    args = parser.parse_args()
    if not (0 < args.alpha < 1) or args.expected_test_queries < 2:
        parser.error('Alpha must be between 0 and 1; at least two queries are required')

    files = {name: args.evaluation_dir / f'{name}.test_per_query.parquet' for name in MODELS}
    for name, path in files.items():
        if not path.is_file():
            parser.error(f'Missing per-query TEST metrics for {name}: {path}')
    targets = [args.output_dir / name for name in (
        'statistical_comparison_tstudent.csv', 'statistical_comparison_tstudent.json',
        'statistical_comparison_tstudent.manifest.json')]
    if any(path.exists() for path in targets):
        raise FileExistsError('Refusing to overwrite existing t-test statistics')

    # Join by query ID, not by row position: this guarantees paired comparisons.
    tables: dict[str, pd.DataFrame] = {}
    common_ids = None
    #for each model, read the per-query metrics from the parquet file, validate the data, and store it in a dictionary
    for name, path in files.items():
        df = pd.read_parquet(path, columns=['query_id', PRIMARY_METRIC])
        if df['query_id'].isna().any():
            raise ValueError(f'{name}: missing query IDs')
        df['query_id'] = df['query_id'].astype(str)
        if df['query_id'].duplicated().any():
            raise ValueError(f'{name}: duplicate query IDs')
        if len(df) != args.expected_test_queries:
            raise ValueError(f'{name}: expected {args.expected_test_queries} queries, got {len(df)}')
        if not np.isfinite(df[[PRIMARY_METRIC]].to_numpy(dtype=np.float64)).all():
            raise ValueError(f'{name}: non-finite metric values')
        ids = set(df.query_id)
        #check that the query IDs are the same across all models
        if common_ids is None:
            common_ids = ids
        elif ids != common_ids:
            raise ValueError(f'{name}: query IDs differ across test model outputs')
        tables[name] = df.set_index('query_id').sort_index()
    query_count = len(common_ids)

    records = []
    for old_name, new_name in PAIRS:
        old_values = tables[old_name][PRIMARY_METRIC].to_numpy(dtype=np.float64)
        new_values = tables[new_name][PRIMARY_METRIC].to_numpy(dtype=np.float64)
        for values in (old_values, new_values):
            if np.any((values < -1e-12) | (values > 1 + 1e-12)):
                raise ValueError('NDCG@10 outside [0, 1]')
        differences = new_values - old_values
        delta = float(differences.mean())
        sd = float(differences.std(ddof=1))
        if np.ptp(differences) == 0 or sd == 0:
            raise ValueError(f'{old_name} -> {new_name}: constant differences; ordinary t-test undefined')
        se = sd / np.sqrt(query_count)
        df = query_count - 1
        result = stats.ttest_rel(new_values, old_values, alternative='two-sided')
        t_stat, pvalue = float(result.statistic), float(result.pvalue)
        if not np.isfinite([t_stat, pvalue]).all():
            raise ValueError('Non-finite t-test result')
        critical = float(stats.t.ppf(0.975, df))
        baseline = float(old_values.mean())
        records.append({
            'model_a': old_name, 'model_b': new_name, 'metric': PRIMARY_METRIC,
            'n_queries': query_count, 'mean_a': baseline,
            'mean_b': float(new_values.mean()), 'mean_difference': delta,
            'sd_difference': sd, 'standard_error': float(se),
            't_statistic': t_stat, 'degrees_of_freedom': df, 'p_value': pvalue,
            'ci95_lower': float(delta - critical * se), 'ci95_upper': float(delta + critical * se),
        })
    adjusted = holm_correction([row['p_value'] for row in records])
    for row, corrected in zip(records, adjusted):
        row['p_value_holm'] = corrected
        row['significant_holm'] = bool(corrected < args.alpha)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(targets[0], index=False)
    write_json_atomic(targets[1], {'primary_metric': PRIMARY_METRIC, 'comparisons': records})
    write_json_atomic(targets[2], {
        'method': 'two-sided paired Student t-test',
        'null_hypothesis': 'population mean paired per-query difference equals zero',
        'primary_metric': PRIMARY_METRIC, 'query_count': query_count,
        'pairs': [list(pair) for pair in PAIRS], 'alpha': args.alpha,
        'multiple_testing_correction': 'Holm across three nDCG@10 t-tests',
        'confidence_interval': '95% Student t interval for mean paired difference; individual, not multiplicity-adjusted',
        'assumptions': 'Independent query-level differences, nonzero variance; normal differences for exact finite-sample inference or adequate large-sample approximation.',
        'source_files': {name: str(path.resolve()) for name, path in files.items()},
    })
    for row in records:
        print(f"{row['model_a']} -> {row['model_b']}: "
              f"delta NDCG@10={row['mean_difference']:+.6f}, "
              f"t({row['degrees_of_freedom']})={row['t_statistic']:.6f}, "
              f"p={row['p_value']:.8e}, Holm p={row['p_value_holm']:.8e}, "
              f"95% CI=[{row['ci95_lower']:.6f}, {row['ci95_upper']:.6f}], "
              f"significant={row['significant_holm']}", flush=True)
    print('PAIRED STUDENT T-TEST COMPLETE', flush=True)


if __name__ == '__main__':
    main()
