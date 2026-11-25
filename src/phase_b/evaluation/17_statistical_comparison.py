"""Performs statistical significance tests to compare the ranking performance
of the three LambdaMART models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
#models to compare: Baseline, BaselineReviews, BaselineReviewsUserFeedback
MODELS = ('Baseline', 'BaselineReviews', 'BaselineReviewsUserFeedback')
#pairs of models to compare for statistical significance
PAIRS = (
    ('Baseline', 'BaselineReviews'),
    ('BaselineReviews', 'BaselineReviewsUserFeedback'),
    ('Baseline', 'BaselineReviewsUserFeedback'),
)
# Metric used for statistical comparisons
PRIMARY_METRIC = 'ndcg@10'

#differences is an array of per-query differences between two models' metric values, 
#rng is a random number generator, 
#permutations is the number of Monte Carlo samples to draw, and batch_size controls memory usage. 
#The function returns a two-sided p-value for the null hypothesis that the paired differences are sign-exchangeable.
def paired_permutation_pvalue(differences: np.ndarray, rng: np.random.Generator,
                              permutations: int, batch_size: int = 128) -> float:
    """Two-sided paired sign-flip Monte Carlo p-value with +1 correction."""
    # The observed mean difference is the absolute value of the mean of the differences
    observed = abs(float(differences.mean()))
    # The extreme count is the number of simulated means that are at least as extreme as the observed mean
    extreme = 0
    #for each batch of permutations, generate random sign flips and compute the simulated means
    for start in range(0, permutations, batch_size):
        #count is the number of permutations to generate in this batch, 
        # which is the minimum of batch_size and the remaining permutations
        count = min(batch_size, permutations - start)
        # Generate random signs (+1 or -1) for each difference in the batch
        signs = rng.integers(0, 2, size=(count, len(differences)), dtype=np.int8)
        # Convert 0/1 to -1/+1 by multiplying by 2 and subtracting 1
        signs = signs * 2 - 1
        # Compute the simulated means by multiplying the signs with the differences 
        # and taking the mean across queries
        simulated = np.abs((signs * differences).mean(axis=1))
        # Count how many simulated means are at least as extreme as the observed mean,
        # and add to the extreme count
        extreme += int(np.count_nonzero(simulated >= observed - 1e-15))

        #return the p-value as (extreme + 1) / (permutations + 1) to avoid zero p-values
    return (extreme + 1) / (permutations + 1)

#differences is an array of per-query differences between two models' metric values, 
#rng is a random number generator,
#repetitions is the number of bootstrap samples to draw, and batch_size is the number of samples to process at once.
#The function returns a 95% percentile confidence interval for the mean of the paired differences.
def paired_bootstrap_ci(differences: np.ndarray, rng: np.random.Generator,
                        repetitions: int, batch_size: int = 128) -> tuple[float, float]:
    """95% percentile interval for the mean paired per-query improvement."""
    # The sampled_means array will hold the mean of each bootstrap sample
    sampled_means = np.empty(repetitions, dtype=np.float64)
    n = len(differences)
    #for each batch of bootstrap samples, generate random indices with replacement 
    # and compute the mean of the sampled differences
    for start in range(0, repetitions, batch_size):
        count = min(batch_size, repetitions - start)
        indices = rng.integers(0, n, size=(count, n))
        sampled_means[start:start + count] = differences[indices].mean(axis=1)
    lower, upper = np.quantile(sampled_means, [0.025, 0.975])
    return float(lower), float(upper)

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
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/evaluation/lambdamart/statistics'))
    parser.add_argument('--permutations', type=int, default=100000)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--expected-test-queries', type=int, default=7423)
    args = parser.parse_args()
    if args.permutations < 1 or args.bootstrap < 1 or not (0 < args.alpha < 1):
        parser.error('Permutations/bootstrap must be positive; alpha must be between 0 and 1')

    files = {name: args.evaluation_dir / f'{name}.test_per_query.parquet' for name in MODELS}
    for name, path in files.items():
        if not path.is_file():
            parser.error(f'Missing per-query TEST metrics for {name}: {path}')
    targets = [args.output_dir / 'secondary_metrics_descriptive.csv',
               args.output_dir / 'statistical_comparison.csv',
               args.output_dir / 'statistical_comparison.json',
               args.output_dir / 'statistical_comparison.manifest.json']
    if any(path.exists() for path in targets):
        raise FileExistsError('Refusing to overwrite existing statistics')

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

    # Independent, deterministic pseudo-random sequences for the two procedures
    permutation_rng = np.random.default_rng(args.seed)
    bootstrap_rng = np.random.default_rng(args.seed + 1)
    records = []
    # Compute the mean improvement, permutation p-value and bootstrap CI for each model pair.
    for old_name, new_name in PAIRS:
        #get the per-query metric values for the old and new models, 
        # compute the differences, and calculate the mean difference
        old_values = tables[old_name][PRIMARY_METRIC].to_numpy(dtype=np.float64)
        new_values = tables[new_name][PRIMARY_METRIC].to_numpy(dtype=np.float64)
        differences = new_values - old_values
        delta = float(differences.mean())
        #compute the p-value using the paired permutation test and the 95% confidence interval 
        # using the paired bootstrap method
        pvalue = paired_permutation_pvalue(differences, permutation_rng, args.permutations)
        low, high = paired_bootstrap_ci(differences, bootstrap_rng, args.bootstrap)
        #compute the baseline mean for the old model and store all the results in a record
        baseline = float(old_values.mean())
        records.append({
            'model_a': old_name, 'model_b': new_name, 'metric': PRIMARY_METRIC,
            'n_queries': query_count, 'mean_a': baseline,
            'mean_b': float(new_values.mean()), 'mean_difference': delta,
            'relative_difference_pct': (100.0 * delta / baseline if baseline != 0 else None),
            'p_value': pvalue, 'ci95_lower': low, 'ci95_upper': high,
        })
    # Correct the three NDCG@10 comparisons using Holm adjustment.
    adjusted = holm_correction([row['p_value'] for row in records])
    for record, corrected in zip(records, adjusted):
        record['p_value_holm'] = corrected
        record['significant_holm'] = bool(corrected < args.alpha)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output_dir / 'statistical_comparison.csv', index=False)
    write_json_atomic(args.output_dir / 'statistical_comparison.json', {
        'primary_metric': PRIMARY_METRIC, 'comparisons': records,
    })
    write_json_atomic(args.output_dir / 'statistical_comparison.manifest.json', {
        'method': 'two-sided paired sign-flip permutation test of mean per-query difference',
        'method_reference': {
            'authors': 'Jin, Yangyang; Wang, Xindi; Dong, Qianli',
            'title': 'Black-Box Hyperparameter Optimization for Financial RAG Retrieval: An Efficiency-Effectiveness Trade-Off Study',
            'journal': 'Information', 'year': 2026, 'volume': 17, 'issue': 5,
            'article': 405, 'doi': '10.3390/info17050405', 'section': '2.4',
            'adaptation': 'Same statistical framework, primary nDCG@10 instead of source nDCG@5; three model pairs.',
        },
        'primary_metric': PRIMARY_METRIC,
        'null_hypothesis': 'paired metric differences are sign-exchangeable under the null',
        'permutations': args.permutations, 'p_value_estimation': '(extreme+1)/(permutations+1)',
        'multiple_testing_correction': 'Holm across 3 nDCG@10 model-pair tests',
        'alpha': args.alpha,
        'confidence_interval': '95% paired query-level percentile bootstrap',
        'bootstrap_repetitions': args.bootstrap,
        'seed_permutations': args.seed, 'seed_bootstrap': args.seed + 1,
        'query_count': query_count,
        'pairs': [list(pair) for pair in PAIRS], 'metrics': [PRIMARY_METRIC],
        'source_files': {name: str(path.resolve()) for name, path in files.items()},
        'note': ('Significance is not a measure of effect size. Results describe ESCI judged-candidate '
                 'reranking, not full-catalogue online retrieval.'),
    })
    for row in records:
        print(f"{row['model_a']} -> {row['model_b']}: "
              f"delta NDCG@10={row['mean_difference']:+.6f}, "
              f"p={row['p_value']:.6f}, Holm p={row['p_value_holm']:.6f}, "
              f"95% CI=[{row['ci95_lower']:.6f}, {row['ci95_upper']:.6f}]", flush=True)
    print('PRIMARY-METRIC STATISTICAL COMPARISON COMPLETE', flush=True)


if __name__ == '__main__':
    main()
