"""FEB-RAG pipeline entry point: data preparation, ranking, and explanations.

Run ``python main.py --stage <stage> --plan`` to inspect the commands first.
All paths are relative to the project root, unless absolute paths are supplied.
This entry point delegates computation to the existing numbered scripts.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_SRC = ROOT / 'src' / 'phase_a' / 'dataset_preparation'
INDEXING_SRC = ROOT / 'src' / 'phase_a' / 'indexing'
EVALUABLE = Path('data/processed/evaluable')
INDEX_ROOT = Path('outputs/indexes/evaluable')
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
VARIANTS = ('Baseline', 'BaselineReviews', 'BaselineReviewsUserFeedback')

#operations we can run from terminal
STAGES = (
    'all', 'phase-a', 'phase-b', 'phase-c',
    'matching', 'aggregate', 'build', 'validate',
    'index-bm25', 'index-dense', 'index-reviews', 'index-all',
    'validation-split', 'ltr-train-data', 'ltr-validation-data',
    'ltr-test-data', 'ltr-data-all', 'train-ranker', 'evaluate-ranker',
    'statistics', 'statistics-tstudent', 'generate-explanations', 'grounding-structural',
    'grounding-llm', 'grounding-nli', 'grounding-nli-assisted', 'grounding-all',
)

#function to run a python script 
def run_script(script: Path, *arguments: object, plan: bool = False) -> None:
    """Execute a numbered script with the same interpreter as this entry point."""
    if not script.is_file():
        raise FileNotFoundError(f'Script not found: {script}')
    command = [sys.executable, '-u', str(script), *map(str, arguments)]
    print(f'\nRUN: {script.relative_to(ROOT)}', flush=True)
    if plan:
        print(' '.join(command), flush=True)
    else:
        subprocess.run(command, cwd=ROOT, check=True)


def run_module(module: str, *arguments: object, plan: bool = False) -> None:
    """Run Phase B/C as modules so their src.* imports resolve reliably."""
    command = [sys.executable, '-u', '-m', module, *map(str, arguments)]
    print(f'\nRUN: {module}', flush=True)
    if plan:
        print(' '.join(command), flush=True)
    else:
        subprocess.run(command, cwd=ROOT, check=True)

#load amazon reviews categories
def load_categories() -> list[str]:
    path = ROOT / 'categories.txt'
    categories = [line.strip() for line in path.read_text(encoding='utf-8').splitlines()
                  if line.strip() and not line.lstrip().startswith('#')]
    if len(categories) != 34 or len(set(categories)) != 34:
        raise ValueError('Expected 34 distinct Amazon categories')
    return categories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--plan', action='store_true', help='Print commands without running them')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--cleanup-sources', action='store_true',
                        help='Only Phase A matching: allow removal after verified backup')
    parser.add_argument('--backup-dir', type=Path)
    parser.add_argument('--review-index-dir', type=Path,
                        default=INDEX_ROOT / 'reviews_sentence_aware')
    parser.add_argument('--variant', choices=VARIANTS,
                        default='BaselineReviewsUserFeedback',
                        help='Phase C ranker used for generating explanations')
    parser.add_argument('--phase-c-output-root', type=Path,
                        default=Path('outputs/evaluation/phase_c'))    
    parser.add_argument('--grounding-output-root', type=Path,
                        default=Path('outputs/evaluation/phase_c_grounding_final'))
    parser.add_argument('--limit', type=int, default=0,
                        help='Only Phase C generation/judging: first N queries; 0 means all')
    parser.add_argument('--no-llm', action='store_true',
                        help='Phase C explanation generator: use deterministic fallback only')
    parser.add_argument('--nli-threshold', type=float, default=0.80)
    parser.add_argument('--nli-margin', type=float, default=0.30)
    parser.add_argument('--pilot-per-type', type=int, default=0,
                        help='NLI-assisted judge: sample N disagreements per ordered label pair; 0 means all')
    parser.add_argument('--control', action='store_true',
                        help='NLI-assisted judge: also repeat evaluation without NLI')
    parser.add_argument('--retry-errors', action='store_true',
                        help='NLI-assisted judge: retry failed revisions')
    parser.add_argument('--dry-run', action='store_true',
                        help='NLI-assisted judge: analyse disagreements without loading the model')
    args = parser.parse_args()
    if args.pilot_per_type < 0:
        parser.error('--pilot-per-type must be nonnegative')
    if args.threads < 1 or args.limit < 0:
        parser.error('--threads must be positive and --limit nonnegative')
    if not 0 < args.nli_threshold <= 1 or not 0 <= args.nli_margin <= 1:
        parser.error('Invalid NLI threshold or margin')
    if args.cleanup_sources and args.plan:
        print('PLAN ONLY: cleanup will NOT be performed.', flush=True)

    stage = args.stage
    wants = lambda *names: stage in ('all', *names)

    # Phase A: Amazon review matching, dataset creation, validation and indexes.
    if wants('phase-a', 'matching'):
        matching_args = load_categories()
        if args.cleanup_sources:
            matching_args.append('--cleanup')
        if args.backup_dir:
            matching_args.extend(['--backup-dir', str(args.backup_dir.resolve())])
        run_script(DATASET_SRC / '01_process_amazon_categories.py', *matching_args, plan=args.plan)

    for name, script, config in (
        ('aggregate', '03_matching_aggregate.py', 'configs/matching.yaml'),
        ('build', '04_dataset_builder.py', 'configs/dataset.yaml'),
        ('validate', '05_dataset_validator.py', 'configs/validation.yaml'),
    ):
        if wants('phase-a', name):
            run_script(DATASET_SRC / script, '--config', config, plan=args.plan)

    if wants('phase-a', 'index-all', 'index-bm25'):
        run_script(INDEXING_SRC / '06_product_bm25.py', 'build',
                   '--products', EVALUABLE / 'products.parquet',
                   '--index', INDEX_ROOT / 'products_bm25.sqlite', plan=args.plan)

    if wants('phase-a', 'index-all', 'index-dense'):
        run_script(INDEXING_SRC / '07_product_dense.py', 'build',
                   '--products', EVALUABLE / 'products.parquet',
                   '--index-dir', INDEX_ROOT / 'products_dense',
                   '--model', EMBEDDING_MODEL, '--device', args.device,
                   '--batch-size', 128, '--threads', 8,
                   '--nlist', 2048, '--nprobe', 64, '--train-size', 100000,
                   plan=args.plan)

    if wants('phase-a', 'index-all', 'index-reviews'):
        run_script(INDEXING_SRC / '08_review_kb_sentence_aware.py', 'build',
                   '--reviews', EVALUABLE / 'reviews.parquet',
                   '--index-dir', args.review_index_dir,
                   '--model', EMBEDDING_MODEL, '--device', args.device,
                   '--batch-size', 256, '--encode-batch-size', 64,
                   '--max-tokens', 256, '--overlap', 32, '--max-reviews', 0,
                   plan=args.plan)

    # Phase B: create fixed validation IDs, prepare three splits, train and test.
    if wants('phase-b', 'validation-split'):
        split_path = ROOT / 'data/splits/validation_queries.parquet'
        manifest_path = split_path.with_suffix('.manifest.json')
        if split_path.exists() and manifest_path.exists():
            print('\nSKIP validation-split: both split and manifest already exist.', flush=True)
        elif split_path.exists() or manifest_path.exists():
            raise RuntimeError('Incomplete validation split: one of split/manifest is missing')
        else:
            run_module('src.phase_b.preparation.create_validation_split', plan=args.plan)

    for split in ('train', 'validation', 'test'):
        if wants('phase-b', 'ltr-data-all', f'ltr-{split}-data'):
            run_module('src.phase_b.preparation.14_prepare_ltr_dataset',
                       '--split', split,
                       '--output', f'outputs/ltr/esci_judged_{split}.parquet',
                       '--kb-dir', args.review_index_dir,
                       '--threads', args.threads, '--device', args.device,
                       plan=args.plan)

    if wants('phase-b', 'train-ranker'):
        run_module('src.phase_b.training.15_train_lambdamart',
                   '--threads', args.threads, plan=args.plan)
    if wants('phase-b', 'evaluate-ranker'):
        run_module('src.phase_b.evaluation.16_evaluate_lambdamart',
                   '--threads', args.threads, plan=args.plan)
    if wants('phase-b', 'statistics'):
        run_module('src.phase_b.evaluation.17_statistical_comparison', plan=args.plan)

    if wants('phase-b', 'statistics-tstudent'):
        run_module('src.phase_b.evaluation.16_statistical_comparison_tstudent', plan=args.plan)

    # Phase C: only the selected final variant, using frozen Phase B predictions.
    if wants('phase-c', 'generate-explanations'):
        generation_args = [
            '--variant', args.variant,
            '--output-root', args.phase_c_output_root,
            '--bundle-dir', 'outputs/ltr/esci_judged_test.parquet.bundles',
            '--device', args.device, '--limit', args.limit,
        ]
        if args.no_llm:
            generation_args.append('--no-llm')
        run_module('src.phase_c.19_generate_explanations',
                   *generation_args, plan=args.plan)

    explanation_dir = args.phase_c_output_root / args.variant
    for mode in ('structural', 'llm', 'nli'):
        if wants('phase-c', 'grounding-all', f'grounding-{mode}'):
            judge_args = [
                '--input-dir', explanation_dir,
                '--output-dir', args.grounding_output_root / args.variant / mode,
                '--mode', mode, '--device', args.device, '--limit', args.limit,
            ]
            if mode == 'nli':
                judge_args.extend(['--nli-threshold', args.nli_threshold,
                                   '--nli-margin', args.nli_margin])
            run_module('src.phase_c.20_grounding_judge', *judge_args, plan=args.plan)

    if wants('phase-c', 'grounding-all', 'grounding-nli-assisted'):
        assisted_args = [
            '--source-dir', explanation_dir,
            '--llm-dir', args.grounding_output_root / args.variant / 'llm',
            '--nli-dir', args.grounding_output_root / args.variant / 'nli',
            '--output-dir', args.grounding_output_root / args.variant / 'nli_assisted',
            '--device', args.device, '--pilot-per-type', args.pilot_per_type,
        ]
        if args.control:
            assisted_args.append('--control')
        if args.retry_errors:
            assisted_args.append('--retry-errors')
        if args.dry_run:
            assisted_args.append('--dry-run')
        run_module('src.phase_c.21_nliassistedllmjudge', *assisted_args, plan=args.plan)

    print('\nFEB-RAG requested stage(s) completed.', flush=True)


if __name__ == '__main__':
    main()
