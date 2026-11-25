# FEB-RAG

FEB-RAG is the code developed for a Master's thesis on review-grounded explanations in product recommendation. It combines Amazon ESCI and Amazon Reviews 2023 to retrieve and rank products, then generates explanations based on customer reviews.

The pipeline is organised into three phases. `main.py` can run each phase, the complete pipeline, or individual steps.

## Project structure

```text
feb_rag/
├── main.py
├── categories.txt
├── requirements.txt
├── configs/
│   ├── matching.yaml
│   ├── dataset.yaml
│   └── validation.yaml
└── src/
    ├── phase_a/
    │   ├── dataset_preparation/   # Scripts 01–05
    │   └── indexing/              # Scripts 06–08
    ├── phase_b/
    │   ├── retrieval/             # Script 09
    │   ├── features/              # Scripts 10–13
    │   ├── preparation/           # Validation split and script 14
    │   ├── training/              # Script 15
    │   └── evaluation/            # Scripts 16–17
    └── phase_c/                   # Scripts 18–20
```

## Environment

The project uses Python 3.11. From the project root, install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab
```

NLTK uses additional language data for sentence tokenisation. These resources are downloaded separately because installing the `nltk` package through `requirements.txt` does not install them automatically.

Some steps use GPU inference. Use `--device cuda` on a machine with a compatible CUDA installation, or `--device cpu` where supported. Run the commands from the project root so relative paths and `src` imports resolve correctly.

## Running the pipeline

To inspect the commands before running them:

```bash
python main.py --stage all --plan
```

To execute the complete pipeline:

```bash
python main.py --stage all --device cuda
```

The complete run includes dataset preparation, indexing, ranking, explanation generation and grounding evaluation. It requires the input data, substantial disk space and suitable compute resources. Individual phases can also be run as shown below.

### Phase A — Dataset and indexes

Phase A matches Amazon Reviews 2023 with ESCI, builds and validates the Broad and Evaluable datasets, and creates the product BM25 index, dense product index and sentence-aware review knowledge base. The ranking experiments use the Evaluable dataset.

```bash
python main.py --stage phase-a --device cuda
```

To rebuild only the indexes after preparing the dataset:

```bash
python main.py --stage index-all --device cuda
```

Downloading and processing all categories may require considerable time and storage. The `--cleanup-sources` option should only be used when the required backups have been verified.

### Phase B — Feature extraction and ranking

Phase B retrieves product candidates, computes baseline, review-based and user-feedback features, and prepares train, validation and test datasets for Learning to Rank. Three LambdaMART variants are trained and evaluated: `Baseline`, `BaselineReviews` and `BaselineReviewsUserFeedback`. The phase also includes statistical comparisons.

```bash
python main.py --stage phase-b --device cuda
```

The validation split is saved and reused if it already exists together with its manifest. The dataset preparation step also saves review evidence bundles needed for explanation generation. Individual stages, such as `ltr-test-data`, `train-ranker`, `evaluate-ranker` and `statistics`, can be selected through `--stage`.

### Phase C — Explanations and grounding

Phase C generates product explanations using the selected ranking variant and review evidence. A deterministic fallback is available if an LLM explanation cannot be used. The final evaluation uses a fixed test set of 7,423 queries.

Run explanation generation for the final variant:

```bash
python main.py --stage generate-explanations --variant BaselineReviewsUserFeedback --device cuda
```

For a small test, the generator supports `--limit` when called directly:

```bash
python -m src.phase_c.19_generate_explanations --variant BaselineReviewsUserFeedback --output-root outputs/evaluation/phase_c --limit 3 
```

Generated explanations are saved to:

```text
outputs/evaluation/phase_c/BaselineReviewsUserFeedback/
```

Once the explanations are available, the grounding evaluations can be run separately:

```bash
python main.py --stage grounding-structural --device cuda
python main.py --stage grounding-llm --device cuda
python main.py --stage grounding-nli --device cuda
```

Or run all three evaluations:

```bash
python main.py --stage grounding-all --device cuda
```

Each method has its own output directory under `outputs/evaluation/phase_c_grounding/`. Reports are saved as `query_*.json`, with an aggregated `summary.json`. Existing reports are not overwritten in batch mode; a restarted evaluation processes missing files.

Structural validation checks whether citations have valid identifiers and are attached to explanation sentences. The Qwen and DeBERTa judges assess whether the cited reviews support each sentence. Sentence Support Rate is calculated on fully evaluated explanations, with `uncertain` counted as not supported. Incomplete evaluations are reported separately.

## The main paths used by the pipeline include:

```text
data/raw/
data/processed/evaluable/
data/splits/validation_queries.parquet
outputs/indexes/evaluable/
outputs/ltr/esci_judged_train.parquet
outputs/ltr/esci_judged_validation.parquet
outputs/ltr/esci_judged_test.parquet
outputs/ltr/esci_judged_test.parquet.bundles/
outputs/models/ltr/esci_judged/
outputs/evaluation/lambdamart/
outputs/evaluation/phase_c/
outputs/evaluation/phase_c_grounding/
```

