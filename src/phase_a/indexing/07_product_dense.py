# Semantic retrieval using MiniLM embeddings and a FAISS index.
# Keep the original formulas, thresholds, and ordering unchanged.
"""FEB-RAG A2: product dense retrieval; no user profiles, no ESCI labels in the index.
Builds normalized MiniLM vectors using GPU if available, persists embeddings +
ordered product IDs, and indexes them with FAISS IVF-Flat (inner product).
"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import faiss
import numpy as np
import pyarrow.parquet as pq
LOG = logging.getLogger("product_dense")
DEFAULT_PRODUCTS = "data/processed/evaluable/products.parquet"
DEFAULT_DIR = "outputs/indexes/evaluable/products_dense"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FIELDS = ("product_title", "product_brand", "product_color", "product_bullet_point", "product_description")

#convert a value to a string representation, handling None, lists, tuples, and numpy arrays.
def as_text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(as_text(x) for x in value)
    if isinstance(value, np.ndarray):
        return " ".join(as_text(x) for x in value.tolist())
    return str(value)


#Combine product text fields before computing embeddings
def product_text(data, i):
    return " ".join(as_text(data[field][i]) for field in FIELDS).strip()[:12000]


def load_model(name, device):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device=device)

#save a JSON file atomically to avoid partial writes
#write to a temp file and then rename it.
def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)



# Compute and save normalized embeddings, then build the FAISS index.
def build(args):
    source = Path(args.products)
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.batch_size < 1 or args.threads < 1 or args.nlist < 1 or args.train_size < 1:
        raise ValueError("Batch, thread, nlist and train-size must be positive")
    out = Path(args.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    #output files definitions
    index_file = out / "index.faiss"
    manifest_file = out / "manifest.json"
    progress_file = out / "build_progress.json"
    ids_file = out / "product_ids.npy"
    vectors_file = out / "embeddings.float32"

    #stop execution if any of the output files already exist to prevent overwriting
    if manifest_file.exists() or index_file.exists():
        raise FileExistsError(f"Index already present in {out}. Not overwriting.")

    #dataset reading and embedding generation
    pf = pq.ParquetFile(source)
    n = pf.metadata.num_rows
    dim = 384  # all-MiniLM-L6-v2 output dimension, verified at runtime
    #look for checkpoint to resume from previous progress if available
    if progress_file.exists():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if (progress.get("rows") != n or progress.get("model") != args.model
                or progress.get("products") != str(source.resolve())):
            raise ValueError("Checkpoint incompatible with the requested inputs")
        if not ids_file.exists() or not vectors_file.exists():
            raise ValueError("Checkpoint incomplete: missing embeddings/IDs files")
        start = int(progress["done"])
        ids = np.load(ids_file, mmap_mode="r+")
        vecs = np.memmap(vectors_file, dtype="float32", mode="r+", shape=(n, dim))
        LOG.info("Riprendo dal record %s / %s", start, n)
    else:
        if ids_file.exists() or vectors_file.exists():
            raise FileExistsError("files already exist: remove them or use --index-dir to a new path")
        ids = np.lib.format.open_memmap(ids_file, mode="w+", dtype="U20", shape=(n,))
        vecs = np.memmap(vectors_file, dtype="float32", mode="w+", shape=(n, dim))
        start = 0
        atomic_json(progress_file, {"done": 0, "rows": n, "model": args.model,
                                     "products": str(source.resolve())})
    if start < n:
        #load the embedding model and verify its output dimension matches the expected dimension
        model = load_model(args.model, args.device)
        real_dim = model.get_sentence_embedding_dimension()
        if real_dim != dim:
            raise ValueError(f"Unexpected embedding dimension: {real_dim} != {dim}")
        offset = 0
        #columns to read from the Parquet file, including product_id and the text fields defined in FIELDS
        cols = ["product_id", *FIELDS]
        #read the Parquet file in batches, compute embeddings for each batch, and store them in the memory-mapped arrays
        for batch in pf.iter_batches(batch_size=args.batch_size, columns=cols):
            size = batch.num_rows
            if offset + size <= start:
                offset += size
                continue
            if offset < start:
                raise ValueError("Checkpoint uses the same --batch-size")
            data = batch.to_pydict()
            texts = [product_text(data, i) for i in range(size)]
            #compute normalized embeddings for the batch of product texts using the MiniLM model
            embeddings = np.asarray(model.encode(texts, batch_size=args.batch_size,
                                                  normalize_embeddings=True,
                                                  show_progress_bar=False), dtype="float32")
            if embeddings.shape != (size, dim):
                raise ValueError(f"Shape embeddings unexpected: {embeddings.shape}")
            #save embeddings using offset to write in the right position
            #start from offset to offset + size, and convert product IDs to strings for storage
            vecs[offset:offset + size] = embeddings
            ids[offset:offset + size] = [str(x) for x in data["product_id"]]
            vecs.flush(); ids.flush() #flush the memory-mapped arrays to disk to ensure data integrity
            offset += size
            #update the progress file with the current offset, total rows, model name, source product file, and batch size
            atomic_json(progress_file, {"done": offset, "rows": n, "model": args.model,
                                         "products": str(source.resolve()),
                                         "batch_size": args.batch_size})
            if offset % 10000 < size or offset == n:
                LOG.info("Embedding generated: %s / %s", f"{offset:,}", f"{n:,}")
        del model
    #build the FAISS index using the generated embeddings and product IDs
    faiss.omp_set_num_threads(args.threads)
    nlist = min(args.nlist, max(1, n // 40))
    if nlist < 1:
        raise ValueError("Empty dataset")
    #train the FAISS IVF-Flat index using a random sample of the embeddings, 
    #and then add all embeddings to the index in batches
    LOG.info("Training index IVF-Flat: nlist=%s, dimension=%s", nlist, dim)
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    rng = np.random.default_rng(42)
    sample = min(n, max(args.train_size, 40 * nlist))
    sampled_indices = rng.choice(n, size=sample, replace=False)
    #train the index with the sampled embeddings, ensuring they are contiguous in memory and of type float32
    index.train(np.ascontiguousarray(vecs[sampled_indices], dtype="float32"))
    for offset in range(0, n, 20000):
        stop = min(offset + 20000, n)
        index.add(np.ascontiguousarray(vecs[offset:stop], dtype="float32"))
        if stop % 100000 < 20000 or stop == n:
            LOG.info("FAISS index updated: %s / %s", f"{stop:,}", f"{n:,}")
    if index.ntotal != n:
        raise AssertionError(f"FAISS {index.ntotal} != Parquet {n}")
    temp_index = out / "index.faiss.building"
    faiss.write_index(index, str(temp_index))
    temp_index.replace(index_file)
    #save the manifest file with metadata about the index build, 
    #including the number of products, embedding dimension, model used, 
    #index type, nlist, default nprobe, source product file, paths to the 
    # ID mapping and embeddings files, index file path, and training sample size
    manifest = {"products": n, "dimension": dim, "model": args.model,
                "index_type": "IVF-Flat / inner product (normalized vectors)",
                "nlist": nlist, "default_nprobe": args.nprobe,
                "products_source": str(source.resolve()),
                "id_mapping": ids_file.name, "embeddings": vectors_file.name,
                "index": index_file.name, "train_size": sample}
    atomic_json(manifest_file, manifest)
    progress_file.unlink(missing_ok=True)
    LOG.info("Indice completato: %s prodotti in %s", f"{n:,}", out)



def main():
    parser = argparse.ArgumentParser(
        description="FEB-RAG A2: Build product dense index using MiniLM and FAISS"
    )

    # Input product dataset and output directory.
    parser.add_argument("--products", default=DEFAULT_PRODUCTS)
    parser.add_argument("--index-dir", default=DEFAULT_DIR)

    # Embedding model and processing configuration.
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)

    # FAISS index configuration.
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--nlist", type=int, default=2048)
    parser.add_argument("--nprobe", type=int, default=64)
    parser.add_argument("--train-size", type=int, default=100000)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    build(args)


if __name__ == "__main__":
    main()