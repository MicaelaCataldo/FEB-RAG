"""
FEB-RAG A3: Review Knowledge Base construction.

Builds a persistent semantic knowledge base from product reviews
in the Evaluable subset.

Reviews are split into text chunks, each encoded into a normalized
384-dimensional MiniLM embedding and stored as a float16 vector.
SQLite stores the corresponding chunk text, product ID and metadata.

The build process supports checkpoint-based recovery from interruptions.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

LOG = logging.getLogger('review_kb')
DEFAULT_SOURCE = 'data/processed/evaluable/reviews.parquet'
DEFAULT_OUT = 'outputs/indexes/evaluable/reviews'
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
DTYPE = np.dtype('<f2')

#save a JSON file atomically to avoid partial writes
def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

#compute a signature for the source file, including path, size, and modification time.
def source_signature(path: Path) -> dict:
    stat = path.stat()
    return {'path': str(path.resolve()), 'size_bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns}


#Open the SQLite database for Knowledge Base construction.
def connect(db_path: Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        return sqlite3.connect(f'file:{db_path.resolve()}?mode=ro', uri=True)
    conn = sqlite3.connect(db_path)
    conn.execute('PRAGMA journal_mode=WAL') #Write-Ahead Logging means readers don't block writers and vice versa.
    conn.execute('PRAGMA synchronous=FULL')#Full synchronous mode ensures that all writes are fully committed to disk before returning.
    conn.execute('PRAGMA busy_timeout=30000')#timeout in milliseconds for database locks, allowing for retries instead of immediate failure.
    return conn

# Initialize the SQLite database schema for progress tracking and chunk storage.
def init_db(conn: sqlite3.Connection) -> None:
    #progress table tracks the number of source rows processed and the number of chunks created.
    #chunks table stores the actual chunk data, including product ID, review row, chunk number, 
    #chunk text, and associated metadata like rating, helpful votes, and verified purchase status.
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS progress (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            source_rows INTEGER NOT NULL,
            chunks INTEGER NOT NULL
        );
        INSERT OR IGNORE INTO progress (id, source_rows, chunks) VALUES (1, 0, 0);
        CREATE TABLE IF NOT EXISTS chunks (
            vector_id INTEGER PRIMARY KEY,
            product_id TEXT NOT NULL,
            review_row INTEGER NOT NULL,
            chunk_number INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            rating REAL,
            helpful_vote INTEGER,
            verified_purchase INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_product ON chunks(product_id);
    ''')


# Split reviews at sentence boundaries, preserving product/source links.
# A sentence longer than the model capacity is split with token overlap.
#we need this regex to split text into sentences while preserving punctuation and whitespace.
#this regex looks for sentence-ending punctuation (., !, ?) followed by whitespace or a newline, and splits the text accordingly.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\w\"\'(\[])|\n+")
CHUNKING_STRATEGY = "sentence_aware_v1"

#we want to obtain chunks of text that fit within the model's token limit, 
# while also allowing for some overlap between chunks to preserve context.
#default values are max_tokens=256 and overlap=32, which means each chunk can have up to 256 tokens,
# and there can be an overlap of 32 tokens between consecutive chunks.
def make_chunks(tokenizer, title, text, max_tokens: int, overlap: int) -> list[str]:
    #title and text are combined into a single string
    content = ' '.join(str(v).strip() for v in (title, text)
                       if v is not None and str(v).strip())
    if not content:
        return []
    #we calculate the effective capacity for each chunk by subtracting the number 
    #of special tokens added by the tokenizer from the max_tokens limit.
    capacity = max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    if capacity <= 0 or overlap >= capacity or overlap < 0:
        raise ValueError('max_tokens is too small or overlap is invalid')

#text is turned into a sequence of tokens using the tokenizer,
# and we count the number of tokens in each sentence.
    def token_count(value: str) -> int:
        return len(tokenizer.encode(value, add_special_tokens=False, truncation=False))

#fallback function for sentences that exceed the model's token capacity.
#when a sentence exceeds the capacity, we split it into smaller segments that fit within the limit,
# while also allowing for some overlap between segments to preserve context.

    def safe_token_windows(value: str) -> list[str]:
        """Fallback for sentences that cannot fit in a single model window."""
        #value is the sentence that needs to be split into smaller segments
        ids = tokenizer.encode(value, add_special_tokens=False, truncation=False)
        chunks = []
        pos = 0
        while pos < len(ids): 
            segment = ids[pos:pos + capacity]
            # Decoding/re-encoding can change token counts: shrink if needed.
            while segment:
                #decoded is the text representation of the current segment of tokens, 
                # and we check if it fits within the capacity limit
                #we need to decode the segment back into text to ensure that it doesn't exceed 
                # the token limit after decoding, as decoding can sometimes change the token count.
                decoded = tokenizer.decode(segment, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=True).strip()
                #check token is valid and save it
                if decoded and token_count(decoded) <= capacity:
                    chunks.append(decoded)
                    break
                #if the decoded segment is too long, we remove the last token and try again
                segment = segment[:-1]
            #if we couldn't find a valid segment that fits within the capacity, we raise an error
            if not segment:
                raise RuntimeError('Unable to encode a segment of the sentence')
            #we advance the position for the next segment, ensuring that we don't exceed the length of the token sequence
            if pos + len(segment) >= len(ids):
                break
            advance = len(segment) - min(overlap, len(segment) - 1)
            pos += advance
        return chunks

    # Conservative regex segmentation: punctuation followed by whitespace.
    # Abbreviations may produce additional splits, but no text is discarded.
    sentences = [part.strip() for part in SENTENCE_BOUNDARY.split(content) if part.strip()]
    result = []
    current = []
#flush function is used to finalize the current chunk of sentences and add it to the result list.
    def flush():
        if current:
            result.append(' '.join(current))
#for each sentence, we check if it fits within the model's token capacity
    for sentence in sentences:
        if token_count(sentence) > capacity:
            flush()
            current = []
            result.extend(safe_token_windows(sentence))
            continue
        #if adding the current sentence to the existing chunk would exceed the capacity, 
        #we flush the current chunk and start a new one.
        candidate = ' '.join(current + [sentence])
        #current is a list of sentences that are being accumulated into a chunk, 
        # and candidate is the potential new chunk that includes the current sentences plus the new sentence
        if current and token_count(candidate) > capacity:
            flush()
            # Keep whole trailing sentences up to the requested overlap budget.
            tail = []
            #for each previous sentence in the current chunk, 
            # we check if adding it to the tail would exceed 
            # the overlap limit or the capacity limit.
            for previous in reversed(current):
                proposed = [previous] + tail
                if token_count(' '.join(proposed)) > overlap:
                    break
                if token_count(' '.join(proposed + [sentence])) > capacity:
                    break
                tail = proposed
            current = tail + [sentence]
        else:
            current.append(sentence)
    flush()
    # Guard against tokenizer boundary effects, including whitespace normalization.
    if any(token_count(chunk) > capacity for chunk in result):
        raise RuntimeError('Chunk oltre il limite del modello')
    return result


def load_model(model_name: str, device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, device=device)


# Index review chunks and save progress for resuming interrupted runs.
def build(args) -> None:
    src = Path(args.reviews)
    if not src.is_file():
        raise FileNotFoundError(src)
    if args.batch_size < 1 or args.encode_batch_size < 1 or args.max_reviews < 0:
        raise ValueError('batch sizes must be positive. max-reviews >= 0')
    if args.max_tokens < 4 or args.overlap < 0:
        raise ValueError('Chunking parameters are not valid')
    out = Path(args.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    db_path, vec_path = out / 'chunks.sqlite', out / 'embeddings.float16'
    manifest_path = out / 'manifest.json'
    signature = source_signature(src)
    pf = pq.ParquetFile(src)
    total_rows = pf.metadata.num_rows
    params = {'source': signature, 'model': args.model,
              'max_tokens': args.max_tokens, 'overlap': args.overlap,
              'chunking_strategy': CHUNKING_STRATEGY,
              'dtype': 'float16', 'dimension': 384, 'total_source_rows': total_rows}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        for key, value in params.items():
            if manifest.get(key) != value:
                raise ValueError(f'existing Knowledge Base in not compatible: {key}')
    elif db_path.exists() or vec_path.exists():
        raise FileExistsError('Kb SQLite or embeddings file already exists, but no manifest.json found')
    else:
        atomic_json(manifest_path, {**params, 'status': 'building', 'source_rows': 0, 'chunks': 0})

    conn = connect(db_path)
    try:
        init_db(conn)
        done, vector_count = conn.execute('SELECT source_rows, chunks FROM progress WHERE id=1').fetchone()
        size_per_vector = 384 * DTYPE.itemsize
        actual_bytes = vec_path.stat().st_size if vec_path.exists() else 0
        expected_bytes = vector_count * size_per_vector
        if actual_bytes < expected_bytes:
            raise RuntimeError('insufficient bytes in embeddings file: expected %s, got %s', expected_bytes, actual_bytes)
        if actual_bytes > expected_bytes:
            LOG.warning('extraneous bytes in embeddings file: %s bytes', actual_bytes - expected_bytes)
            with vec_path.open('r+b') as vf:
                vf.truncate(expected_bytes)
        if done >= total_rows or (args.max_reviews and done >= args.max_reviews):
            LOG.info('no new reviews to process: %s/%s', done, total_rows)
            return
        model = load_model(args.model, args.device)
        dim = model.get_sentence_embedding_dimension()
        if dim != 384:
            raise ValueError(f'Expected sentence embedding dimension 384, got {dim}')
        tokenizer = model.tokenizer
        if args.max_tokens > model.max_seq_length:
            raise ValueError(f'max_tokens {args.max_tokens} is bigger than model.max_seq_length {model.max_seq_length}')
        # Open raw embeddings in append mode; SQLite progress commits after fsync.
        offset = 0
        columns = ['product_id', 'title', 'text', 'rating', 'helpful_vote', 'verified_purchase']
        #we open the embeddings file in append-binary mode, allowing us to 
        # add new embeddings to the end of the file without overwriting existing data.
        with vec_path.open('ab') as vf:
            #we iterate over the review data in batches, processing each batch to create embeddings for the review chunks.
            for batch in pf.iter_batches(batch_size=args.batch_size, columns=columns):
                #we calculate the end index of the current batch and check if it is less 
                # than or equal to the number of reviews already processed (done).
                batch_end = offset + batch.num_rows
                #if the end index of the current batch is less than or equal to the number of 
                #reviews already processed, we skip this batch and continue to the next one.
                if batch_end <= done:
                    offset = batch_end
                    continue
                #we calculate the starting index for processing the current batch, ensuring that we don't go below zero.
                start = max(0, done - offset)
                #we calculate the number of remaining reviews to process in the current batch,
                # taking into account the maximum number of reviews specified by the user (if any).
                remaining = batch.num_rows - start
                if args.max_reviews:
                    remaining = min(remaining, args.max_reviews - done)
                if remaining <= 0:
                    break
                #we convert the current batch of review data into a Python dictionary for easier access to individual fields.
                data = batch.slice(start, remaining).to_pydict()
                texts = []
                meta = []
                #for each remaining review in the current batch, we extract the product ID and check if it is null.
                for i in range(remaining):
                    review_row = offset + start + i
                    product_id = data['product_id'][i]
                    #if the product ID is null, we raise a ValueError indicating that the product ID is missing for the current review.
                    if product_id is None:
                        raise ValueError(f'product_id is null for review {review_row}')
                    #we use the make_chunks function to split the review title and text into smaller chunks based 
                    # on the specified maximum token limit and overlap.
                    for chunk_num, chunk in enumerate(make_chunks(
                            tokenizer, data['title'][i], data['text'][i],
                            args.max_tokens, args.overlap)):
                        #we append the chunk text to the texts list and create a tuple of metadata for the chunk,
                        # which includes the product ID, review row, chunk number, chunk text, rating, helpful votes, 
                        # and verified purchase status. This tuple is appended to the meta list.
                        texts.append(chunk)
                        meta.append((str(product_id), review_row, chunk_num,
                                     chunk, data['rating'][i], data['helpful_vote'][i],
                                     int(data['verified_purchase'][i]) if data['verified_purchase'][i] is not None else None))
                if texts:
                    #we use the model's encode method to generate embeddings for the list of chunk texts,
                    # specifying the batch size for encoding, normalizing the embeddings, and converting them to a NumPy array.
                    #The resulting embeddings are then saved to the embeddings file in float16 format.
                    embeddings = model.encode(texts, batch_size=args.encode_batch_size,
                                              normalize_embeddings=True,
                                              show_progress_bar=False,
                                              convert_to_numpy=True)
                    if embeddings.shape != (len(texts), 384):
                        raise RuntimeError(f'Unexpected shape for embeddings: {embeddings.shape}')
                    np.asarray(embeddings, dtype=DTYPE).tofile(vf)
                vf.flush()
                os.fsync(vf.fileno())
                #we create a list of tuples called rows, where each tuple contains the vector ID 
                # (calculated as the current vector count plus the index of the chunk), 
                # followed by the metadata for each chunk. 
                # This list will be used to insert the chunk data into the SQLite database.
                rows = [(vector_count + i, *item) for i, item in enumerate(meta)]
                new_done = done + remaining
                new_count = vector_count + len(meta)
                with conn:
                    if rows:
                        #we use the executemany method of the SQLite connection to insert multiple rows of chunk 
                        # data into the chunks table in a single operation.
                        conn.executemany('''INSERT INTO chunks
                           (vector_id, product_id, review_row, chunk_number, chunk_text,
                            rating, helpful_vote, verified_purchase)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)''', rows)
                        #we update the progress table 
                    conn.execute('UPDATE progress SET source_rows=?, chunks=? WHERE id=1',
                                 (new_done, new_count))
                #we update the done and vector_count variables to reflect the new progress after processing the current batch.    
                done, vector_count = new_done, new_count
                offset = batch_end
                #we log the progress of the review processing, including the number of reviews processed, 
                # total reviews, and number of chunks created.
                if done % 10000 < remaining or done == total_rows or (args.max_reviews and done == args.max_reviews):
                    LOG.info('Reviews: %s/%s; chunks: %s', f'{done:,}', f'{total_rows:,}', f'{vector_count:,}')
                if args.max_reviews and done >= args.max_reviews:
                    break
            #we update the manifest.json file with the current progress, including the number 
            #of source rows processed and the number of chunks created.
        atomic_json(manifest_path, {**params, 'status': 'complete' if done == total_rows else 'partial',
                                    'source_rows': done, 'chunks': vector_count})
        LOG.info('Valid checkpoint: %s reviews, %s chunks; %s', done, vector_count, out)
    finally:
        conn.close()



class ReviewKB:
    def __init__(self, root: str, device: str = 'cpu'):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        self.conn = connect(self.root / 'chunks.sqlite', readonly=True)
        _, count = self.conn.execute('SELECT source_rows, chunks FROM progress WHERE id=1').fetchone()
        self.count = count
        self.model = load_model(self.manifest['model'], device)
        path = self.root / 'embeddings.float16'
        if path.stat().st_size < count * 384 * DTYPE.itemsize:
            raise RuntimeError('File embeddings incompleto')
        self.vectors = np.memmap(path, dtype=DTYPE, mode='r', shape=(count, 384)) if count else None

    def search(self, query: str, product_ids: list[str], top_k_per_product: int = 5) -> dict[str, list[dict]]:
        if top_k_per_product < 1:
            raise ValueError('top_k_per_product deve essere positivo')
        unique_ids = list(dict.fromkeys(map(str, product_ids)))
        if not unique_ids:
            return {}
        if len(unique_ids) > 900:
            raise ValueError('Massimo 900 product_id per chiamata')
        placeholders = ','.join('?' for _ in unique_ids)
        rows = self.conn.execute(f'''SELECT vector_id, product_id, review_row, chunk_number,
                                            chunk_text, rating, helpful_vote, verified_purchase
                                     FROM chunks WHERE product_id IN ({placeholders})''', unique_ids).fetchall()
        result = {pid: [] for pid in unique_ids}
        if not rows:
            return result
        q = np.asarray(self.model.encode([query], normalize_embeddings=True), dtype='float32')[0]
        indices = np.array([r[0] for r in rows], dtype=np.int64)
        vec = np.asarray(self.vectors[indices], dtype='float32')
        scores = vec @ q
        for row, score in zip(rows, scores):
            vid, pid, rev, part, text, rating, helpful, verified = row
            result[pid].append({'chunk_id': f'{rev}:{part}', 'review_row': rev,
                                'chunk_number': part, 'text': text, 'similarity': float(score),
                                'rating': rating, 'helpful_vote': helpful,
                                'verified_purchase': None if verified is None else bool(verified)})
        for pid in result:
            result[pid].sort(key=lambda e: (-e['similarity'], e['review_row'], e['chunk_number']))
            result[pid] = result[pid][:top_k_per_product]
        return result

    def close(self):
        self.conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="FEB-RAG A3: Review Knowledge Base construction"
    )

    parser.add_argument('--reviews', default=DEFAULT_SOURCE)
    parser.add_argument('--index-dir', default=DEFAULT_OUT)
    parser.add_argument('--model', default=MODEL_NAME)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--encode-batch-size', type=int, default=64)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--overlap', type=int, default=32)
    parser.add_argument(
        '--max-reviews',
        type=int,
        default=0,
        help='Absolute review processing limit; 0 = entire dataset'
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s'
    )

    build(args)


if __name__ == '__main__':
    main()
    