"""
FEB-RAG A1: Global product retrieval using SQLite FTS5 (BM25).

The BM25 index is built using product metadata from the Evaluable subset.
Only product titles, brands, colours, bullet points and descriptions are indexed.

"""
from __future__ import annotations
import argparse
import json
import logging
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

LOG = logging.getLogger('febrag.product_bm25')
DEFAULT_INDEX = 'outputs/indexes/evaluable/products_bm25.sqlite'
DEFAULT_PRODUCTS = 'data/processed/evaluable/products.parquet'
DEFAULT_QRELS = 'data/processed/evaluable/query_product_labels.parquet'

#turn value into a string
def textual(value):
    if value is None: return ''
    if isinstance(value, (list, tuple)): return ' '.join(map(textual, value))
    return str(value)


#open connection to SQLite database, optionally in read-only mode
def connection(path, readonly=False):
    if readonly:
        db = sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro', uri=True)
    else:
        db = sqlite3.connect(str(path))
    db.execute('PRAGMA busy_timeout=30000')
    return db


# Build the FTS5 index using product metadata only
def build(args):
    src = Path(args.products)
    if not src.is_file(): raise FileNotFoundError(src)
    dest = Path(args.index)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists(): raise FileExistsError(f'{dest} Already exists: use a new path, do not overwrite an index.')
    tmp = dest.with_name(dest.name + '.building')
    if tmp.exists(): raise FileExistsError(f'Incomplete previous build: {tmp}; check it before removing it.')
    db = connection(tmp)
    start = time.monotonic()
    try:
        db.execute('PRAGMA journal_mode=DELETE') #uses traditional journal to handle transactions 
        db.execute('PRAGMA synchronous=NORMAL') #reduce some sync operations for speed
        db.execute('PRAGMA temp_store=FILE') #temporarily store intermediate data on disk to avoid memory issues
#FTS5 (Full-Text Search 5) is a SQLite extension designed for efficient text search.
#Unlike a regular table, it builds an inverted index that maps terms to the documents
#containing them, enabling fast keyword-based retrieval.
#In our case, each product is represented as an FTS5 document, with separate
#searchable fields for its title, brand, colour, bullet points and description.
        db.execute('CREATE VIRTUAL TABLE products USING fts5(product_id UNINDEXED, title, brand, color, bullets, description, tokenize="unicode61 remove_diacritics 2", detail=full)')
        #selections of the columns to be indexed from the Parquet file, which contains product metadata
        cols = ['product_id','product_title','product_brand','product_color','product_bullet_point','product_description']
    #use pyarrow to read the Parquet file in batches, which is memory-efficient for large datasets
        pf = pq.ParquetFile(src)
        n=0 #keep track of the number of products indexed
        for batch in pf.iter_batches(batch_size=args.batch_size, columns=cols):
            data=batch.to_pydict()
            records=[]
            for i in range(batch.num_rows): #iterate over each row in the batch
                #columns stay distinct, but we convert each value to a string and handle missing values
                vals=[textual(data[col][i]) for col in cols]
                if not vals[0].strip(): raise ValueError('product_id is empty')
                records.append(tuple(vals))
            with db:
                #insert the batch of records into the FTS5 table
                #the 'product_id' is stored but not indexed, while the other fields are indexed for search
                db.executemany('INSERT INTO products (product_id,title,brand,color,bullets,description) VALUES (?,?,?,?,?,?)', records)
            n+=len(records)
            #log is printed every 20 batches
            if n % (args.batch_size*20) < len(records): LOG.info('Indexing %s products', f'{n:,}')
        LOG.info('Optimizing FTS5 index...')
        #reorganizes the internal structures to improve query performance and reduce disk space usage. 
        #This can be especially beneficial after a large number of insertions, as it helps to compact the index 
        #and remove any fragmentation that may have occurred during the indexing process.
        with db: db.execute("INSERT INTO products(products) VALUES ('optimize')")
        count=db.execute('SELECT COUNT(*) FROM products').fetchone()[0]
        if count!=n: raise RuntimeError(f'count mismatch: {count} != {n}')
        db.close()
        tmp.replace(dest)
        #metadata about the index build is saved in a manifest file, 
        #which includes the source file, number of documents, engine used, tokenizer, index path, build time, and notes.
        manifest={'source_products':str(src),'documents':n,'engine':'SQLite FTS5 BM25','fts_tokenizer':'unicode61','index':str(dest),'build_seconds':round(time.monotonic()-start,1),'notes':'Only product metadata, never relevance judgements or user histories'}
        dest.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        LOG.info('Index ready: %s documents in %s', f'{n:,}', dest)
    except Exception:
        db.close()
        raise

def main():
    parser = argparse.ArgumentParser(
        description='FEB-RAG A1: Build product BM25 index using SQLite FTS5'
    )

    parser.add_argument('--products', default=DEFAULT_PRODUCTS)
    parser.add_argument('--index', default=DEFAULT_INDEX)
    parser.add_argument('--batch-size', type=int, default=2000)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s'
    )

    build(args)


if __name__ == '__main__':
    main()