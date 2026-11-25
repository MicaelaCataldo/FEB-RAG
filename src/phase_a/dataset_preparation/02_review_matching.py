"""Incremental ESCI–Amazon Reviews matcher. One atomic output per category.
"""
from __future__ import annotations
import argparse
import json
import gzip
import logging
import os
import re
from collections import Counter
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from rapidfuzz import fuzz

LOG = logging.getLogger('review_matching')
FIELDS = ['matched_esci_product_id','asin','parent_asin','match_type','title','text','rating','user_id','timestamp','helpful_vote','verified_purchase']
SCHEMA = pa.schema([
    ('matched_esci_product_id', pa.string()), ('asin', pa.string()),
    ('parent_asin', pa.string()), ('match_type', pa.string()),
    ('title', pa.string()), ('text', pa.string()), ('rating', pa.float64()),
    ('user_id', pa.string()), ('timestamp', pa.int64()),
    ('helpful_vote', pa.int64()), ('verified_purchase', pa.bool_())
])

def norm(v): #normalizaton of text field 
    return str(v).strip().upper() if v is not None else ''

#clean and nomalize titles (lowercase and no special characters)
def clean_title(v):
    return re.sub(r'[^a-z0-9]+', ' ', str(v or '').lower()).strip()

#Write a batch of matched reviews to Parquet and clear the batch
def write_batch(writer, batch):
    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
    batch.clear()

#open a json file, compressed or not
def open_jsonl(path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/matching.yaml')
    args = parser.parse_args()
    #configuration loading
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    #read three columns from ESCI dataset
    examples = pd.read_parquet(cfg['esci_examples'], columns=['product_id','product_locale','large_version'])
    #filters 
    ids = set(examples.loc[(examples.product_locale.astype(str).str.lower() == 'us') & #select us portion
                           (examples.large_version == 1), #select large version
                           'product_id'].dropna().map(norm))#drops ids that do not respect conditions
    del examples
    #read esci products
    products = pd.read_parquet(cfg['esci_products'], columns=['product_id','product_locale','product_title'])
    #titles dictionary
    titles = {norm(r.product_id): clean_title(r.product_title) #title and id saved and normalized
              for r in products.itertuples(index=False) #for each esci product
              if str(r.product_locale).lower() == 'us' and norm(r.product_id) in ids} #if it's from US and its asin is in ids
    del products
    root = Path(cfg['amazon_root'])
    directory = Path(cfg.get('category_output_dir', 'data/interim/matching'))
    directory.mkdir(parents=True, exist_ok=True)
    #rapidfuzz similarity threshold
    threshold = float(cfg.get('min_parent_title_similarity', 70))
    batch_size = int(cfg.get('batch_size', 20000))
    #save amazon categories
    categories = sorted(p.name.removesuffix('.jsonl') for p in (root/'raw/review_categories').glob('*.jsonl'))
    #if categories are specified in config, use those
    if cfg.get('categories'):
        categories = list(cfg['categories'])
    if not categories:
        raise RuntimeError('No review categories discovered')
    overwrite = bool(cfg.get('overwrite', False)) #in case matching was already done
    for index, category in enumerate(categories, 1): #for each category
        rev_path = root/'raw/review_categories'/f'{category}.jsonl'
        meta_path = root/'raw/meta_categories'/f'meta_{category}.jsonl'
        out = directory/f'{category}.parquet'
        report_path = directory/f'{category}.report.json'
        titles_path = directory/f'{category}.titles.csv'
        #check if files exist
        if not rev_path.is_file():
            rev_gz = Path(str(rev_path) + ".gz")
            if rev_gz.is_file():
                rev_path = rev_gz
        if not meta_path.is_file():
            meta_gz = Path(str(meta_path) + ".gz")
            if meta_gz.is_file():
                meta_path = meta_gz
        if not rev_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f'Missing category pair: {rev_path} | {meta_path}')
        if out.exists() and report_path.exists() and not overwrite: #skip if file exists
            LOG.info('[%s/%s] Skipping completed %s', index, len(categories), category)
            continue
        #if the file exists but the report doesn't, in case we can't overwrite, the file should be removed manually
        if out.exists() and not report_path.exists() and not overwrite:
            raise RuntimeError(f'Incomplete category output: {out}. Inspect and remove manually.')
        #prepare temp file
        tmp = directory/f'{category}.parquet.partial'
        if tmp.exists():
            tmp.unlink()  #previous temp file deleted
        LOG.info('[%s/%s] Metadata: %s', index, len(categories), category)
        parent_titles = {}
        #read metadata one row at a time
        #for each product, read its parent asin and check if it exists in the ESCI dataset
        #if id exists retrieve and clean amazon title, then add title to the list associated to that parent
        #we'll later use it in case we can't directly match a review with its asin, so we use parent
        with open_jsonl(meta_path) as source:
            for line in source:
                ob = json.loads(line) 
                parent = norm(ob.get('parent_asin'))
                if parent in ids:
                    name = clean_title(ob.get('title'))
                    if name:
                        parent_titles.setdefault(parent, []).append(name)
       
        scores = {} #dictionary that will contain similarity scores
        title_rows = [] #list that will contain information to save in titles csv
        for parent, names in parent_titles.items(): #for each parent, go through key value pairs
            name = titles.get(parent, '') #retrieve title
            unique = sorted(set(names)) #delete duplicates
            #similarity computation
            similarity = min((float(fuzz.token_set_ratio(name, x)) for x in unique), default=0.0) if name else 0.0
            scores[parent] = similarity
            title_rows.append({'product_id': parent, 'category': category,
                               'title_token_set_ratio': similarity, 'metadata_title_count': len(unique)})
        del parent_titles
        LOG.info('[%s/%s] Reviews: %s', index, len(categories), category)
        counts = Counter()
        writer = None
        batch = []
        try:
            with open_jsonl(rev_path) as source:
                for line in source:
                    counts['scanned'] += 1
                    ob = json.loads(line)
                    #retrieve and normalize asin and parent asin 
                    asin, parent = norm(ob.get('asin')), norm(ob.get('parent_asin'))
                    #direct matching
                    if asin in ids:
                        target, method = asin, 'asin'
                    #indirect matching with rapidfuzz check
                    elif parent in ids:
                        if scores.get(parent, 0.0) < threshold:
                            counts['rejected_parent_title'] += 1
                            continue
                        target, method = parent, 'parent_asin'
                    else:
                        continue

                    #once a match is found, check text is not empty
                    body = str(ob.get('text') or '').strip()
                    if not body:
                        counts['empty_text'] += 1
                        continue
                    #saved record
                    batch.append({'matched_esci_product_id': target, 'asin': asin,
                                  'parent_asin': parent, 'match_type': method,
                                  'title': str(ob.get('title') or ''), 'text': body,
                                  'rating': float(ob.get('rating') or 0),
                                  'user_id': str(ob.get('user_id') or ''),
                                  'timestamp': int(ob.get('timestamp') or 0),
                                  'helpful_vote': int(ob.get('helpful_vote') or 0),
                                  'verified_purchase': bool(ob.get('verified_purchase', False))})
                    counts[method] += 1
                    if len(batch) >= batch_size:
                        if writer is None:
                            writer = pq.ParquetWriter(tmp, SCHEMA, compression='zstd')
                        write_batch(writer, batch)
            if writer is None:
                writer = pq.ParquetWriter(tmp, SCHEMA, compression='zstd')
            if batch:
                write_batch(writer, batch)
        finally:
            if writer is not None:
                writer.close()
        os.replace(tmp, out)
        pd.DataFrame(title_rows, columns=['product_id','category','title_token_set_ratio','metadata_title_count']).to_csv(titles_path, index=False)
        report = {'category': category, 'counts': dict(counts), 'title_threshold': threshold,
                  'input_review': str(rev_path), 'input_metadata': str(meta_path),
                  'output': str(out), 'rows': counts['asin'] + counts['parent_asin']}
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        LOG.info('Completed %s: %s matches', category, report['rows'])
    print('All requested categories processed. Next: python run.py aggregate')

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    main()
