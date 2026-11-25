"""Merge completed per-category Parquet files and deduplicate with DuckDB.

"""
import argparse
import json
from pathlib import Path
import duckdb
import yaml

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/matching.yaml')
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    #find matching results 
    directory = Path(cfg.get('category_output_dir', 'data/interim/matching'))
    inventory = Path(cfg.get('inventory', 'data/interim/amazon_file_inventory.txt'))
    categories = cfg.get('categories')
    #if categories are not specified in configuration files, look for them in the inventory
    if not categories:
        categories = sorted({Path(line).stem for line in inventory.read_text().splitlines()
                             if line.startswith('raw/review_categories/') and line.endswith('.jsonl')})
    
    #check that each category has both a Parquet file and a matching report. if not, raise error
    missing = [cat for cat in categories if not (directory/f'{cat}.parquet').exists()
               or not (directory/f'{cat}.report.json').exists()]
    if missing:
        raise RuntimeError(f'Missing {len(missing)} completed categories: {missing}')
    #prepare files to aggregate
    files = [str((directory/f'{cat}.parquet').resolve()) for cat in categories]
    out = Path(cfg.get('aggregated_output', 'data/interim/matched_reviews.parquet'))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not cfg.get('overwrite_aggregate', False):
        raise FileExistsError(f'{out} exists; set overwrite_aggregate: true only when ready')
    tmp = out.with_name(out.name + '.partial')
    if tmp.exists():
        tmp.unlink()
    con = duckdb.connect()
    con.execute("SET memory_limit = '12GB'")
    con.execute("SET threads = 4")
    tmpdir = out.parent/'duckdb_temp'
    tmpdir.mkdir(exist_ok=True)
    con.execute("SET temp_directory = '" + str(tmpdir.resolve()).replace("'", "''") + "'")
    con.from_parquet(files).create_view('source_reviews')
    #use SQL row_number to prefer a direct ASIN match when the same review is
    #duplicated across files. Dedup keys mirror builder semantics
    sql = """
    COPY (
      SELECT matched_esci_product_id, asin, parent_asin, match_type, title,
             text, rating, user_id, timestamp, helpful_vote, verified_purchase
      FROM (
        SELECT *, ROW_NUMBER() OVER (
          PARTITION BY matched_esci_product_id, user_id, timestamp, text
          ORDER BY CASE WHEN match_type='asin' THEN 0 ELSE 1 END,
                   helpful_vote DESC, asin
        ) AS rn
        FROM source_reviews
      ) x
      WHERE rn=1
    ) TO '__OUTPUT__' (FORMAT PARQUET, COMPRESSION ZSTD)
    """
    try:
        con.execute(sql.replace('__OUTPUT__', str(tmp.resolve()).replace("'", "''")))
        n = con.execute('SELECT COUNT(*) FROM read_parquet(?)', [str(tmp.resolve())]).fetchone()[0]
    finally:
        con.close()
    tmp.replace(out)
    report = {'categories': categories, 'category_count': len(categories),
              'deduplicated_review_rows': n, 'matched_reviews': str(out)}
    (out.parent/'matching_aggregate_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
