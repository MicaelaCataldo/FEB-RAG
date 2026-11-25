"""Build broad/evaluable ESCI+Amazon Reviews data with DuckDB, out of core.

"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path

import duckdb
import yaml

LOG = logging.getLogger('dataset_builder')

def sqlstr(s):
    return "'" + str(s).replace("'", "''") + "'"

def run():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/dataset.yaml')
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding='utf-8'))
    src = cfg['inputs']
    for key in ['esci_examples', 'esci_products', 'matched_reviews']:
        if not Path(src[key]).is_file():
            raise FileNotFoundError(f"Missing input: {src[key]}")
    if cfg.get('min_parent_title_similarity') is not None or src.get('title_consistency_examples'):
        raise ValueError('Parent-title verification must be done during matching; builder must not redo MAX-per-product filter.')
    if cfg.get('match_policy', 'direct_and_parent') not in ('direct_only','direct_and_parent'):
        raise ValueError('Invalid match_policy')
    if cfg.get('review_sampling_strategy','helpful') not in ('helpful','recent','random'):
        raise ValueError('Invalid sampling strategy')
    max_reviews = cfg.get('max_reviews_per_product',100)
    if max_reviews is not None and int(max_reviews) < 1:
        raise ValueError('max_reviews_per_product must be positive or null')
    out = Path(cfg.get('output_dir','data/processed'))
    broad = out/'broad'; evaluable = out/'evaluable'; temp = out/'_work'
    for d in [out,broad,evaluable,temp]: d.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s')
    #duckDB configuration
    con=duckdb.connect()
    con.execute(f"SET threads={int(cfg.get('execution', {}).get('threads', 4))}")
    con.execute(
        f"SET memory_limit={sqlstr(cfg.get('execution', {}).get('memory_limit', '12GB'))}"
    )
    con.execute('SET preserve_insertion_order=false')
    spill = temp/'duckdb_spill'; spill.mkdir(exist_ok=True)
    con.execute(f'SET temp_directory={sqlstr(str(spill.resolve()))}')
    #function to execute sql query and save results to parquet file
    def copy(query, filepath):
        filepath=Path(filepath)
        partial=filepath.with_name(filepath.name+'.partial')
        partial.unlink(missing_ok=True)
        LOG.info('Writing %s',filepath)
        con.execute(f'COPY ({query}) TO {sqlstr(str(partial.resolve()))} (FORMAT PARQUET, COMPRESSION ZSTD)')
        partial.replace(filepath)
    #function that creates a view reading from a parquet
    def view(name, path):
        con.execute(f'CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({sqlstr(str(Path(path).resolve()))})')
    try:
        e = sqlstr(str(Path(src['esci_examples']).resolve()))
        pr = sqlstr(str(Path(src['esci_products']).resolve()))
        rv = sqlstr(str(Path(src['matched_reviews']).resolve()))
        version='large_version' if cfg.get('esci_version','large')=='large' else 'small_version'
        locale=sqlstr(cfg.get('locale','us').lower())
        #esci view
        con.execute(f"""CREATE VIEW escis AS
          WITH original AS (
            SELECT query_id, query, UPPER(TRIM(product_id)) AS product_id,
                   esci_label, split
            FROM read_parquet({e})
            WHERE lower(product_locale)={locale}
              AND {version}=1
              AND product_id IS NOT NULL
          ),
          preferred_split AS (
            SELECT query_id,
                   CASE
                     WHEN COUNT(*) FILTER (WHERE split='test') > 0
                     THEN 'test'
                     ELSE MIN(split)
                   END AS selected_split
            FROM original
            GROUP BY query_id
          )
          SELECT o.*
          FROM original o
          JOIN preferred_split p
            ON o.query_id=p.query_id
           AND o.split=p.selected_split""")
        con.execute(f"""CREATE VIEW product_source AS SELECT product_id, product_locale,
          product_title, product_description, product_bullet_point, product_brand, product_color
          FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY upper(trim(product_id)) ORDER BY product_title) rn
                FROM read_parquet({pr}) WHERE lower(product_locale)={locale}) WHERE rn=1""")
        conditions=['length(trim(coalesce(text,\'\'))) >= 20']
        if cfg.get('match_policy','direct_and_parent')=='direct_only': conditions.append("match_type = 'asin'")
        if cfg.get('verified_reviews_only',False): conditions.append('coalesce(verified_purchase,false)')
        ordering = cfg.get('review_sampling_strategy','helpful')
        if ordering=='helpful': order='coalesce(helpful_vote,0) DESC, coalesce(timestamp,0) DESC'
        elif ordering=='recent': order='coalesce(timestamp,0) DESC, coalesce(helpful_vote,0) DESC'
        else: order=f'hash(asin, user_id, timestamp, text, {int(cfg.get("random_seed",42))})'
        #Filter first, restrict to ESCI items with matching policy, 
        #deduplicate by product/user/time/text, then cap per product
        con.execute(f"""CREATE VIEW eligible AS SELECT
          upper(trim(matched_esci_product_id)) AS product_id,
          upper(trim(asin)) AS asin, upper(trim(parent_asin)) AS parent_asin,
          match_type, coalesce(title,'') AS title, text,
          try_cast(rating AS DOUBLE) AS rating, coalesce(user_id,'') AS user_id,
          try_cast(timestamp AS BIGINT) AS timestamp,
          coalesce(try_cast(helpful_vote AS BIGINT),0) AS helpful_vote,
          coalesce(verified_purchase,false) AS verified_purchase
          FROM read_parquet({rv})
          WHERE {' AND '.join(conditions)}
          AND upper(trim(matched_esci_product_id)) IN (SELECT DISTINCT product_id FROM escis)""")
        capped = f"""SELECT product_id,asin,parent_asin,match_type,title,text,rating,user_id,timestamp,
                      helpful_vote,verified_purchase
          FROM (SELECT *, row_number() OVER (PARTITION BY product_id
                                             ORDER BY {order}, asin, user_id, text) AS review_rank
                FROM (SELECT * EXCLUDE(dedup_rank) FROM
                  (SELECT *, row_number() OVER (
                        PARTITION BY product_id,user_id,timestamp,text
                        ORDER BY CASE WHEN match_type='asin' THEN 0 ELSE 1 END,
                                 helpful_vote DESC, asin) AS dedup_rank FROM eligible)
                 WHERE dedup_rank=1))
          {f'WHERE review_rank <= {int(max_reviews)}' if max_reviews is not None else ''}"""
        #Build capped review table before the smaller product/qrels transforms
        work_reviews=temp/'reviews_capped.parquet'
        reuse = cfg.get('execution', {}).get(
            'reuse_capped_reviews', False
        )

        if reuse and work_reviews.is_file():
            LOG.info('Riutilizzo intermedio richiesto: %s', work_reviews)
        else:
            copy(capped, work_reviews)
#review stats like: review count, verified review count, verified review count, reviewer count, 
#mean rating, direct asin review count, parent asin review count
        view('reviews_capped', work_reviews)
        con.execute("""CREATE TEMP TABLE review_stats AS SELECT product_id, count(*) AS review_count,
          count(*) FILTER (WHERE verified_purchase) AS verified_review_count,
          count(DISTINCT user_id) AS reviewer_count, avg(rating) AS mean_rating,
          count(*) FILTER (WHERE match_type='asin') AS direct_asin_review_count,
          count(*) FILTER (WHERE match_type='parent_asin') AS parent_asin_review_count
          FROM reviews_capped GROUP BY product_id""")
        #query to join products and reviews 
        con.execute("""CREATE TEMP TABLE joined_products AS SELECT p.*, s.* EXCLUDE(product_id),
          CASE WHEN s.direct_asin_review_count>0 AND s.parent_asin_review_count>0 THEN 'mixed'
               WHEN s.direct_asin_review_count>0 THEN 'direct' ELSE 'parent' END AS match_quality
          FROM product_source p JOIN review_stats s ON upper(trim(p.product_id))=s.product_id""")
        #label analysis
        con.execute(f"""CREATE TEMP TABLE labels AS SELECT e.*, s.* EXCLUDE(product_id),
          (e.esci_label IN ({','.join(map(sqlstr,cfg['filters']['positive_labels']))})) AS is_positive,
          (e.esci_label IN ({','.join(map(sqlstr,cfg['filters']['negative_labels']))})) AS is_negative,
          (e.esci_label='E') AS is_exact
          FROM escis e JOIN review_stats s ON e.product_id=s.product_id
          JOIN joined_products p ON e.product_id=upper(trim(p.product_id))""")
        #query stats: candidate count, positive count, negative count, exact count, label counts, total review count
        con.execute("""CREATE TEMP TABLE query_stats AS SELECT query_id, query, split,
          count(DISTINCT product_id) AS candidate_count,
          sum(is_positive::INTEGER) AS positive_count,
          sum(is_negative::INTEGER) AS negative_count,
          sum(is_exact::INTEGER) AS exact_count,
          count(*) FILTER (WHERE esci_label='E') AS exact_label_count,
          count(*) FILTER (WHERE esci_label='S') AS substitute_label_count,
          count(*) FILTER (WHERE esci_label='C') AS complement_label_count,
          count(*) FILTER (WHERE esci_label='I') AS irrelevant_label_count,
          sum(review_count) AS total_review_count
          FROM labels GROUP BY query_id, query, split""")
        #selection of "evaluable" queries
        f=cfg['filters']
        constraint=f"candidate_count >= {int(f['min_candidates_per_query'])} AND positive_count >= {int(f['min_positive_per_query'])} AND negative_count >= {int(f['min_negative_per_query'])}"
        if f.get('require_exact_item',True): constraint+=' AND exact_count >= 1'
        #find evaluable queries
        con.execute(f'CREATE VIEW query_flags AS SELECT *, ({constraint}) AS is_evaluable FROM query_stats')
        #find evaluable queries ids
        con.execute('CREATE VIEW eval_ids AS SELECT DISTINCT query_id, split FROM query_flags WHERE is_evaluable')
        #Broad subset contains only products linked to both qrels and review evidence
        #select broad products and broad reviews
        con.execute('CREATE VIEW broad_products AS SELECT * FROM joined_products WHERE upper(trim(product_id)) IN (SELECT DISTINCT product_id FROM labels)')
        con.execute('CREATE VIEW broad_reviews AS SELECT * FROM reviews_capped WHERE product_id IN (SELECT DISTINCT product_id FROM labels)')
        #select query-product pairs 
        con.execute('CREATE VIEW eval_labels AS SELECT l.* FROM labels l JOIN eval_ids e ON l.query_id=e.query_id AND l.split=e.split')
        #select evaluable products 
        con.execute('CREATE VIEW eval_products AS SELECT * FROM broad_products WHERE upper(trim(product_id)) IN (SELECT DISTINCT product_id FROM eval_labels)')
        #select evaluable reviews
        con.execute('CREATE VIEW eval_reviews AS SELECT * FROM broad_reviews WHERE product_id IN (SELECT DISTINCT product_id FROM eval_labels)')
        
        for d, mappings in ((broad,{'products':'broad_products','reviews':'broad_reviews','query_product_labels':'labels','queries':'query_flags'}),
                            (evaluable,{'products':'eval_products','reviews':'eval_reviews','query_product_labels':'eval_labels','queries':'query_flags'})):
            #returns all the data for the given dataset (broad or evaluable) and saves it to parquet files
            for name,v in mappings.items():
                q=f'SELECT * FROM {v}'
                if d==evaluable and name=='queries':q+=' WHERE is_evaluable'
                copy(q,d/f'{name}.parquet')
        report={}
        #report creation: counts of queries, products, reviews, and query-product labels for both broad and evaluable datasets
        for name,d in [('broad',broad),('evaluable',evaluable)]:
            data={}
            for tab in ['queries','query_product_labels','products','reviews']:
                data[tab]=con.execute('SELECT COUNT(*) FROM read_parquet(?)',[str((d/f'{tab}.parquet').resolve())]).fetchone()[0]
            report[name]=data
        (out/'dataset_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        LOG.info('Completato: %s',report)
    finally:
        con.close()

if __name__=='__main__':run()
