"""
Validate the Broad and Evaluable datasets before running experiments.

The validation checks ensure that:
- Products, queries, and reviews contain no duplicates.
- Every review references an existing product.
- Every query-product pair references valid queries and products.
- Review ratings are between 1 and 5.
- ASIN and parent ASIN identifiers are consistent.
- Evaluable queries satisfy the required evaluation criteria.
- Product and review counts are consistent across the datasets.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import duckdb
import yaml

LOG = logging.getLogger('dataset_validator')


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser(description='Validazione out-of-core dataset FEB-RAG')
    parser.add_argument('--config', default='configs/validation.yaml')
    args = parser.parse_args()
    #read yaml config file and set up logging and duckdb connection
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    out = Path(cfg.get('output_dir', 'data/processed/validation'))
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out/'validation.log', encoding='utf-8')], force=True)
    report_file = Path(cfg['inputs']['dataset_report'])
    report = json.loads(report_file.read_text(encoding='utf-8'))
    conn = duckdb.connect()
    conn.execute('SET threads=4')
    conn.execute("SET memory_limit='12GB'")
    conn.execute('SET preserve_insertion_order=false')
    spill = out/'duckdb_spill'
    spill.mkdir(exist_ok=True)
    conn.execute(f'SET temp_directory={quote(str(spill.resolve()))}')
    results = {}
    all_failures = []

#used to run a SQL query and return the first column of the first row, useful when we execute a count query
    def scalar(sql):
        return conn.execute(sql).fetchone()[0]
#used to add a check result to the list of checks, and log a warning if the check failed
    def add(checks, name, passed, **details):
        item = {'check':name, 'passed':bool(passed), 'details':details}
        checks.append(item)
        if not passed:
            LOG.warning('FALLITO | %s | %s',name, details)

    try:#validation operations for both broad and evaluable datasets
        for name in ('broad','evaluable'):
            LOG.info('Validazione %s...',name)
            base = Path(cfg['inputs'][name+'_dir'])
            tables = {k:base/(k+'.parquet') for k in ('products','reviews','query_product_labels','queries')}
            #check existance of all files 
            missing = [str(x) for x in tables.values() if not x.is_file()]
            if missing:
                raise FileNotFoundError('File mancanti: '+', '.join(missing))
            #creates a view for each table in the DuckDB connection, allowing us to query the parquet files as if they were tables in a database
            for alias, path in [('p',tables['products']),('r',tables['reviews']),('l',tables['query_product_labels']),('q',tables['queries'])]:
                conn.execute(f'CREATE OR REPLACE VIEW {alias} AS SELECT * FROM read_parquet({quote(str(path.resolve()))})')
            checks=[]
            required = {
                'p':{'product_id','product_title','review_count','reviewer_count','match_quality'},
                'r':{'product_id','asin','parent_asin','user_id','rating','text','timestamp','verified_purchase','match_type','helpful_vote'},
                'l':{'query_id','query','product_id','esci_label','split','review_count'},
                'q':{'query_id','query','split','candidate_count'},
            }
            for alias, columns in required.items():
                actual = {x[0] for x in conn.execute(f'DESCRIBE SELECT * FROM {alias}').fetchall()}
                missing_columns = sorted(columns-actual)
                add(checks,'required_columns_'+alias,not missing_columns,missing_columns=missing_columns)
                #if a required column is missing, we skip the rest of the checks for this dataset and log an error
            if any(not x['passed'] for x in checks):
                LOG.error('Missing mandatory columns in %s. Related checks failed.',name)
                results[name]={'counts':{},'checks':checks}
                all_failures += [x for x in checks if not x['passed']]
                continue
#comparison of counts of queries, products, reviews, and query-product labels with the expected counts from the dataset report
            counts={
                'queries':int(scalar('SELECT COUNT(*) FROM q')),
                'query_product_labels':int(scalar('SELECT COUNT(*) FROM l')),
                'products':int(scalar('SELECT COUNT(*) FROM p')),
                'reviews':int(scalar('SELECT COUNT(*) FROM r')),
            }
            expected = report.get(name, report.get(name+'_dataset', {}))
            diff={k:{'expected':expected.get(k),'actual':v} for k,v in counts.items() if expected.get(k)!=v}
            add(checks,'counts_match_dataset_report',not diff,differences=diff)
            LOG.info('%s | Conteggi: %s',name,counts)

# Dataset integrity and consistency checks:
#
# - unique_products: Ensure that product IDs are unique.
# - unique_queries: Ensure that query IDs are unique.
# - unique_query_product_pairs: Check for duplicate query-product pairs.
# - reviews_reference_products: Ensure that every review references an existing product.
# - query_pairs_reference_products: Ensure that every query-product pair references an existing product.
# - query_pairs_reference_queries: Ensure that every query-product pair references an existing query.
# - no_duplicate_reviews: Check for duplicate reviews based on product ID, user ID, timestamp, and text.
# - no_empty_reviews: Ensure that reviews contain non-empty text.
# - ratings_between_1_and_5: Verify that review ratings are between 1 and 5.
# - direct_asin_consistent: Ensure that direct matches have matching product IDs and ASINs.
# - parent_asin_consistent: Ensure that parent matches have matching product IDs and parent ASINs.
# - match_type_allowed: Verify that matching methods are valid (asin or parent_asin).
# - candidate_counts_correct: Verify that candidate counts match the actual query-product pairs.
# - no_pair_split_leakage: Ensure that query-product pairs do not appear in multiple splits.
# - no_query_split_leakage: Ensure that queries do not appear in multiple splits.
# - query_split_matches_labels: Verify that query splits match their associated labels.
# - product_review_counts_correct: Verify that review counts per product are consistent.
# - product_reviewer_counts_correct: Verify that distinct reviewer counts per product are consistent.
# - query_pair_review_counts_correct: Verify that review counts in query-product pairs match product statistics.
#
# Each SQL query returns the number of detected violations.
# A check passes when the number of violations is zero, unless a tolerance is configured.

            checks_sql={
                'unique_products':'SELECT COUNT(*)-COUNT(DISTINCT product_id) FROM p',
                'unique_queries':'SELECT COUNT(*)-COUNT(DISTINCT query_id) FROM q',
                'unique_query_product_pairs':'''SELECT COUNT(*) FROM
                    (SELECT query_id,product_id FROM l GROUP BY 1,2 HAVING COUNT(*)>1)''',
                'reviews_reference_products':'SELECT COUNT(*) FROM (SELECT DISTINCT product_id FROM r EXCEPT SELECT product_id FROM p)',
                'query_pairs_reference_products':'SELECT COUNT(*) FROM (SELECT DISTINCT product_id FROM l EXCEPT SELECT product_id FROM p)',
                'query_pairs_reference_queries':'SELECT COUNT(*) FROM (SELECT DISTINCT query_id FROM l EXCEPT SELECT query_id FROM q)',
                'no_duplicate_reviews':'''SELECT COUNT(*) FROM
                    (SELECT product_id,user_id,timestamp,text FROM r GROUP BY 1,2,3,4 HAVING COUNT(*)>1)''',
                'no_empty_reviews':"SELECT COUNT(*) FROM r WHERE text IS NULL OR length(trim(text))=0",
                'ratings_between_1_and_5':'SELECT COUNT(*) FROM r WHERE try_cast(rating AS DOUBLE) NOT BETWEEN 1 AND 5 OR rating IS NULL',
                'direct_asin_consistent':"SELECT COUNT(*) FROM r WHERE match_type='asin' AND product_id IS DISTINCT FROM asin",
                'parent_asin_consistent':"SELECT COUNT(*) FROM r WHERE match_type='parent_asin' AND product_id IS DISTINCT FROM parent_asin",
                'match_type_allowed':"SELECT COUNT(*) FROM r WHERE match_type NOT IN ('asin','parent_asin') OR match_type IS NULL",
                'candidate_counts_correct':'''SELECT COUNT(*) FROM q LEFT JOIN
                    (SELECT query_id,COUNT(DISTINCT product_id) AS n FROM l GROUP BY 1) x USING(query_id)
                    WHERE q.candidate_count IS DISTINCT FROM x.n''',
                'no_pair_split_leakage':'''SELECT COUNT(*) FROM
                    (SELECT query_id,product_id FROM l GROUP BY 1,2 HAVING COUNT(DISTINCT split)>1)''',
                'no_query_split_leakage':'''SELECT COUNT(*) FROM
                    (SELECT query_id FROM l GROUP BY 1 HAVING COUNT(DISTINCT split)>1)''',
                'query_split_matches_labels':'''SELECT COUNT(*) FROM q
                    LEFT JOIN (SELECT query_id,MIN(split) AS sp FROM l GROUP BY 1) x USING(query_id)
                    WHERE q.split IS DISTINCT FROM x.sp''',
                'product_review_counts_correct':'''SELECT COUNT(*) FROM p LEFT JOIN
                    (SELECT product_id,COUNT(*) AS n FROM r GROUP BY 1) x USING(product_id)
                    WHERE p.review_count IS DISTINCT FROM x.n''',
                'product_reviewer_counts_correct':'''SELECT COUNT(*) FROM p LEFT JOIN
                    (SELECT product_id,COUNT(DISTINCT user_id) AS n FROM r GROUP BY 1) x USING(product_id)
                    WHERE p.reviewer_count IS DISTINCT FROM x.n''',
                'query_pair_review_counts_correct':'''SELECT COUNT(*) FROM l JOIN p USING(product_id)
                    WHERE l.review_count IS DISTINCT FROM p.review_count''',
            }
            #check review text length and match quality against allowed values, with configurable thresholds
            min_chars=int(cfg['text_checks'].get('min_review_chars',10))
            checks_sql['review_min_length']=f'SELECT COUNT(*) FROM r WHERE text IS NULL OR length(trim(text))<{min_chars}'
            allowed=cfg['match_checks'].get('allowed_match_quality',['direct','parent','mixed'])
            checks_sql['match_quality_allowed']=f"SELECT COUNT(*) FROM p WHERE match_quality NOT IN ({','.join(map(quote,allowed))}) OR match_quality IS NULL"
            checks_sql['products_review_cap']='SELECT COUNT(*) FROM p WHERE review_count>100'
            #specific checks for broad and evaluable datasets, including evaluable rules for positive and negative labels, and requirements for exact matches
            if name=='broad':
                checks_sql['all_products_have_reviews']='SELECT COUNT(*) FROM p WHERE review_count<1 OR review_count IS NULL'
                checks_sql['all_pairs_have_reviews']='SELECT COUNT(*) FROM l WHERE review_count<1 OR review_count IS NULL'
            else:
                rules=cfg['evaluable_rules']
                pos=','.join(map(quote,rules.get('positive_labels',['E','S'])))
                neg=','.join(map(quote,rules.get('negative_labels',['I'])))
                exact=' AND SUM(CASE WHEN esci_label=\'E\' THEN 1 ELSE 0 END)>=1' if rules.get('require_exact',True) else ''
                checks_sql['evaluable_rules_respected']=f'''SELECT COUNT(*) FROM
                    (SELECT query_id FROM l GROUP BY query_id HAVING NOT (
                      COUNT(DISTINCT product_id)>={int(rules.get('min_candidates_per_query',5))}
                      AND SUM(CASE WHEN esci_label IN ({pos}) THEN 1 ELSE 0 END)>=1
                      AND SUM(CASE WHEN esci_label IN ({neg}) THEN 1 ELSE 0 END)>=1{exact}))'''
            #for every check, execute the SQL query and log the result, including any violations 
            for key, sql in checks_sql.items():
                LOG.info('%s | Controllo %s...',name,key)
                violations=int(scalar(sql))
                if key=='no_empty_reviews':
                    rate=violations/max(counts['reviews'],1)
                    limit=float(cfg['text_checks'].get('max_empty_review_rate',0))
                    add(checks,key,rate<=limit,violations=violations,rate=rate,max_rate=limit)
                else:
                    add(checks,key,violations==0,violations=violations)
            parent_rate=float(scalar("SELECT COUNT(*) FILTER (WHERE match_quality='parent')*1.0/NULLIF(COUNT(*),0) FROM p") or 0)
            parent_limit=float(cfg['match_checks'].get('max_parent_only_rate',1.0))
            add(checks,'parent_only_rate',parent_rate<=parent_limit,rate=parent_rate,max_rate=parent_limit)

#save results for this dataset, including counts, checks, and any failures, and log a summary of the validation process
            results[name]={'counts':counts,'checks':checks,'parent_only_rate':parent_rate}
            all_failures += [x for x in checks if not x['passed']]
            LOG.info('%s | Controlli eseguiti: %d; falliti: %d',name,len(checks),sum(not x['passed'] for x in checks))

        #create a validation report in JSON format, including total checks, passed checks, 
        #failed checks, and overall dataset validity, and save it to the output directory
        payload={'summary':{'total_checks':sum(len(x['checks']) for x in results.values()),
                            'passed_checks':sum(len(x['checks']) for x in results.values())-len(all_failures),
                            'failed_checks':len(all_failures),'dataset_valid':not all_failures},**results}
        (out/'validation_report.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')

        #create a CSV file with the results of each validation check, including the dataset version, check name, 
        #pass/fail status, and details, and save it to the output directory
        import csv
        with (out/'validation_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['version','check','passed','details'])
            for version,item in results.items():
                for c in item['checks']:
                    writer.writerow([version,c['check'],c['passed'],json.dumps(c['details'],ensure_ascii=False)])
        if all_failures:
            LOG.warning('Validazione completata con %d controlli falliti.',len(all_failures))
            sys.exit(1)
        LOG.info('Validazione completata: tutti i controlli superati.')
    finally:
        conn.close()


if __name__=='__main__':
    main()
