"""Incremental Amazon Reviews 2023 downloader + FEB-RAG matcher

Examples:
  python src/process_amazon_categories.py Magazine_Subscriptions
  python src/process_amazon_categories.py All_Beauty --cleanup
  python src/process_amazon_categories.py All_Beauty Appliances --cleanup

Only deletes downloaded source files if a valid matched Parquet AND a verified
backup exist. Does not modify the original matching.yaml or matching logic
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.parquet as pq
import yaml

#dataset url 
BASE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
MIN_ROWS_SCANNED = 1

#compute digital print of a file in order to check if it's the same of another file
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f: #reading in binary mode
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

#used to monitor disk usage
def free_gb(directory: Path) -> float:
    return shutil.disk_usage(directory).free / (1024**3)

#check if there's enough space
def require_free(directory: Path, min_free_gb: float) -> None:
    available = free_gb(directory)
    if available < min_free_gb:
        raise RuntimeError(f"Insufficient disk space in {directory}: {available:.1f} GiB free (< {min_free_gb:g} GiB required)")

#download Amazon Reviews Files and compress in GZIP, then verify the download is correct
def stream_jsonl_as_gzip(url: str, destination: Path, min_free_gb: float) -> None:
    """Fetch remote .jsonl into a locally gzip-compressed file atomically."""
    if destination.exists():
        print(f"Already Downloaded: {destination}", flush=True)
        return
    #check for past incomplete downloads 
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + '.partial')
    if part.exists():
        raise RuntimeError(f"A previous download was found: {part}. Check and remove manually.")
    require_free(destination.parent, min_free_gb)
    #print name of the file we are downloading
    print(f"Download: {destination.name}", flush=True)
    #makes an HTTP request
    request = Request(url, headers={'User-Agent': 'FEB-RAG-Research/1.0'})
    try:
        #connection opening
        with urlopen(request, timeout=120) as response, part.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', compresslevel=6) as gz:
            #HTTP response
            status = getattr(response, 'status', 200)
            if status != 200:
                raise RuntimeError(f"HTTP {status}: {url}")
            while True:
                #download blocks of file until eof
                block = response.read(1024 * 1024)
                if not block:
                    break
                gz.write(block)
                if free_gb(destination.parent) < min_free_gb:
                    raise RuntimeError('Minimum threshold of space reached during the download')
        #Read full stream to check gzip CRC and JSONL form
        #matcher also parses every JSON line.
        count = 0
        with gzip.open(part, 'rt', encoding='utf-8') as file: #open compressed file
            for line in file:
                if not line.strip():
                    continue
                json.loads(line)
                count += 1 #increment for each line in the file 
        if count == 0:
            raise ValueError(f"Remote file is empty: {url}")
        part.replace(destination)
        print(f"Downloaded and verified: {count:,} record; {destination.stat().st_size / (1024**2):.1f} MiB", flush=True)
    except Exception:
        print(f"Unfinished download kept in {part} for diagnostic. Do not cleanup", file=sys.stderr)
        raise

#verify matching of an amazon category is correct
def verify_category(category: str, matching_dir: Path) -> tuple[Path, list[Path], int]:
    #paths
    base = matching_dir / category
    parquet = base.with_suffix('.parquet')
    report = matching_dir / f'{category}.report.json'
    titles = matching_dir / f'{category}.titles.csv'
    #verify files exist
    if not all(p.is_file() for p in (parquet, report, titles)):
        raise RuntimeError(f"Incomplete results for {category}")
    #Read the JSON report and convert it into a Python dictionary
    obj = json.loads(report.read_text(encoding='utf-8'))
    expected = int(obj['rows'])
    actual = pq.ParquetFile(parquet).metadata.num_rows
    if actual != expected:
        raise RuntimeError(f"Count is different for {category}: report={expected}, parquet={actual}")
    if int(obj.get('counts', {}).get('scanned', 0)) < MIN_ROWS_SCANNED:
        raise RuntimeError(f"No valid scan for {category}")
    if int(obj.get('counts', {}).get('asin', 0)) + int(obj.get('counts', {}).get('parent_asin', 0)) != expected:
        raise RuntimeError(f"ASIN Counts do not match report {category}")
    return parquet, [parquet, report, titles], actual

#save matching results to backup directory and check sha256 
def verified_backup(files: list[Path], backup_dir: Path, min_free_gb: float) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    for source in files:
        target = backup_dir / source.name
        if target.is_file() and sha256_file(target) == sha256_file(source):
            print(f"Backup already verified: {target.name}")
            continue
        require_free(backup_dir, min_free_gb)
        partial = target.with_name(target.name + '.partial')
        if partial.exists():
            raise RuntimeError(f"Partial Backup already exists: {partial}")
        shutil.copy2(source, partial)
        if sha256_file(partial) != sha256_file(source):
            raise RuntimeError(f"SHA-256 copy verification failed:{source}")
        partial.replace(target)
        if sha256_file(target) != sha256_file(source):
            raise RuntimeError(f"Final backup SHA-256 verification failed:  {source}")
        print(f"Backup verified: {target}")

#update inventory file to keep track of amazon categories whose matching was completed and validated 
def record_inventory(matching_dir: Path, inventory: Path) -> None:
    """For matching_aggregate.py, list validated categories even if raw files were deleted."""
    names = []
    for report in sorted(matching_dir.glob('*.report.json')):
        category = report.name.removesuffix('.report.json')
        try:
            #uses verified category to check whether all needed files are present
            verify_category(category, matching_dir)
        except Exception:
            continue
        names.append(category)
    #directory where we save inventory
    inventory.parent.mkdir(parents=True, exist_ok=True)
    tmp = inventory.with_name(inventory.name + '.partial')
    tmp.write_text(''.join(f'raw/review_categories/{category}.jsonl\n' for category in names), encoding='utf-8')
    tmp.replace(inventory)
    print(f"Inventory updated: {len(names)}  valid categories -> {inventory}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('categories', nargs='+', help='Exact names of Amazon Categories (es. All_Beauty)')
    parser.add_argument('--cleanup', action='store_true', help='Only deletes  JSONL.GZ after backup is verified')
    parser.add_argument('--min-free-gb', type=float, default=25, help='Minimum free space needed by filesystem (default: 25 GiB)')
    parser.add_argument('--backup-dir', type=Path, default=Path('outputs/backups/matching'))
    parser.add_argument('--config', type=Path, default=Path('configs/matching.yaml')) #configuration file
    args = parser.parse_args()
    root = Path.cwd()
    script = root / 'src/phase_a/dataset_preparation/02_review_matching.py'
    if not script.is_file():
        parser.error('Run the script from the project root directory.')
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if cfg.get('overwrite', False):
        parser.error('matching.yaml must have overwrite: false')
    amazon_root = root / cfg['amazon_root']
    output_dir = root / cfg.get('category_output_dir', 'data/interim/matching')
    inventory = root / cfg.get('inventory', 'data/interim/amazon_file_inventory.txt')
    (amazon_root / 'raw/review_categories').mkdir(parents=True, exist_ok=True)
    (amazon_root / 'raw/meta_categories').mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    args.backup_dir.mkdir(parents=True, exist_ok=True)

    for category in args.categories:
        #check category name is valid
        if not category or any(x in category for x in ('/', '\\', '..')):
            parser.error(f'Category name is not valid: {category}')
        print(f"\n{'='*60}\nCATEGORY: {category}\n{'='*60}", flush=True)
        reviews = amazon_root / 'raw/review_categories' / f'{category}.jsonl.gz'
        metadata = amazon_root / 'raw/meta_categories' / f'meta_{category}.jsonl.gz'
        #Check completed outputs before checking downloaded sources: critical for resume
        try:
            _, files, rows = verify_category(category, output_dir)
            print(f"Already completed: {category}, {rows:,} match. download and matching are skipped")
        except RuntimeError as error:
            expected_existing = [output_dir/f'{category}.parquet', output_dir/f'{category}.report.json', output_dir/f'{category}.titles.csv']
            if any(p.exists() for p in expected_existing):
                raise RuntimeError(f"Partial output corrupted ({error}). Manual intervention is required") from error
            url_review = f'{BASE_URL}/review_categories/{category}.jsonl?download=true'
            url_meta = f'{BASE_URL}/meta_categories/meta_{category}.jsonl?download=true'
            stream_jsonl_as_gzip(url_review, reviews, args.min_free_gb)
            stream_jsonl_as_gzip(url_meta, metadata, args.min_free_gb)
            temp_cfg = root / 'configs' / f'matching_auto_{category}.yaml'
            local_cfg = dict(cfg)
            local_cfg['categories'] = [category]
            local_cfg['overwrite'] = False
            temp_cfg.write_text(yaml.safe_dump(local_cfg, sort_keys=False), encoding='utf-8')
            print('Matcher execution...', flush=True)
            subprocess.run([sys.executable, str(script), '--config', str(temp_cfg)], check=True)
            _, files, rows = verify_category(category, output_dir)
            print(f"Matching verified: {rows:,} righe", flush=True)
        verified_backup(files, args.backup_dir, args.min_free_gb)
        record_inventory(output_dir, inventory)
        if args.cleanup:
            for source in (reviews, metadata):
                if source.exists():
                    source.unlink()
                    print(f"Input removed after verification: {source}")
        else:
            print('Input saved (use --cleanup after backup verification backup to remove).')
        print(f"Free space: project {free_gb(root):.1f} GiB, backup {free_gb(args.backup_dir):.1f} GiB", flush=True)
    print('\nDONE: all requested categories have been processed and backed up.')

if __name__ == '__main__':
    main()


