"""Shared Phase B helpers for evidence-based LTR preparation.

"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

#function used to check if the review knowledge base is complete
def complete_kb(path: str) -> None:
    """Reject a Review KB whose manifest does not report completed indexing."""
    manifest = json.loads((Path(path) / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete' or manifest.get('source_rows') != manifest.get('total_source_rows'):
        raise RuntimeError('La Review KB non è completa; non usarla per inferenza finale')

#function to generate a stable, filename-safe identifier from a query ID
def safe_file_id(query_id: str) -> str:
    """Build a stable, filename-safe identifier from a query ID."""
    digest = hashlib.sha256(query_id.encode('utf-8')).hexdigest()[:16]
    return 'query_' + digest + '.json'

#function to write JSON data to a file atomically
def atomic_json(path: Path, data: dict) -> None:
    """Write JSON via a temporary file and atomically replace the destination."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)
