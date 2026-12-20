"""
Regenerate manifest.json with accurate SHA256, file sizes, row/col counts.

P1-01 FIX: The previous manifest was generated before commits 63be014 and 476719f,
so file sizes and hashes were stale. This script regenerates the manifest from
the actual files on disk.
"""

import hashlib
import json
import os
import pandas as pd
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(BASE, 'outputs')
TABLES = os.path.join(OUTPUTS, 'tables')
FIGURES = os.path.join(OUTPUTS, 'figures')


def get_file_type(filename):
    """Determine file type from extension."""
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else 'other'
    type_map = {
        'csv': 'csv',
        'json': 'json',
        'png': 'png',
        'jpg': 'jpg',
        'jpeg': 'jpeg',
        'ipynb': 'ipynb',
        'md': 'md',
        'txt': 'txt',
        'html': 'html',
    }
    return type_map.get(ext, 'other')


def compute_sha256(filepath):
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_csv_dimensions(filepath):
    """Get row and column counts for CSV files."""
    try:
        df = pd.read_csv(filepath)
        return len(df), len(df.columns)
    except Exception:
        return None, None


def collect_files():
    """Collect all files in outputs/ directory."""
    files = []
    for root, dirs, filenames in os.walk(OUTPUTS):
        for fname in filenames:
            if fname == 'manifest.json':
                continue
            full_path = os.path.join(root, fname)
            # Use forward slashes for cross-platform compatibility
            rel_path = os.path.relpath(full_path, OUTPUTS).replace(os.sep, '/')
            files.append((rel_path, full_path))
    files.sort()
    return files


def build_manifest():
    """Build the manifest dictionary."""
    files_info = []
    for rel_path, full_path in collect_files():
        size_bytes = os.path.getsize(full_path)
        sha256 = compute_sha256(full_path)
        file_type = get_file_type(rel_path)

        entry = {
            'filename': rel_path,
            'type': file_type,
            'size_bytes': size_bytes,
            'sha256': sha256,
        }

        if file_type == 'csv':
            n_rows, n_cols = get_csv_dimensions(full_path)
            if n_rows is not None:
                entry['n_rows'] = n_rows
                entry['n_cols'] = n_cols

        files_info.append(entry)

    manifest = {
        'generated_at': datetime.now().isoformat(),
        'script_version': 'phase3-final-acceptance-fixes',
        'source_code_commit_sha': 'unknown',
        'deliverable_commit_sha': 'pending',
        'source_code_commit_sha_note': (
            'Output files were generated across multiple commits '
            '(5f270f4, 63be014, 476719f). Individual file provenance '
            'cannot be accurately reconstructed. Marked as unknown.'
        ),
        'deliverable_commit_sha_note': (
            'Final delivery commit has not yet been created. '
            'Will be updated after commit is made.'
        ),
        'working_tree_has_uncommitted_changes': True,
        'data_source': '/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/',
        'min_frames': 5,
        'min_route_threshold': 30,
        'low_speed_threshold': 0.5,
        'abnormal_dt_threshold': 2.0,
        'n_bootstrap': 1000,
        'equivalence_bound_pct': 0.1,
        'random_seed': 42,
        'files': files_info,
    }
    return manifest


def main():
    manifest = build_manifest()
    manifest_path = os.path.join(OUTPUTS, 'manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f'Generated manifest with {len(manifest["files"])} files')
    for entry in manifest['files']:
        extra = ''
        if 'n_rows' in entry:
            extra = f' ({entry["n_rows"]} rows, {entry["n_cols"]} cols)'
        print(f'  {entry["filename"]:50s} {entry["type"]:6s} '
              f'{entry["size_bytes"]:10d} bytes{extra}')


if __name__ == '__main__':
    main()
