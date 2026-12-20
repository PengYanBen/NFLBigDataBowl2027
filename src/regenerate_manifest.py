"""
Regenerate manifest.json with accurate SHA256, file sizes, row/col counts.

P1-01 FIX (round 2): Fixes three metadata issues:
1. working_tree_has_uncommitted_changes is now dynamically detected via git,
   not hardcoded.
2. deliverable_commit_sha no longer uses 'pending' — instead uses
   'not_applicable_self_referential' with a clear note explaining why the
   final commit SHA cannot be embedded in the manifest it belongs to
   (self-reference paradox). The actual delivery commit SHA is recorded in
   the release metadata / delivery report, not in this file.
3. manifest_excluded_from_hash_list field explicitly documents that
   manifest.json is excluded from the SHA256 file list and why.

P1-01 FIX (round 1): The previous manifest was generated before commits
63be014 and 476719f, so file sizes and hashes were stale. This script
regenerates the manifest from the actual files on disk.
"""

import hashlib
import json
import os
import subprocess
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


def detect_working_tree_status():
    """Dynamically detect if the git working tree has uncommitted changes.

    Returns:
        True  — working tree has uncommitted changes (dirty)
        False — working tree is clean
        None  — git unavailable, not a git repo, or status cannot be determined
    """
    try:
        result = subprocess.run(
            ['git', 'status', '--porcelain'],
            capture_output=True, text=True, cwd=BASE
        )
        # Only trust stdout when the command succeeded
        if result.returncode != 0:
            return None
        # If git status --porcelain produces any output, there are uncommitted changes
        return len(result.stdout.strip()) > 0
    except Exception:
        # If git is not available or not a git repo, return None to indicate unknown
        return None


def get_current_commit_sha():
    """Get the current HEAD commit SHA.

    Returns:
        SHA string — when git succeeds and output is a valid 40-char hex SHA
        'unknown'  — when git fails, output is empty, or any exception occurs
    """
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            capture_output=True, text=True, cwd=BASE
        )
        if result.returncode != 0:
            return 'unknown'
        sha = result.stdout.strip()
        # A valid git SHA is 40 hex characters (or at least 7 for short form)
        if not sha or len(sha) < 7:
            return 'unknown'
        # Verify it's hexadecimal
        int(sha[:7], 16)
        return sha
    except Exception:
        return 'unknown'


def collect_files():
    """Collect all files in outputs/ directory, excluding manifest.json itself."""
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
        'source_code_commit_sha_note': (
            'Output files were generated across multiple commits '
            '(5f270f4, 63be014, 476719f). Individual file provenance '
            'cannot be accurately reconstructed. Marked as unknown.'
        ),
        'deliverable_commit_sha': 'not_applicable_self_referential',
        'deliverable_commit_sha_note': (
            'The final delivery commit SHA cannot be embedded in this '
            'manifest because doing so would create a self-reference '
            'paradox: the commit SHA depends on the manifest content, '
            'but the manifest content would need to include the commit SHA. '
            'The actual delivery commit SHA is recorded in the release '
            'metadata / delivery report (e.g., reports/delivery_metadata.json), '
            'not in this file. At generation time, the current HEAD was '
            f'{get_current_commit_sha()[:12]}.'
        ),
        'manifest_excluded_from_hash_list': True,
        'manifest_excluded_from_hash_list_note': (
            'manifest.json is excluded from the files[] SHA256 list because '
            'including it would create a self-referential hash: the manifest '
            'would need to contain its own hash, which changes every time the '
            'hash is computed. All other files under outputs/ are included.'
        ),
        'working_tree_has_uncommitted_changes': detect_working_tree_status(),
        'working_tree_status_note': (
            'Dynamically detected at generation time via "git status --porcelain". '
            'True means uncommitted changes exist; False means clean working tree; '
            'null means git is unavailable or not a git repository.'
        ),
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
