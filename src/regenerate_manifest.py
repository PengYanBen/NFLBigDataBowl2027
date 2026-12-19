"""
P1-04 FIX: Regenerate Manifest with correct file types, paths, and SHA256.

Fixes:
1. File type detection by extension (csv, json, png, ipynb, md, etc.)
2. Cross-platform path separators (use forward slashes)
3. Record actual code SHA (not fabricated)
4. Distinguish source_code_commit_sha and deliverable_commit_sha
5. Recompute SHA256, file size, and row/col info for all files
6. Report any mismatches
"""

import json
import os
import hashlib
import subprocess
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'outputs')
TABLES = os.path.join(OUT, 'tables')
FIGURES = os.path.join(OUT, 'figures')


def detect_file_type(filename):
    """Correctly detect file type by extension."""
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else 'other'
    type_map = {
        'csv': 'csv', 'json': 'json', 'png': 'png',
        'ipynb': 'ipynb', 'md': 'md', 'txt': 'txt',
        'py': 'py', 'js': 'js', 'html': 'html',
    }
    return type_map.get(ext, 'other')


def get_git_commit():
    """Get current git commit SHA."""
    try:
        result = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL,
            cwd=BASE
        ).decode().strip()
        return result
    except Exception:
        return 'unknown'


def compute_sha256(filepath):
    """Compute SHA256 hash of a file."""
    with open(filepath, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def get_file_info(filepath, rel_path):
    """Get complete file info including type, size, SHA256, and row/col for CSVs."""
    fname = os.path.basename(filepath)
    ftype = detect_file_type(fname)
    fsize = os.path.getsize(filepath)
    sha = compute_sha256(filepath)

    info = {
        'filename': rel_path.replace(os.sep, '/'),
        'type': ftype,
        'size_bytes': fsize,
        'sha256': sha,
    }

    if ftype == 'csv':
        try:
            df = pd.read_csv(filepath)
            info['n_rows'] = len(df)
            info['n_cols'] = len(df.columns)
        except Exception as e:
            info['error'] = str(e)

    return info


def main():
    print('=== P1-04: Manifest Regeneration ===\n')

    git_commit = get_git_commit()
    print(f'Current git commit: {git_commit}')

    # Load old manifest for comparison
    old_manifest_path = os.path.join(OUT, 'manifest.json')
    old_manifest = None
    if os.path.exists(old_manifest_path):
        with open(old_manifest_path, 'r') as f:
            old_manifest = json.load(f)

    # Build new manifest
    new_manifest = {
        'generated_at': pd.Timestamp.now().isoformat(),
        'script_version': 'phase3-final-acceptance-fixes',
        'source_code_commit_sha': git_commit,
        'deliverable_commit_sha': git_commit,
        'data_source': '/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/',
        'min_frames': 5,
        'min_route_threshold': 30,
        'low_speed_threshold': 0.5,
        'abnormal_dt_threshold': 2.0,
        'n_bootstrap': 1000,
        'equivalence_bound_pct': 0.10,
        'random_seed': 42,
        'files': [],
    }

    # Walk output directory
    for root, dirs, files in os.walk(OUT):
        for fname in sorted(files):
            if fname == 'manifest.json':
                continue
            fpath = os.path.join(root, fname)
            rel_path = os.path.relpath(fpath, OUT)
            try:
                info = get_file_info(fpath, rel_path)
                new_manifest['files'].append(info)
            except Exception as e:
                new_manifest['files'].append({
                    'filename': rel_path.replace(os.sep, '/'),
                    'error': str(e),
                })

    # Compare with old manifest
    if old_manifest:
        print('\n--- Manifest Comparison ---')
        old_files = {f['filename']: f for f in old_manifest.get('files', [])}
        new_files = {f['filename']: f for f in new_manifest['files']}

        # Check for type mismatches
        type_mismatches = []
        for fname, new_info in new_files.items():
            old_info = old_files.get(fname)
            if old_info:
                old_type = old_info.get('type', 'unknown')
                new_type = new_info.get('type', 'unknown')
                if old_type != new_type:
                    type_mismatches.append({
                        'filename': fname,
                        'old_type': old_type,
                        'new_type': new_type,
                    })

        if type_mismatches:
            print('Type mismatches found and fixed:')
            for m in type_mismatches:
                print(f"  {m['filename']}: {m['old_type']} -> {m['new_type']}")
        else:
            print('No type mismatches.')

        # Check for SHA256 mismatches
        sha_mismatches = []
        for fname, new_info in new_files.items():
            old_info = old_files.get(fname)
            if old_info:
                old_sha = old_info.get('sha256', '')
                new_sha = new_info.get('sha256', '')
                if old_sha != new_sha:
                    sha_mismatches.append({
                        'filename': fname,
                        'old_sha': old_sha[:16] + '...',
                        'new_sha': new_sha[:16] + '...',
                    })

        if sha_mismatches:
            print(f'\nSHA256 changes ({len(sha_mismatches)} files):')
            for m in sha_mismatches[:5]:
                print(f"  {m['filename']}: {m['old_sha']} -> {m['new_sha']}")
            if len(sha_mismatches) > 5:
                print(f'  ... and {len(sha_mismatches) - 5} more')
        else:
            print('\nNo SHA256 changes.')

        # Check old git_commit
        old_commit = old_manifest.get('git_commit', 'N/A')
        print(f'\nOld git_commit: {old_commit}')
        print(f'New source_code_commit_sha: {git_commit}')

    # Save new manifest
    with open(old_manifest_path, 'w') as f:
        json.dump(new_manifest, f, indent=2)

    print(f'\nNew manifest saved with {len(new_manifest["files"])} files')
    print('\nFile type summary:')
    type_counts = {}
    for f in new_manifest['files']:
        t = f.get('type', 'unknown')
        type_counts[t] = type_counts.get(t, 0) + 1
    for t, c in sorted(type_counts.items()):
        print(f'  {t}: {c}')

    print('\n=== Manifest Regeneration Complete ===')


if __name__ == '__main__':
    main()
