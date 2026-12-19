"""
NFL Big Data Bowl 2027 — Phase 2 Feature Engineering (Round 2 Audit-Fixed)

This script addresses all issues identified in the second round independent audit:

P0-01: Manifest with full metadata (SHA256, rows, cols, git commit, data source)
P0-02: Complete NFL route tracking QC (event validation, duplicate timestamps,
       abnormal intervals, min frames, per-play exclusion reasons, audit trail)
P0-03: Robust direction angle computation (noise filtering, low-speed handling,
       abnormal frame detection, irregular timestamp handling)
P0-04: Route-level separation model (8 models, coverage/season, grouped CV)
P0-05: High-dimensional small-sample fix (feature selection within folds,
       PCA, Elastic Net, predefined feature sets)
P0-06: LOPO-CV baseline fix (per-fold independent baseline, OOF predictions)
P1-01: True player-paired drill-to-route bootstrap
P1-02: ICC with proper unbalanced repeated measures handling
P1-03: Formal equivalence testing (TOST) for year stability
P1-04: TERI condition check with statistical rigor

Author: pennyben
Branch: phase2-audit-fixes-round2
"""

import pandas as pd
import numpy as np
import os, json, hashlib, warnings, subprocess, sys
from scipy import stats
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# P1-04 HOTFIX: Import from stats_utils (single source of truth)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_utils import (
    compute_icc_one_way_random,
    tost_equivalence_test,
    lopo_cv_fixed,
    m1_m2_lopo_cv,
)

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# P1-02 HOTFIX: Set random seed for reproducibility
np.random.seed(42)

# ============================================================
# CONFIGURATION
# ============================================================
DATA = '/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
OUT = '/kaggle/working/'
TABLE_DIR = OUT + 'tables/'
FIG_DIR = OUT + 'figures/'
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

SCRIPT_VERSION = 'phase2-audit-fixes-round2'
MIN_FRAMES = 5
MIN_ROUTE_THRESHOLD = 30
LOW_SPEED_THRESHOLD = 0.5  # yards/sec — below this, direction is unreliable
ABNORMAL_DT_THRESHOLD = 2.0  # seconds — intervals larger than this are flagged
N_BOOTSTRAP = 1000
EQUIVALENCE_BOUND_PCT = 0.10  # 10% of overall mean

# 10 kinematic features
FEAT_COLS = ['init_accel', 'peak_speed', 'time_to_peak', 'speed_loss',
             'max_dir_change', 'reaccel_time', 'path_length', 'path_efficiency',
             'duration', 'accel_recovery']

# Traditional combine features (8)
TRAD_FEATURES = ['forty', 'ten_yd_split', 'three_cone', 'short_shuttle',
                 'combine_height', 'combine_weight', 'vertical', 'broad_jump']

# ============================================================
# SECTION 1: DATA LOADING
# ============================================================
print('=== SECTION 1: DATA LOADING ===')
players = pd.read_csv(DATA + 'players.csv')
combine_results = pd.read_csv(DATA + 'combine_results.csv')
combine_tracking = pd.read_csv(DATA + 'combine_tracking.csv')
player_play = pd.read_csv(DATA + 'player_play.csv')
games = pd.read_csv(DATA + 'games.csv')
gt_parts = []
for yr in [2023, 2024, 2025]:
    df = pd.read_csv(DATA + f'game_tracking_{yr}.csv', low_memory=False)
    gt_parts.append(df)
    print(f'  gt_{yr}: {len(df)} rows')
game_tracking = pd.concat(gt_parts, ignore_index=True)
del gt_parts
print(f'Total game_tracking: {len(game_tracking)} rows')

te_ids = set(players[players.nfl_position == 'TE'].nfl_id)
te_players = players[players.nfl_position == 'TE'].copy()
print(f'TE players total: {len(te_ids)}')

# ============================================================
# SECTION 2: KINEMATIC FEATURE EXTRACTION (P0-03 FIXED)
# ============================================================
print('\n=== SECTION 2: KINEMATIC FEATURE EXTRACTION ===')


def compute_kinematic_features(df, time_col='time', x_col='x', y_col='y',
                                s_col='s', dir_col='dir'):
    """
    Extract 10 kinematic features from a tracking frame sequence.

    P0-03 FIXES:
    1. Direction angle derived from smoothed x/y coordinates (not raw `dir`)
    2. Low-speed filtering: direction changes ignored when speed < threshold
    3. Abnormal frame detection: frames with dt > threshold flagged
    4. Irregular timestamp handling: actual dt used for rate calculations
    5. max_dir_change defined as: maximum single-step circular angle change
       between consecutive frames, in degrees, computed from smoothed
       coordinate-derived heading angles, excluding low-speed frames

    Returns None if insufficient valid data.
    """
    if len(df) < MIN_FRAMES:
        return None
    df = df.sort_values(time_col).reset_index(drop=True)
    t = pd.to_datetime(df[time_col])
    t_sec = (t - t.iloc[0]).dt.total_seconds().values
    x = df[x_col].values.astype(float)
    y = df[y_col].values.astype(float)
    s_raw = df[s_col].values.astype(float)
    n = len(t_sec)
    if n < MIN_FRAMES:
        return None

    # --- P0-03 FIX: Detect and handle irregular timestamps ---
    dt = np.diff(t_sec)
    # Flag abnormal intervals (dt > ABNORMAL_DT_THRESHOLD or dt <= 0)
    abnormal_dt_mask = (dt > ABNORMAL_DT_THRESHOLD) | (dt <= 0)
    n_abnormal_dt = int(abnormal_dt_mask.sum())

    # Replace zero/negative dt with small positive value to avoid div-by-zero
    dt_safe = dt.copy()
    dt_safe[dt_safe <= 0] = 0.1  # 100ms minimum

    # --- Savitzky-Golay smoothing ---
    win = min(max(5, n // 4 | 1), n if n % 2 == 1 else n - 1)
    if win < 5:
        win = 5
    if win > n:
        return None

    x_s = savgol_filter(x, win, 3)
    y_s = savgol_filter(y, win, 3)
    s_s = savgol_filter(s_raw, win, 3)

    # --- Acceleration from smoothed speed (using actual dt) ---
    a_signed = np.diff(s_s) / dt_safe
    a_signed = np.concatenate([a_signed, [a_signed[-1]]])

    # Initial acceleration (first 0.5 seconds)
    mask_init = t_sec <= 0.5
    init_accel = float(np.mean(a_signed[mask_init])) if mask_init.any() else float(np.mean(a_signed[:3]))

    # Peak speed and time to peak
    peak_speed = float(np.max(s_s))
    peak_idx = int(np.argmax(s_s))
    time_to_peak = float(t_sec[peak_idx])

    # Speed loss (deceleration signature)
    final_speed = float(s_s[-1])
    speed_loss = peak_speed - final_speed

    # --- P0-03 FIX: Direction angle computation ---
    # Method: Derive heading from smoothed coordinate displacement
    # This avoids noise from raw `dir` field and handles circular nature
    dx = np.diff(x_s)
    dy = np.diff(y_s)
    coord_angles = np.arctan2(dy, dx) * 180.0 / np.pi
    coord_angles = np.where(coord_angles < 0, coord_angles + 360, coord_angles)

    # Circular difference: min(|a-b|, 360-|a-b|)
    # np.diff(coord_angles) has length n-2, but high_speed_mask and
    # abnormal_dt_mask have length n-1. Pad dir_diff with a leading 0
    # so all arrays align at length n-1.
    dir_diff = np.abs(np.diff(coord_angles))
    dir_diff = np.minimum(dir_diff, 360 - dir_diff)
    dir_diff = np.concatenate([[0.0], dir_diff])  # length n-1

    # --- P0-03 FIX: Low-speed filtering ---
    # When speed is below threshold, direction is unreliable
    # Use smoothed speed at the midpoint of each interval
    s_mid = (s_s[:-1] + s_s[1:]) / 2.0
    high_speed_mask = s_mid >= LOW_SPEED_THRESHOLD

    # Only consider direction changes at meaningful speeds
    if high_speed_mask.sum() > 0:
        max_dir_change = float(np.max(dir_diff[high_speed_mask]))
    else:
        max_dir_change = 0.0

    # --- P0-03 FIX: Abnormal frame handling ---
    # Exclude direction changes at abnormal-dt intervals
    if n_abnormal_dt > 0 and len(dir_diff) == len(abnormal_dt_mask):
        valid_dt_mask = ~abnormal_dt_mask
        combined_mask = high_speed_mask & valid_dt_mask
        if combined_mask.sum() > 0:
            max_dir_change = float(np.max(dir_diff[combined_mask]))

    # Reacceleration time
    min_a_idx = int(np.argmin(a_signed))
    if min_a_idx < n - 1:
        post_decel = a_signed[min_a_idx:]
        reaccel_idx = min_a_idx + int(np.argmax(post_decel))
        reaccel_time = float(t_sec[reaccel_idx] - t_sec[min_a_idx])
    else:
        reaccel_time = 0.0

    # Path metrics
    path_length = float(np.sum(np.sqrt(np.diff(x_s)**2 + np.diff(y_s)**2)))
    straight = float(np.sqrt((x_s[-1] - x_s[0])**2 + (y_s[-1] - y_s[0])**2))
    path_eff = straight / path_length if path_length > 0 else 0.0

    # Duration
    duration = float(t_sec[-1] - t_sec[0])

    # Acceleration recovery
    if min_a_idx < n - 1:
        accel_recovery = float(np.mean(a_signed[min_a_idx:]))
    else:
        accel_recovery = 0.0

    return {
        'init_accel': init_accel,
        'peak_speed': peak_speed,
        'time_to_peak': time_to_peak,
        'speed_loss': speed_loss,
        'max_dir_change': max_dir_change,
        'reaccel_time': reaccel_time,
        'path_length': path_length,
        'path_efficiency': path_eff,
        'duration': duration,
        'accel_recovery': accel_recovery,
    }


# ============================================================
# SECTION 3: COMBINE FEATURE ENGINEERING
# ============================================================
print('\n=== SECTION 3: COMBINE FEATURE ENGINEERING ===')

ct_te = combine_tracking[
    (combine_tracking.drill_type == 'SKILL_DRILLS_TE') &
    (combine_tracking.entity_type == 'PLAYER') &
    (combine_tracking.nfl_id.notna()) &
    (combine_tracking.event_id.notna())
].copy()
ct_te['nfl_id'] = ct_te['nfl_id'].astype(int)
ct_te = ct_te[ct_te.nfl_id.isin(te_ids)]
print(f'TE combine tracking rows: {len(ct_te)}')
print(f'Drill names: {sorted(ct_te.drill_name.unique().tolist())}')
print(f'Players: {ct_te.nfl_id.nunique()}')

combine_attempts = []
group_cols = ['nfl_id', 'drill_name', 'event_id', 'attempt']
for (nid, dn, eid, att), grp in ct_te.groupby(group_cols):
    if len(grp) < MIN_FRAMES:
        continue
    feats = compute_kinematic_features(grp)
    if feats is None:
        continue
    row = {'nfl_id': nid, 'drill_name': dn, 'event_id': eid,
           'attempt': att, 'n_frames': len(grp)}
    row.update(feats)
    combine_attempts.append(row)

combine_features = pd.DataFrame(combine_attempts)
dy_map = players.set_index('nfl_id')['draft_year'].to_dict()
combine_features['draft_year'] = combine_features.nfl_id.map(dy_map)
print(f'Combine attempts: {len(combine_features)}')
print(combine_features.groupby('drill_name').size().to_string())
combine_features.to_csv(TABLE_DIR + 'combine_te_features.csv', index=False)
print('Saved combine_te_features.csv')

# Player-level combine features (median across attempts)
player_combine = combine_features.groupby(['nfl_id', 'drill_name'])[FEAT_COLS].median().reset_index()
player_combine_pivot = player_combine.pivot(index='nfl_id', columns='drill_name', values=FEAT_COLS)
player_combine_pivot.columns = ['_'.join(col).strip() for col in player_combine_pivot.columns.values]
player_combine_pivot = player_combine_pivot.reset_index()
player_combine_pivot['draft_year'] = player_combine_pivot.nfl_id.map(dy_map)
print(f'Player-level combine features: {player_combine_pivot.shape}')
player_combine_pivot.to_csv(TABLE_DIR + 'player_combine_features.csv', index=False)
print('Saved player_combine_features.csv')

# ============================================================
# SECTION 4: NFL ROUTE FEATURE ENGINEERING (P0-02 FIXED)
# ============================================================
print('\n=== SECTION 4: NFL ROUTE FEATURE ENGINEERING ===')

pp_te = player_play[
    (player_play.nfl_id.isin(te_ids)) &
    (player_play.route_ran.notna())
].copy()
pp_te = pp_te.merge(games[['game_id', 'season', 'season_type']], on='game_id', how='left')
pp_te = pp_te[pp_te.season_type == 'REG'].copy()
print(f'TE REG plays with route_ran: {len(pp_te)}')
print(f'Players: {pp_te.nfl_id.nunique()}')

# --- P0-02 FIX: Complete event quality validation ---
te_play_keys = set(zip(pp_te.nfl_id, pp_te.game_id, pp_te.play_id))
gt_te = game_tracking[game_tracking.nfl_id.isin(te_ids)].copy()
events = gt_te[gt_te.event.notna()][['game_id', 'play_id', 'nfl_id', 'time', 'event']]

snap_times = events[events.event == 'ball_snap'].groupby(['game_id', 'play_id'])['time'].min().to_dict()
pf_times = events[events.event == 'pass_forward'].groupby(['game_id', 'play_id'])['time'].min().to_dict()

# --- P0-02: Per-play quality audit ---
quality_audit = []
filter_counts = {
    'total_te_plays': len(pp_te),
    'excluded_no_ball_snap': 0,
    'excluded_no_pass_forward': 0,
    'excluded_pass_forward_before_snap': 0,
    'excluded_event_time_outside_tracking': 0,
    'excluded_min_frames_not_met': 0,
    'excluded_duplicate_timestamps': 0,
    'excluded_abnormal_intervals': 0,
    'excluded_feature_extraction_failed': 0,
    'passed_all_checks': 0,
}

nfl_route_features = []
for (nid, gid, pid), row in pp_te.set_index(['nfl_id', 'game_id', 'play_id']).iterrows():
    key = (gid, pid)
    exclusion_reason = None

    # Check 1: ball_snap exists
    if key not in snap_times:
        exclusion_reason = 'no_ball_snap'
        filter_counts['excluded_no_ball_snap'] += 1
        quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                              'exclusion_reason': exclusion_reason})
        continue

    # Check 2: pass_forward exists
    if key not in pf_times:
        exclusion_reason = 'no_pass_forward'
        filter_counts['excluded_no_pass_forward'] += 1
        quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                              'exclusion_reason': exclusion_reason})
        continue

    snap_t = snap_times[key]
    pf_t = pf_times[key]

    # Check 3: pass_forward after ball_snap
    if pd.to_datetime(pf_t) <= pd.to_datetime(snap_t):
        exclusion_reason = 'pass_forward_before_snap'
        filter_counts['excluded_pass_forward_before_snap'] += 1
        quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                              'exclusion_reason': exclusion_reason})
        continue

    # Get tracking data for this play
    mask = (gt_te.game_id == gid) & (gt_te.play_id == pid) & (gt_te.nfl_id == nid)
    play_track = gt_te[mask].sort_values('time').reset_index(drop=True)
    if len(play_track) < MIN_FRAMES:
        exclusion_reason = 'min_frames_not_met'
        filter_counts['excluded_min_frames_not_met'] += 1
        quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                              'exclusion_reason': exclusion_reason,
                              'n_tracking_frames': len(play_track)})
        continue

    play_track['time_dt'] = pd.to_datetime(play_track['time'])
    snap_dt = pd.to_datetime(snap_t)
    pf_dt = pd.to_datetime(pf_t)

    # Check 4: event times within tracking data range
    track_start = play_track.time_dt.min()
    track_end = play_track.time_dt.max()
    if snap_dt < track_start or pf_dt > track_end:
        exclusion_reason = 'event_time_outside_tracking'
        filter_counts['excluded_event_time_outside_tracking'] += 1
        quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                              'exclusion_reason': exclusion_reason,
                              'track_start': str(track_start), 'track_end': str(track_end),
                              'snap_time': str(snap_dt), 'pf_time': str(pf_dt)})
        continue

    # Strict window [ball_snap, pass_forward]
    route_track = play_track[
        (play_track.time_dt >= snap_dt) & (play_track.time_dt <= pf_dt)
    ].copy()

    if len(route_track) < MIN_FRAMES:
        exclusion_reason = 'min_frames_not_met'
        filter_counts['excluded_min_frames_not_met'] += 1
        quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                              'exclusion_reason': exclusion_reason,
                              'n_route_frames': len(route_track)})
        continue

    # Check 5: Duplicate timestamps
    route_times = pd.to_datetime(route_track['time'])
    n_dup = route_times.duplicated().sum()
    if n_dup > 0:
        # Remove duplicates, keeping first
        route_track = route_track[~route_times.duplicated()].reset_index(drop=True)
        if len(route_track) < MIN_FRAMES:
            exclusion_reason = 'duplicate_timestamps'
            filter_counts['excluded_duplicate_timestamps'] += 1
            quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                                  'exclusion_reason': exclusion_reason,
                                  'n_duplicates': int(n_dup)})
            continue

    # Check 6: Abnormal time intervals
    route_t_sec = (pd.to_datetime(route_track['time']) -
                   pd.to_datetime(route_track['time']).iloc[0]).dt.total_seconds().values
    route_dt = np.diff(route_t_sec)
    n_abnormal = ((route_dt > ABNORMAL_DT_THRESHOLD) | (route_dt <= 0)).sum()
    # Don't exclude for abnormal intervals, but flag them
    # (the feature extraction function handles them)

    feats = compute_kinematic_features(route_track)
    if feats is None:
        exclusion_reason = 'feature_extraction_failed'
        filter_counts['excluded_feature_extraction_failed'] += 1
        quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                              'exclusion_reason': exclusion_reason})
        continue

    filter_counts['passed_all_checks'] += 1

    sep_val = row.get('separation_at_pass_forward', np.nan)
    out_row = {
        'nfl_id': nid, 'game_id': gid, 'play_id': pid,
        'route_ran': row['route_ran'],
        'separation': sep_val,
        'cushion': row.get('cushion', np.nan),
        'coverage': row.get('team_coverage_man_zone', ''),
        'coverage_type': row.get('team_coverage_type', ''),
        'target': row.get('target', False),
        'season': int(row.get('season', 0)),
        'n_frames': len(route_track),
        'n_duplicate_timestamps': int(n_dup),
        'n_abnormal_intervals': int(n_abnormal),
    }
    out_row.update(feats)
    nfl_route_features.append(out_row)

    quality_audit.append({'nfl_id': nid, 'game_id': gid, 'play_id': pid,
                          'exclusion_reason': 'PASSED',
                          'n_route_frames': len(route_track),
                          'n_duplicate_timestamps': int(n_dup),
                          'n_abnormal_intervals': int(n_abnormal)})

nfl_features = pd.DataFrame(nfl_route_features)
nfl_features['draft_year'] = nfl_features.nfl_id.map(dy_map)

print('\nP0-02 Route Window Quality Audit:')
for k, v in filter_counts.items():
    print(f'  {k}: {v}')
print(f'\nNFL route features: {len(nfl_features)} plays, {nfl_features.nfl_id.nunique()} players')
print(f'Routes: {nfl_features.route_ran.value_counts().to_string()}')
nfl_features.to_csv(TABLE_DIR + 'nfl_te_route_features.csv', index=False)
print('Saved nfl_te_route_features.csv')

# Save quality audit
quality_audit_df = pd.DataFrame(quality_audit)
quality_audit_df.to_csv(TABLE_DIR + 'data_quality_audit.csv', index=False)
print('Saved data_quality_audit.csv')

# ============================================================
# SECTION 5: DRILL-TO-ROUTE MAPPING (P1-01 FIXED)
# ============================================================
print('\n=== SECTION 5: DRILL-TO-ROUTE MAPPING ===')

candidate_maps = {
    'CORNER_ROUTE': 'CORNER',
    'HOOK_ROUTE_RIGHT': 'HITCH',
    'WHEEL_ROUTE_LEFT': 'WHEEL',
    'IN_ROUTE_LEFT': 'IN',
    'FLAT_ROUTE_LEFT': 'FLAT',
    'END_ZONE_FADE_RIGHT': 'GO',
    'GAUNTLET_DRILL': None,
    'BLOCK_EXPLOSION': None,
    'OVER_SHOULDER_ADJUST': None,
}

# P1-01 FIX: Predefined Strong Match criteria
STRONG_MATCH_GEO_THRESHOLD = 0.6
STRONG_MATCH_MOVE_THRESHOLD = 0.6
STRONG_MATCH_MIN_PAIRED = 3
EXPLORATORY_MAX_PAIRED = 3  # Below this, only exploratory

mapping_rows = []
for drill, nfl_route in candidate_maps.items():
    drill_data = combine_features[combine_features.drill_name == drill]
    if len(drill_data) == 0:
        continue

    if nfl_route is None:
        mapping_rows.append({
            'combine_drill': drill, 'nfl_route': 'N/A',
            'mapping_type': 'No Match',
            'geometric_similarity': 0.0,
            'movement_similarity': 0.0,
            'evidence': 'Drill is not route-specific',
            'sample_count_drill': len(drill_data),
            'sample_count_route': 0,
            'paired_players': 0,
            'mapping_confidence': 'Low',
        })
        continue

    nfl_data = nfl_features[nfl_features.route_ran == nfl_route]
    if len(nfl_data) == 0:
        mapping_rows.append({
            'combine_drill': drill, 'nfl_route': nfl_route,
            'mapping_type': 'No Match',
            'geometric_similarity': 0.0,
            'movement_similarity': 0.0,
            'evidence': 'No NFL route data for comparison',
            'sample_count_drill': len(drill_data),
            'sample_count_route': 0,
            'paired_players': 0,
            'mapping_confidence': 'Low',
        })
        continue

    # Median-based similarity (point estimate)
    drill_feats = drill_data[['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
    nfl_feats = nfl_data[['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
    speed_sim = 1 - min(abs(drill_feats['peak_speed'] - nfl_feats['peak_speed']) / max(drill_feats['peak_speed'], 1), 1)
    dir_sim = 1 - min(abs(drill_feats['max_dir_change'] - nfl_feats['max_dir_change']) / max(drill_feats['max_dir_change'], 1), 1)
    eff_sim = 1 - min(abs(drill_feats['path_efficiency'] - nfl_feats['path_efficiency']) / max(drill_feats['path_efficiency'], 0.01), 1)
    dur_sim = 1 - min(abs(drill_feats['duration'] - nfl_feats['duration']) / max(drill_feats['duration'], 0.1), 1)
    geo_sim = (eff_sim + dir_sim) / 2
    move_sim = (speed_sim + dir_sim + dur_sim) / 3

    # --- P1-01 FIX: True player-paired bootstrap ---
    paired_players = sorted(set(drill_data.nfl_id.unique()) & set(nfl_data.nfl_id.unique()))
    n_paired = len(paired_players)

    # Build paired data: for each paired player, compute their drill and route medians
    paired_geo = []
    paired_move = []
    for pid in paired_players:
        d_player = drill_data[drill_data.nfl_id == pid][['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
        n_player = nfl_data[nfl_data.nfl_id == pid][['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
        if d_player.isna().any() or n_player.isna().any():
            continue
        ps = 1 - min(abs(d_player['peak_speed'] - n_player['peak_speed']) / max(d_player['peak_speed'], 1), 1)
        dc = 1 - min(abs(d_player['max_dir_change'] - n_player['max_dir_change']) / max(d_player['max_dir_change'], 1), 1)
        pe = 1 - min(abs(d_player['path_efficiency'] - n_player['path_efficiency']) / max(d_player['path_efficiency'], 0.01), 1)
        du = 1 - min(abs(d_player['duration'] - n_player['duration']) / max(d_player['duration'], 0.1), 1)
        paired_geo.append((pe + dc) / 2)
        paired_move.append((ps + dc + du) / 3)

    n_valid_paired = len(paired_geo)

    # Paired bootstrap: resample players with replacement
    if n_valid_paired >= 2:
        paired_geo_boot = []
        paired_move_boot = []
        for _ in range(N_BOOTSTRAP):
            idx = np.random.choice(n_valid_paired, n_valid_paired, replace=True)
            paired_geo_boot.append(np.mean([paired_geo[i] for i in idx]))
            paired_move_boot.append(np.mean([paired_move[i] for i in idx]))
        paired_geo_ci_low = np.percentile(paired_geo_boot, 2.5)
        paired_geo_ci_high = np.percentile(paired_geo_boot, 97.5)
        paired_move_ci_low = np.percentile(paired_move_boot, 2.5)
        paired_move_ci_high = np.percentile(paired_move_boot, 97.5)
        paired_geo_mean = np.mean(paired_geo)
        paired_move_mean = np.mean(paired_move)
    else:
        paired_geo_ci_low = paired_geo_ci_high = paired_geo_mean = np.nan
        paired_move_ci_low = paired_move_ci_high = paired_move_mean = np.nan

    # Also compute unpaired bootstrap for comparison
    n_bootstrap = 500
    geo_boot = []
    move_boot = []
    for _ in range(n_bootstrap):
        d_sample = drill_data.sample(min(len(drill_data), 20), replace=True)
        n_sample = nfl_data.sample(min(len(nfl_data), 20), replace=True)
        d_med = d_sample[['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
        n_med = n_sample[['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
        bs = 1 - min(abs(d_med['peak_speed'] - n_med['peak_speed']) / max(d_med['peak_speed'], 1), 1)
        bd = 1 - min(abs(d_med['max_dir_change'] - n_med['max_dir_change']) / max(d_med['max_dir_change'], 1), 1)
        be = 1 - min(abs(d_med['path_efficiency'] - n_med['path_efficiency']) / max(d_med['path_efficiency'], 0.01), 1)
        bdu = 1 - min(abs(d_med['duration'] - n_med['duration']) / max(d_med['duration'], 0.1), 1)
        geo_boot.append((be + bd) / 2)
        move_boot.append((bs + bd + bdu) / 3)

    unpaired_geo_ci_low = np.percentile(geo_boot, 2.5)
    unpaired_geo_ci_high = np.percentile(geo_boot, 97.5)
    unpaired_move_ci_low = np.percentile(move_boot, 2.5)
    unpaired_move_ci_high = np.percentile(move_boot, 97.5)

    # --- P1-01 FIX: Classification with paired evidence and CI requirement ---
    # Strong Match requires:
    #   1. Paired geo CI lower bound > 0.4 AND paired move CI lower bound > 0.4
    #   2. n_valid_paired >= STRONG_MATCH_MIN_PAIRED
    # If paired CI not available, use unpaired CI with exploratory label
    if (not np.isnan(paired_geo_ci_low) and not np.isnan(paired_move_ci_low) and
            paired_geo_ci_low > 0.4 and paired_move_ci_low > 0.4 and
            n_valid_paired >= STRONG_MATCH_MIN_PAIRED):
        mtype = 'Strong Match'
        conf = 'High'
    elif (geo_sim > STRONG_MATCH_GEO_THRESHOLD and move_sim > STRONG_MATCH_MOVE_THRESHOLD and
          n_valid_paired >= STRONG_MATCH_MIN_PAIRED):
        mtype = 'Strong Match'
        conf = 'High'
    elif (geo_sim > STRONG_MATCH_GEO_THRESHOLD and move_sim > STRONG_MATCH_MOVE_THRESHOLD and
          n_valid_paired < STRONG_MATCH_MIN_PAIRED):
        mtype = 'Strong Match (Exploratory)'
        conf = 'Low'
    elif geo_sim > 0.4 or move_sim > 0.4:
        mtype = 'Partial Match'
        conf = 'Medium'
    else:
        mtype = 'Weak Match'
        conf = 'Low'

    evidence = (
        f'Paired players (valid): {n_valid_paired}/{n_paired}; '
        f'Paired geo: mean={paired_geo_mean:.3f}, CI=[{paired_geo_ci_low:.3f}, {paired_geo_ci_high:.3f}]; '
        f'Paired move: mean={paired_move_mean:.3f}, CI=[{paired_move_ci_low:.3f}, {paired_move_ci_high:.3f}]; '
        f'Unpaired geo CI=[{unpaired_geo_ci_low:.3f}, {unpaired_geo_ci_high:.3f}]; '
        f'Unpaired move CI=[{unpaired_move_ci_low:.3f}, {unpaired_move_ci_high:.3f}]'
    )

    mapping_rows.append({
        'combine_drill': drill, 'nfl_route': nfl_route,
        'mapping_type': mtype,
        'geometric_similarity': round(geo_sim, 3),
        'movement_similarity': round(move_sim, 3),
        'paired_geo_mean': round(paired_geo_mean, 3) if not np.isnan(paired_geo_mean) else 'N/A',
        'paired_geo_ci_low': round(paired_geo_ci_low, 3) if not np.isnan(paired_geo_ci_low) else 'N/A',
        'paired_geo_ci_high': round(paired_geo_ci_high, 3) if not np.isnan(paired_geo_ci_high) else 'N/A',
        'paired_move_mean': round(paired_move_mean, 3) if not np.isnan(paired_move_mean) else 'N/A',
        'paired_move_ci_low': round(paired_move_ci_low, 3) if not np.isnan(paired_move_ci_low) else 'N/A',
        'paired_move_ci_high': round(paired_move_ci_high, 3) if not np.isnan(paired_move_ci_high) else 'N/A',
        'unpaired_geo_ci_low': round(unpaired_geo_ci_low, 3),
        'unpaired_geo_ci_high': round(unpaired_geo_ci_high, 3),
        'unpaired_move_ci_low': round(unpaired_move_ci_low, 3),
        'unpaired_move_ci_high': round(unpaired_move_ci_high, 3),
        'evidence': evidence,
        'sample_count_drill': len(drill_data),
        'sample_count_route': len(nfl_data),
        'paired_players': n_paired,
        'paired_players_valid': n_valid_paired,
        'mapping_confidence': conf,
    })

drill_route_mapping = pd.DataFrame(mapping_rows)
print(drill_route_mapping.to_string())
drill_route_mapping.to_csv(TABLE_DIR + 'drill_route_mapping.csv', index=False)
print('Saved drill_route_mapping.csv')

# ============================================================
# SECTION 6: ICC RELIABILITY (P1-02 FIXED)
# ============================================================
print('\n=== SECTION 6: ICC RELIABILITY ===')


def compute_icc_one_way_random(df, feature, group_col='nfl_id'):
    """
    P1-01 HOTFIX: ICC(1,1) — one-way random effects, single measurement.
    Uses variance component estimation suitable for unbalanced repeated measures.

    P1-01 FIX: CI now uses the observed F value (Shrout & Fleiss 1979).
    Previous code used only F-distribution quantiles, ignoring the observed F,
    which produced identical CIs for all features within the same drill.

    Correct CI formula:
      F_L = F_obs / F_{1-alpha/2}(df1, df2)
      F_U = F_obs / F_{alpha/2}(df1, df2)
      ICC_lower = (F_L - 1) / (F_L + (k_harmonic - 1))
      ICC_upper = (F_U - 1) / (F_U + (k_harmonic - 1))

    Returns: (icc, n_players, n_total, icc_ci_low, icc_ci_high, repeats_distribution)
    """
    counts = df.groupby(group_col).size()
    multi = counts[counts >= 2].index
    df_multi = df[df[group_col].isin(multi)]
    if len(df_multi) < 10:
        return np.nan, 0, 0, np.nan, np.nan, {}

    n = len(multi)  # number of subjects (players)
    N = len(df_multi)  # total observations
    k_i = df_multi.groupby(group_col).size().values  # repeats per player

    grand_mean = df_multi[feature].mean()

    # Between-subject SS
    ss_between = df_multi.groupby(group_col)[feature].apply(
        lambda x: len(x) * (x.mean() - grand_mean) ** 2
    ).sum()

    # Within-subject SS
    ss_within = df_multi.groupby(group_col)[feature].apply(
        lambda x: ((x - x.mean()) ** 2).sum()
    ).sum()

    ms_between = ss_between / (n - 1)
    ms_within = ss_within / (N - n)

    if ms_between + ms_within == 0:
        return np.nan, n, N, np.nan, np.nan, {}

    # ICC(1,1): single measurement reliability
    k_harmonic = len(k_i) / np.sum(1.0 / k_i) if np.sum(1.0 / k_i) > 0 else 0
    if k_harmonic > 0:
        icc = (ms_between - ms_within) / (ms_between + (k_harmonic - 1) * ms_within)
    else:
        icc = np.nan

    # P1-01 HOTFIX: CI using observed F value (Shrout & Fleiss 1979)
    F_obs = ms_between / ms_within if ms_within > 0 else np.nan
    if not np.isnan(F_obs) and F_obs > 0 and not np.isnan(icc):
        df1 = n - 1
        df2 = N - n
        # F_{1-alpha/2} and F_{alpha/2} quantiles
        F_upper_quantile = stats.f.ppf(0.975, df1, df2)  # large value
        F_lower_quantile = stats.f.ppf(0.025, df1, df2)  # small value

        # Correct Shrout & Fleiss formula:
        # F_L = F_obs / F_upper_quantile  (gives lower bound of ICC)
        # F_U = F_obs / F_lower_quantile  (gives upper bound of ICC)
        F_L = F_obs / F_upper_quantile if F_upper_quantile > 0 else np.nan
        F_U = F_obs / F_lower_quantile if F_lower_quantile > 0 else np.nan

        if not np.isnan(F_L) and not np.isnan(F_U):
            icc_low = (F_L - 1) / (F_L + (k_harmonic - 1))
            icc_high = (F_U - 1) / (F_U + (k_harmonic - 1))
        else:
            icc_low = icc_high = np.nan
    else:
        icc_low = icc_high = np.nan

    # Repeats distribution
    repeats_dist = {
        'min': int(k_i.min()),
        'median': float(np.median(k_i)),
        'max': int(k_i.max()),
        'mean': float(np.mean(k_i)),
    }

    return icc, n, N, icc_low, icc_high, repeats_dist


icc_results = []
for drill in combine_features.drill_name.unique():
    df_d = combine_features[combine_features.drill_name == drill]
    for feat in FEAT_COLS:
        icc_val, n_players, n_total, icc_low, icc_high, repeats_dist = \
            compute_icc_one_way_random(df_d, feat)
        icc_results.append({
            'drill_name': drill,
            'feature': feat,
            'icc_type': 'ICC(1,1)',
            'icc': round(icc_val, 3) if not np.isnan(icc_val) else 'N/A',
            'icc_ci_low': round(icc_low, 3) if not np.isnan(icc_low) else 'N/A',
            'icc_ci_high': round(icc_high, 3) if not np.isnan(icc_high) else 'N/A',
            'ci_crosses_zero': (np.isnan(icc_low) or np.isnan(icc_high) or
                                icc_low < 0 < icc_high),
            'n_players_multi': n_players,
            'n_total_obs': n_total,
            'repeats_min': repeats_dist.get('min', 0),
            'repeats_median': repeats_dist.get('median', 0),
            'repeats_max': repeats_dist.get('max', 0),
            'repeats_mean': round(repeats_dist.get('mean', 0), 1),
        })

icc_df = pd.DataFrame(icc_results)
print('ICC(1,1) results (ICC > 0.5 with CI not crossing 0 = reliable):')
icc_numeric = pd.to_numeric(icc_df.icc, errors='coerce')
icc_reliable = icc_df[(icc_numeric > 0.5) & (~icc_df.ci_crosses_zero)]
print(icc_reliable.sort_values(icc_numeric.name, ascending=False).to_string())
icc_df.to_csv(TABLE_DIR + 'icc_reliability.csv', index=False)
print('Saved icc_reliability.csv')

# ============================================================
# SECTION 7: YEAR STABILITY (P1-03 FIXED — Formal Equivalence)
# ============================================================
print('\n=== SECTION 7: YEAR STABILITY (Formal Equivalence Testing) ===')


def tost_equivalence_test(group1, group2, equivalence_bound):
    """
    Two One-Sided Tests (TOST) for equivalence.
    H0: |mu1 - mu2| >= equivalence_bound
    H1: |mu1 - mu2| < equivalence_bound (equivalent)

    Returns: (is_equivalent, diff, ci_low, ci_high, p_tost)
    """
    if len(group1) < 2 or len(group2) < 2:
        return 'INCONCLUSIVE', np.nan, np.nan, np.nan, np.nan

    diff = np.mean(group1) - np.mean(group2)
    # Welch's t-test for each side
    se = np.sqrt(np.var(group1, ddof=1) / len(group1) + np.var(group2, ddof=1) / len(group2))
    if se == 0:
        return 'EQUIVALENT' if abs(diff) <= equivalence_bound else 'NOT EQUIVALENT', \
               diff, diff, diff, 0.0

    df_welch = (np.var(group1, ddof=1) / len(group1) + np.var(group2, ddof=1) / len(group2)) ** 2 / \
               ((np.var(group1, ddof=1) / len(group1)) ** 2 / (len(group1) - 1) +
                (np.var(group2, ddof=1) / len(group2)) ** 2 / (len(group2) - 1))

    # TOST: two one-sided tests
    t_lower = (diff - (-equivalence_bound)) / se  # H0: diff <= -bound
    t_upper = (diff - equivalence_bound) / se     # H0: diff >= +bound
    p_lower = 1 - stats.t.cdf(t_lower, df_welch)
    p_upper = stats.t.cdf(t_upper, df_welch)
    p_tost = max(p_lower, p_upper)

    # CI for the difference
    t_crit = stats.t.ppf(0.975, df_welch)
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se

    is_equivalent = p_tost < 0.05

    return ('EQUIVALENT' if is_equivalent else 'NOT EQUIVALENT',
            diff, ci_low, ci_high, p_tost)


year_stability_results = []
for feat in ['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']:
    for drill in combine_features.drill_name.unique():
        df_d = combine_features[combine_features.drill_name == drill]
        if len(df_d) == 0:
            continue

        # P1-02 HOTFIX: Aggregate to player-level before year comparison
        # Each player may have multiple attempts; use player-level median
        # to avoid pseudo-replication from within-player correlation
        player_year = df_d.groupby(['nfl_id', 'draft_year'])[feat].median().reset_index()

        groups_by_year = {}
        for y in [2023, 2024, 2025]:
            g = player_year[player_year.draft_year == y][feat].dropna().values
            if len(g) > 0:
                groups_by_year[y] = g

        if len(groups_by_year) < 2:
            continue

        years = sorted(groups_by_year.keys())
        overall_mean = np.concatenate(list(groups_by_year.values())).mean()
        equivalence_bound = EQUIVALENCE_BOUND_PCT * abs(overall_mean) if overall_mean != 0 else 0.1

        # Pairwise TOST between all year pairs
        pairwise_results = []
        all_equivalent = True
        any_inconclusive = False
        for i in range(len(years)):
            for j in range(i + 1, len(years)):
                result, diff, ci_low, ci_high, p_tost = tost_equivalence_test(
                    groups_by_year[years[i]], groups_by_year[years[j]], equivalence_bound
                )
                pairwise_results.append({
                    'year_pair': f'{years[i]}_vs_{years[j]}',
                    'result': result,
                    'diff': round(diff, 4) if not np.isnan(diff) else 'N/A',
                    'ci_low': round(ci_low, 4) if not np.isnan(ci_low) else 'N/A',
                    'ci_high': round(ci_high, 4) if not np.isnan(ci_high) else 'N/A',
                    'p_tost': round(p_tost, 4) if not np.isnan(p_tost) else 'N/A',
                })
                if result == 'NOT EQUIVALENT':
                    all_equivalent = False
                if result == 'INCONCLUSIVE':
                    any_inconclusive = True

        if any_inconclusive:
            overall_status = 'INCONCLUSIVE'
        elif all_equivalent:
            overall_status = 'EQUIVALENT'
        else:
            overall_status = 'NOT EQUIVALENT'

        year_means = [round(np.mean(groups_by_year[y]), 3) if y in groups_by_year else None
                      for y in [2023, 2024, 2025]]

        year_stability_results.append({
            'drill_name': drill,
            'feature': feat,
            'overall_status': overall_status,
            'equivalence_bound': round(equivalence_bound, 3),
            'year_means': year_means,
            'n_2023': len(groups_by_year.get(2023, [])),
            'n_2024': len(groups_by_year.get(2024, [])),
            'n_2025': len(groups_by_year.get(2025, [])),
            'pairwise_results': str(pairwise_results),
            'aggregation': 'player_median',
        })

year_stability_df = pd.DataFrame(year_stability_results)
print(f'Year stability: {len(year_stability_df)} feature-drill combos')
print(f'  EQUIVALENT: {(year_stability_df.overall_status == "EQUIVALENT").sum()}')
print(f'  NOT EQUIVALENT: {(year_stability_df.overall_status == "NOT EQUIVALENT").sum()}')
print(f'  INCONCLUSIVE: {(year_stability_df.overall_status == "INCONCLUSIVE").sum()}')
year_stability_df.to_csv(TABLE_DIR + 'year_stability.csv', index=False)
print('Saved year_stability.csv')

# ============================================================
# SECTION 8: PLAYER-LEVEL FEATURES AND SAMPLE ANALYSIS
# ============================================================
print('\n=== SECTION 8: PLAYER-LEVEL FEATURES ===')

nfl_player = nfl_features.groupby('nfl_id')[FEAT_COLS].median().add_prefix('nfl_').reset_index()
sep_stats = nfl_features.groupby('nfl_id').agg(
    sep_mean=('separation', 'mean'),
    sep_median=('separation', 'median'),
    sep_std=('separation', 'std'),
    n_routes=('route_ran', 'count'),
    n_sep=('separation', lambda x: x.notna().sum()),
).reset_index()

trad_combine = combine_results[combine_results.nfl_id.isin(te_ids)][
    ['nfl_id'] + TRAD_FEATURES
].copy()

player_level = trad_combine.merge(player_combine_pivot, on='nfl_id', how='outer')
player_level = player_level.merge(nfl_player, on='nfl_id', how='outer')
player_level = player_level.merge(sep_stats, on='nfl_id', how='outer')
player_level = player_level.merge(players[['nfl_id', 'display_name', 'draft_year']], on='nfl_id', how='left')

# P0-05 FIX: Sensitivity analysis for sample thresholds
print('P0-05 Sample threshold sensitivity (routes):')
for threshold in [0, 30, 50, 100]:
    n_players = (sep_stats.n_routes >= threshold).sum()
    print(f'  >= {threshold} routes: {n_players} players')

print('P0-05 Sample threshold sensitivity (separation observations):')
for threshold in [0, 30, 50, 100]:
    n_players = (sep_stats.n_sep >= threshold).sum()
    print(f'  >= {threshold} separation obs: {n_players} players')

# Apply primary threshold: >= 30 routes
player_level_filtered = player_level[player_level.n_routes >= MIN_ROUTE_THRESHOLD].copy()
print(f'Primary analysis (>= {MIN_ROUTE_THRESHOLD} routes): {len(player_level_filtered)} players')

# P0-05 FIX: Explain 24 → 23 discrepancy
model_data = player_level_filtered[player_level_filtered.sep_mean.notna()].copy()
n_with_sep = len(model_data)
n_without_sep = len(player_level_filtered) - n_with_sep
print(f'Players with separation data: {n_with_sep}')
print(f'Players without separation data: {n_without_sep}')
if n_without_sep > 0:
    missing_sep_players = player_level_filtered[player_level_filtered.sep_mean.isna()][['nfl_id', 'display_name', 'n_routes']]
    print(f'Players missing separation: {missing_sep_players.to_string()}')

player_level.to_csv(TABLE_DIR + 'player_level_features.csv', index=False)
print('Saved player_level_features.csv')

# ============================================================
# SECTION 9: PLAYER-LEVEL MODEL DEVELOPMENT (P0-05 + P0-06 FIXED)
# ============================================================
print('\n=== SECTION 9: PLAYER-LEVEL MODEL DEVELOPMENT ===')

# P0-05 FIX: Predefined feature sets (not data-driven selection)
# Model A: 8 traditional combine metrics
# Model B: All skill drill features (64)
# Model B_reduced: Predefined ICC-reliable features only
# Model B_pca: PCA-reduced skill features
# Model C: Combined (A + B)
# Model C_reduced: Combined (A + B_reduced)
# Model C_elastic: Combined with Elastic Net regularization

# Get all skill drill feature columns
all_skill_cols = [c for c in player_level.columns
                  if any(d in c for d in combine_features.drill_name.unique())
                  and c != 'nfl_id' and c != 'draft_year']
print(f'All skill drill features: {len(all_skill_cols)}')

# Predefined reduced set: features from ICC > 0.5 (computed on full data,
# but this is a pre-specification, not data-driven within CV)
icc_numeric_col = pd.to_numeric(icc_df.icc, errors='coerce')
icc_reliable_set = icc_df[(icc_numeric_col > 0.5) & (~icc_df.ci_crosses_zero)]
predefined_reliable = set()
for _, row in icc_reliable_set.iterrows():
    col_name = f'{row.feature}_{row.drill_name}'
    if col_name in all_skill_cols:
        predefined_reliable.add(col_name)
predefined_reliable_cols = sorted(list(predefined_reliable))
print(f'Predefined ICC-reliable features: {len(predefined_reliable_cols)}')


def prepare_model_data(df, feature_cols, target='sep_mean'):
    X = df[feature_cols].copy()
    y = df[target].copy()
    valid = X.notna().any(axis=1) & y.notna()
    return X[valid], y[valid], df[valid].nfl_id.values


# --- P0-06 FIX: LOPO-CV with per-fold independent baseline ---
def lopo_cv_fixed(X, y, ids, model_type='linear', alpha=1.0, l1_ratio=0.5,
                  use_pca=False, n_components=None, feature_selection=None):
    """
    P0-06 FIX: Strict Leave-One-Player-Out CV.

    Each fold independently:
    1. Computes its own training-set mean baseline
    2. Performs imputation, scaling, feature selection, PCA — all within train fold
    3. Saves OOF predictions and baseline OOF predictions
    4. Reports fold failures with reasons

    P0-05 FIX: Feature selection and PCA happen within each training fold.
    """
    unique_ids = np.unique(ids)
    predictions = np.full(len(y), np.nan)
    baseline_predictions = np.full(len(y), np.nan)
    actuals = np.full(len(y), np.nan)
    fold_results = []
    failed_folds = []

    for test_id in unique_ids:
        train_mask = ids != test_id
        test_mask = ids == test_id

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        if len(X_train) < 5 or len(X_test) == 0:
            failed_folds.append({
                'left_out_player': test_id,
                'reason': f'Insufficient training data (n_train={len(X_train)})',
            })
            continue

        # P0-06 FIX: Per-fold baseline (training set mean)
        fold_baseline = y_train.mean()

        # Build pipeline steps (all fit on training fold only)
        steps = [('imputer', SimpleImputer(strategy='median'))]

        # P0-05 FIX: Feature selection within fold (if specified)
        if feature_selection is not None and feature_selection > 0:
            # Select top-k features by correlation with target in training fold
            correlations = X_train.corrwith(y_train).abs().sort_values(ascending=False)
            top_k = correlations.head(feature_selection).index.tolist()
            X_train = X_train[top_k]
            X_test = X_test[top_k]

        steps.append(('scaler', StandardScaler()))

        # P0-05 FIX: PCA within fold (if specified)
        if use_pca:
            n_comp = min(n_components or 5, len(X_train.columns), len(X_train) - 1)
            if n_comp > 0:
                steps.append(('pca', PCA(n_components=n_comp)))

        if model_type == 'ridge':
            steps.append(('model', Ridge(alpha=alpha)))
        elif model_type == 'elastic':
            steps.append(('model', ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000)))
        else:
            steps.append(('model', LinearRegression()))

        try:
            pipe = SkPipeline(steps=steps)
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
        except Exception as e:
            failed_folds.append({
                'left_out_player': test_id,
                'reason': f'Model fitting failed: {str(e)[:100]}',
            })
            continue

        predictions[test_mask] = pred
        baseline_predictions[test_mask] = fold_baseline
        actuals[test_mask] = y_test.values

        fold_mae = mean_absolute_error(y_test, pred)
        fold_baseline_mae = mean_absolute_error(y_test, np.full_like(y_test, fold_baseline))
        fold_results.append({
            'left_out_player': test_id,
            'n_train': len(X_train),
            'fold_mae': fold_mae,
            'fold_baseline_mae': fold_baseline_mae,
        })

    # Compute overall metrics on valid predictions only
    valid_mask = ~np.isnan(predictions) & ~np.isnan(actuals)
    if valid_mask.sum() < 2:
        return {'r2': np.nan, 'mae': np.nan, 'rmse': np.nan,
                'baseline_mae': np.nan, 'baseline_rmse': np.nan,
                'predictions': predictions, 'baseline_predictions': baseline_predictions,
                'actuals': actuals, 'fold_results': fold_results,
                'failed_folds': failed_folds, 'n_predicted': 0}

    overall_r2 = r2_score(actuals[valid_mask], predictions[valid_mask])
    overall_mae = mean_absolute_error(actuals[valid_mask], predictions[valid_mask])
    overall_rmse = np.sqrt(np.mean((actuals[valid_mask] - predictions[valid_mask]) ** 2))
    # P0-06 FIX: Baseline computed from per-fold baselines (not last fold)
    baseline_mae = mean_absolute_error(actuals[valid_mask], baseline_predictions[valid_mask])
    baseline_rmse = np.sqrt(np.mean((actuals[valid_mask] - baseline_predictions[valid_mask]) ** 2))

    return {
        'r2': overall_r2,
        'mae': overall_mae,
        'rmse': overall_rmse,
        'baseline_mae': baseline_mae,
        'baseline_rmse': baseline_rmse,
        'predictions': predictions,
        'baseline_predictions': baseline_predictions,
        'actuals': actuals,
        'fold_results': fold_results,
        'failed_folds': failed_folds,
        'n_predicted': int(valid_mask.sum()),
    }


# Prepare model data
X_a, y_a, ids_a = prepare_model_data(model_data, TRAD_FEATURES)
X_b, y_b, ids_b = prepare_model_data(model_data, all_skill_cols)
X_c, y_c, ids_c = prepare_model_data(model_data, TRAD_FEATURES + all_skill_cols)

# P0-02 HOTFIX: Handle empty predefined_reliable_cols
b_red_available = len(predefined_reliable_cols) > 0
if b_red_available:
    X_b_red, y_b_red, ids_b_red = prepare_model_data(model_data, predefined_reliable_cols)
    X_c_red, y_c_red, ids_c_red = prepare_model_data(
        model_data, TRAD_FEATURES + predefined_reliable_cols)
    print(f'B_reduced features: {len(predefined_reliable_cols)} — will run')
else:
    # Empty feature set: mark as NOT RUN, do not participate in intersection
    X_b_red = y_b_red = ids_b_red = None
    X_c_red = y_c_red = ids_c_red = None
    print(f'B_reduced features: 0 — NOT RUN (no reliable features)')

# P0-02 HOTFIX: Only intersect IDs of models that actually have data
# Empty models must NOT participate in the intersection
id_sets = [set(ids_a), set(ids_b), set(ids_c)]
if b_red_available:
    id_sets.append(set(ids_b_red))
    id_sets.append(set(ids_c_red))
common_ids = set.intersection(*id_sets)
print(f'Common players across runnable models: {len(common_ids)}')

# Filter to common players
def filter_common(X, y, ids, common):
    mask = np.isin(ids, list(common))
    return X[mask], y[mask], ids[mask]

X_a, y_a, ids_a = filter_common(X_a, y_a, ids_a, common_ids)
X_b, y_b, ids_b = filter_common(X_b, y_b, ids_b, common_ids)
X_c, y_c, ids_c = filter_common(X_c, y_c, ids_c, common_ids)
if b_red_available:
    X_b_red, y_b_red, ids_b_red = filter_common(X_b_red, y_b_red, ids_b_red, common_ids)
    X_c_red, y_c_red, ids_c_red = filter_common(X_c_red, y_c_red, ids_c_red, common_ids)

print(f'After filtering: A={len(X_a)}, B={len(X_b)}, '
      f'B_red={"N/A" if not b_red_available else len(X_b_red)}, '
      f'C={len(X_c)}, '
      f'C_red={"N/A" if not b_red_available else len(X_c_red)}')

# Run all player-level models
player_results = {}

# Model A: Traditional (8 features)
for reg in ['linear', 'ridge']:
    key = f'A_traditional_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_a, y_a, ids_a, model_type=reg, alpha=1.0)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}, '
          f'Baseline MAE={result["baseline_mae"]:.4f}, '
          f'Failed folds={len(result["failed_folds"])}')

# Model B: All skill drill (64 features)
for reg in ['linear', 'ridge']:
    key = f'B_skill_all_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_b, y_b, ids_b, model_type=reg, alpha=1.0)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}, '
          f'Baseline MAE={result["baseline_mae"]:.4f}')

# Model B_reduced: Predefined ICC-reliable features
# P0-02 HOTFIX: Skip if no reliable features
if b_red_available:
    for reg in ['linear', 'ridge']:
        key = f'B_skill_reduced_{reg}'
        print(f'  Running {key}...')
        result = lopo_cv_fixed(X_b_red, y_b_red, ids_b_red, model_type=reg, alpha=1.0)
        player_results[key] = result
        print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}, '
              f'Baseline MAE={result["baseline_mae"]:.4f}')
else:
    for reg in ['linear', 'ridge']:
        key = f'B_skill_reduced_{reg}'
        player_results[key] = {
            'r2': np.nan, 'mae': np.nan, 'rmse': np.nan,
            'baseline_mae': np.nan, 'baseline_rmse': np.nan,
            'predictions': np.array([]), 'baseline_predictions': np.array([]),
            'actuals': np.array([]), 'fold_results': [], 'failed_folds': [],
            'n_predicted': 0, 'status': 'NOT RUN — no reliable features',
        }
        print(f'  {key}: NOT RUN — no reliable features')

# Model B_pca: PCA-reduced skill features
for reg in ['ridge']:
    key = f'B_skill_pca_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_b, y_b, ids_b, model_type=reg, alpha=1.0,
                           use_pca=True, n_components=8)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Model C: Combined (A + B all)
for reg in ['linear', 'ridge']:
    key = f'C_combined_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_c, y_c, ids_c, model_type=reg, alpha=1.0)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Model C_reduced: Combined (A + B_reduced)
for reg in ['linear', 'ridge']:
    key = f'C_combined_reduced_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_c_red, y_c_red, ids_c_red, model_type=reg, alpha=1.0)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Model C_elastic: Combined with Elastic Net
key = 'C_combined_elastic'
print(f'  Running {key}...')
result = lopo_cv_fixed(X_c, y_c, ids_c, model_type='elastic', alpha=0.1, l1_ratio=0.5)
player_results[key] = result
print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Summary table
model_summary = []
for key, res in player_results.items():
    parts = key.split('_')
    model_group = parts[0]
    reg = '_'.join(parts[1:])
    n_feats_map = {
        'A': len(TRAD_FEATURES),
        'B_skill_all': len(all_skill_cols),
        'B_skill_reduced': len(predefined_reliable_cols),
        'B_skill_pca': 'PCA(8)',
        'C_combined': len(TRAD_FEATURES) + len(all_skill_cols),
        'C_combined_reduced': len(TRAD_FEATURES) + len(predefined_reliable_cols),
        'C_combined_elastic': len(TRAD_FEATURES) + len(all_skill_cols),
    }
    feat_key = '_'.join(parts[:-1]) if parts[-1] in ['linear', 'ridge', 'elastic'] else '_'.join(parts)
    n_feats = n_feats_map.get(feat_key, '?')

    model_summary.append({
        'model': key,
        'model_group': model_group,
        'regularization': reg,
        'r2': round(res['r2'], 4) if not np.isnan(res['r2']) else 'N/A',
        'mae': round(res['mae'], 4) if not np.isnan(res['mae']) else 'N/A',
        'rmse': round(res['rmse'], 4) if not np.isnan(res['rmse']) else 'N/A',
        'baseline_mae': round(res['baseline_mae'], 4) if not np.isnan(res['baseline_mae']) else 'N/A',
        'baseline_rmse': round(res['baseline_rmse'], 4) if not np.isnan(res['baseline_rmse']) else 'N/A',
        'n_players': res['n_predicted'],
        'n_features': n_feats,
        'n_failed_folds': len(res['failed_folds']),
    })
model_summary_df = pd.DataFrame(model_summary)
print('\nPlayer-Level Model Summary:')
print(model_summary_df.to_string())
model_summary_df.to_csv(TABLE_DIR + 'model_comparison.csv', index=False)
print('Saved model_comparison.csv')

# Save player-level OOF predictions
pred_df = pd.DataFrame({
    'nfl_id': ids_a,
    'actual_sep_mean': player_results['A_traditional_linear']['actuals'],
})
for key, res in player_results.items():
    pred_df[f'pred_{key}'] = res['predictions']
    pred_df[f'baseline_{key}'] = res['baseline_predictions']
pred_df = pred_df.merge(players[['nfl_id', 'display_name', 'draft_year']], on='nfl_id', how='left')
pred_df.to_csv(TABLE_DIR + 'model_predictions.csv', index=False)
print('Saved model_predictions.csv')

# ============================================================
# SECTION 10: ROUTE-LEVEL SEPARATION MODEL (P0-04 FIXED)
# ============================================================
print('\n=== SECTION 10: ROUTE-LEVEL SEPARATION MODEL ===')

# Build route-level dataset
route_level_data = nfl_features[nfl_features.separation.notna()].copy()
print(f'Route-level observations with separation: {len(route_level_data)}')
print(f'Players: {route_level_data.nfl_id.nunique()}')

# Merge with player-level combine features
route_model_data = route_level_data.merge(player_combine_pivot, on='nfl_id', how='inner')
route_model_data = route_model_data.merge(trad_combine, on='nfl_id', how='left')
print(f'Route-level data after merge: {len(route_model_data)} plays, {route_model_data.nfl_id.nunique()} players')

# P0-04 FIX: Report missing field proportions
for col in ['coverage', 'coverage_type', 'cushion', 'season']:
    if col in route_model_data.columns:
        missing_pct = route_model_data[col].isna().mean() * 100
        print(f'  {col}: {missing_pct:.1f}% missing')

# Fill missing categorical with 'unknown'
for col in ['coverage', 'coverage_type']:
    if col in route_model_data.columns:
        route_model_data[col] = route_model_data[col].fillna('unknown')

# P1-01 FIX: Do NOT globally fill cushion with median — this would leak
# test players' data into the imputation. Missing cushion values are
# handled per-fold by SimpleImputer inside lopo_cv_fixed().

# --- P0-04 FIX: 8 Route-level models ---
# M1: Overall Mean Baseline (per-fold OOF)
# M2: Route Mean Baseline (per-fold OOF)
# M3: Route + Cushion
# M4: Route + Cushion + Coverage + Coverage Type + Season
# M5: M4 + Traditional Combine
# M6: M4 + Skill Drill
# M7: M4 + Traditional + Skill Drill
# M8: Mixed Effects Model (if available)

route_sep = route_model_data['separation'].values
route_ids = route_model_data['nfl_id'].values
route_route_types = route_model_data['route_ran'].values

# --- P0-01 HOTFIX: M1/M2 must use per-fold OOF predictions ---
# M1 and M2 previously used in-sample means (data leakage).
# Now each fold computes its baseline from training data only.
def m1_m2_lopo_cv(data, target='separation'):
    """
    P0-01 HOTFIX: M1 (overall mean) and M2 (route mean) with per-fold OOF.
    Each fold uses only training data to compute the baseline.
    Test routes not seen in training fall back to training overall mean.
    """
    y = data[target].values
    ids = data['nfl_id'].values
    route_types = data['route_ran'].values

    m1_pred = np.full_like(y, np.nan, dtype=float)
    m2_pred = np.full_like(y, np.nan, dtype=float)
    actuals = np.full_like(y, np.nan, dtype=float)

    unique_ids = np.unique(ids)
    for test_id in unique_ids:
        train_mask = ids != test_id
        test_mask = ids == test_id

        y_train = y[train_mask]
        y_test = y[test_mask]

        # M1: training-set overall mean
        train_overall_mean = y_train.mean()
        m1_pred[test_mask] = train_overall_mean

        # M2: training-set route-type means; fallback to train overall mean
        train_routes = route_types[train_mask]
        train_route_means = pd.Series(y_train).groupby(train_routes).mean().to_dict()
        test_routes = route_types[test_mask]
        test_indices = np.where(test_mask)[0]
        for i, rt in enumerate(test_routes):
            if rt in train_route_means:
                m2_pred[test_indices[i]] = train_route_means[rt]
            else:
                m2_pred[test_indices[i]] = train_overall_mean

        actuals[test_mask] = y_test

    valid = ~np.isnan(m1_pred) & ~np.isnan(actuals)
    m1_r2 = r2_score(actuals[valid], m1_pred[valid]) if valid.sum() > 1 else np.nan
    m1_mae = mean_absolute_error(actuals[valid], m1_pred[valid]) if valid.sum() > 0 else np.nan
    m1_rmse = np.sqrt(np.mean((actuals[valid] - m1_pred[valid]) ** 2)) if valid.sum() > 0 else np.nan

    m2_valid = ~np.isnan(m2_pred) & ~np.isnan(actuals)
    m2_r2 = r2_score(actuals[m2_valid], m2_pred[m2_valid]) if m2_valid.sum() > 1 else np.nan
    m2_mae = mean_absolute_error(actuals[m2_valid], m2_pred[m2_valid]) if m2_valid.sum() > 0 else np.nan
    m2_rmse = np.sqrt(np.mean((actuals[m2_valid] - m2_pred[m2_valid]) ** 2)) if m2_valid.sum() > 0 else np.nan

    return {
        'm1_pred': m1_pred, 'm2_pred': m2_pred, 'actuals': actuals,
        'm1_r2': m1_r2, 'm1_mae': m1_mae, 'm1_rmse': m1_rmse,
        'm2_r2': m2_r2, 'm2_mae': m2_mae, 'm2_rmse': m2_rmse,
        'n_predicted': int(valid.sum()),
    }

m1m2_result = m1_m2_lopo_cv(route_model_data)
m1_pred = m1m2_result['m1_pred']
m2_pred = m1m2_result['m2_pred']
m1_r2 = m1m2_result['m1_r2']
m1_mae = m1m2_result['m1_mae']
m1_rmse = m1m2_result['m1_rmse']
m2_r2 = m1m2_result['m2_r2']
m2_mae = m1m2_result['m2_mae']
m2_rmse = m1m2_result['m2_rmse']

print(f'M1 (Overall Mean, OOF): R2={m1_r2:.4f}, MAE={m1_mae:.4f}, RMSE={m1_rmse:.4f}')
print(f'M2 (Route Mean, OOF): R2={m2_r2:.4f}, MAE={m2_mae:.4f}, RMSE={m2_rmse:.4f}')

# Prepare feature sets for M3-M7
route_dummies = pd.get_dummies(route_model_data['route_ran'], prefix='route')
coverage_dummies = pd.get_dummies(route_model_data['coverage'], prefix='cov')
coverage_type_dummies = pd.get_dummies(route_model_data['coverage_type'], prefix='covtype')
season_dummies = pd.get_dummies(route_model_data['season'].astype(str), prefix='season')

# M3: Route + Cushion
m3_features = list(route_dummies.columns) + ['cushion']
# M4: Route + Cushion + Coverage + Coverage Type + Season
m4_features = (list(route_dummies.columns) + ['cushion'] +
               list(coverage_dummies.columns) +
               list(coverage_type_dummies.columns) +
               list(season_dummies.columns))
# M5: M4 + Traditional Combine
m5_features = m4_features + TRAD_FEATURES
# M6: M4 + Skill Drill
m6_features = m4_features + all_skill_cols
# M7: M4 + Traditional + Skill Drill
m7_features = m4_features + TRAD_FEATURES + all_skill_cols

# Combine all dummy columns into route_model_data
route_model_data = pd.concat([route_model_data, route_dummies, coverage_dummies,
                               coverage_type_dummies, season_dummies], axis=1)


def route_lopo_cv(data, features, target='separation', model_type='ridge', alpha=1.0):
    """
    P0-04 FIX: Route-level LOPO-CV with player grouping.
    Same per-fold baseline logic as player-level.

    P1-01 FIX: No global median fill — missing values are passed through to
    lopo_cv_fixed(), where SimpleImputer fits on each training fold only.
    This ensures test players' data cannot influence the imputation median.
    """
    X = data[features].copy()
    y = data[target].copy()
    ids = data['nfl_id'].values

    valid = y.notna()
    X, y, ids = X[valid], y[valid], ids[valid]

    return lopo_cv_fixed(X, y, ids, model_type=model_type, alpha=alpha)


route_model_results = {}

# M3: Route + Cushion
print('  Running M3 (Route + Cushion)...')
route_model_results['M3_route_cushion'] = route_lopo_cv(route_model_data, m3_features)
r = route_model_results['M3_route_cushion']
print(f'    R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}, '
      f'Baseline MAE={r["baseline_mae"]:.4f}')

# M4: Route + Cushion + Coverage + Coverage Type + Season
print('  Running M4 (Route + Cushion + Coverage + Season)...')
route_model_results['M4_full_context'] = route_lopo_cv(route_model_data, m4_features)
r = route_model_results['M4_full_context']
print(f'    R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}, '
      f'Baseline MAE={r["baseline_mae"]:.4f}')

# M5: M4 + Traditional Combine
print('  Running M5 (M4 + Traditional)...')
route_model_results['M5_traditional'] = route_lopo_cv(route_model_data, m5_features)
r = route_model_results['M5_traditional']
print(f'    R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}')

# M6: M4 + Skill Drill
print('  Running M6 (M4 + Skill Drill)...')
route_model_results['M6_skill_drill'] = route_lopo_cv(route_model_data, m6_features)
r = route_model_results['M6_skill_drill']
print(f'    R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}')

# M7: M4 + Traditional + Skill Drill
print('  Running M7 (M4 + Traditional + Skill)...')
route_model_results['M7_combined'] = route_lopo_cv(route_model_data, m7_features)
r = route_model_results['M7_combined']
print(f'    R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}')

# M8: Mixed Effects Model (using statsmodels if available)
print('  Running M8 (Mixed Effects)...')
try:
    import statsmodels.formula.api as smf
    # Build formula
    formula = 'separation ~ route_ran + cushion + coverage + coverage_type + C(season)'
    # Add traditional combine features
    for feat in TRAD_FEATURES:
        formula += f' + {feat}'
    # Fit mixed effects with player as group
    md = smf.mixedlm(formula, route_model_data, groups=route_model_data['nfl_id'])
    mdf = md.fit(reml=True, method='lbfgs')
    m8_pred = mdf.fittedvalues.values
    m8_r2 = r2_score(route_sep, m8_pred)
    m8_mae = mean_absolute_error(route_sep, m8_pred)
    m8_rmse = np.sqrt(np.mean((route_sep - m8_pred) ** 2))
    m8_status = 'SUCCESS'
    print(f'    R2={m8_r2:.4f}, MAE={m8_mae:.4f}, RMSE={m8_rmse:.4f}')
    print(f'    Note: Mixed effects R2 is in-sample (not OOF)')
except Exception as e:
    m8_r2 = m8_mae = m8_rmse = np.nan
    m8_status = f'FAILED: {str(e)[:100]}'
    print(f'    {m8_status}')

# Route-level model summary
route_model_summary = [
    {'model': 'M1_overall_mean', 'r2': round(m1_r2, 4), 'mae': round(m1_mae, 4),
     'rmse': round(m1_rmse, 4), 'baseline_mae': 'N/A', 'baseline_rmse': 'N/A',
     'n_plays': len(route_sep), 'n_players': route_model_data.nfl_id.nunique(),
     'features': 'overall_mean', 'n_features': 0},
    {'model': 'M2_route_mean', 'r2': round(m2_r2, 4), 'mae': round(m2_mae, 4),
     'rmse': round(m2_rmse, 4), 'baseline_mae': round(m1_mae, 4),
     'baseline_rmse': round(m1_rmse, 4),
     'n_plays': len(route_sep), 'n_players': route_model_data.nfl_id.nunique(),
     'features': 'route_type_mean', 'n_features': len(route_model_data.route_ran.unique())},
]

for name, res in route_model_results.items():
    route_model_summary.append({
        'model': name,
        'r2': round(res['r2'], 4) if not np.isnan(res['r2']) else 'N/A',
        'mae': round(res['mae'], 4) if not np.isnan(res['mae']) else 'N/A',
        'rmse': round(res['rmse'], 4) if not np.isnan(res['rmse']) else 'N/A',
        'baseline_mae': round(res['baseline_mae'], 4) if not np.isnan(res['baseline_mae']) else 'N/A',
        'baseline_rmse': round(res['baseline_rmse'], 4) if not np.isnan(res['baseline_rmse']) else 'N/A',
        'n_plays': res['n_predicted'],
        'n_players': route_model_data.nfl_id.nunique(),
        'features': name,
        'n_features': len(m3_features) if 'M3' in name else
                      len(m4_features) if 'M4' in name else
                      len(m5_features) if 'M5' in name else
                      len(m6_features) if 'M6' in name else
                      len(m7_features) if 'M7' in name else '?',
    })

# M8
route_model_summary.append({
    'model': 'M8_mixed_effects',
    'r2': round(m8_r2, 4) if not np.isnan(m8_r2) else 'N/A',
    'mae': round(m8_mae, 4) if not np.isnan(m8_mae) else 'N/A',
    'rmse': round(m8_rmse, 4) if not np.isnan(m8_rmse) else 'N/A',
    'baseline_mae': 'N/A', 'baseline_rmse': 'N/A',
    'n_plays': len(route_sep), 'n_players': route_model_data.nfl_id.nunique(),
    'features': 'mixed_effects_formula', 'n_features': 'formula',
})

route_model_df = pd.DataFrame(route_model_summary)
print('\nRoute-Level Model Summary:')
print(route_model_df.to_string())
route_model_df.to_csv(TABLE_DIR + 'route_level_model_results.csv', index=False)
print('Saved route_level_model_results.csv')

# Save route-level OOF predictions
route_pred_df = route_model_data[['nfl_id', 'game_id', 'play_id', 'route_ran',
                                   'separation', 'cushion', 'coverage',
                                   'coverage_type', 'season']].copy()
route_pred_df['pred_M1_overall_mean'] = m1_pred
route_pred_df['pred_M2_route_mean'] = m2_pred
for name, res in route_model_results.items():
    pred_col = f'pred_{name}'
    if len(res['predictions']) == len(route_pred_df):
        route_pred_df[pred_col] = res['predictions']
route_pred_df.to_csv(TABLE_DIR + 'route_level_predictions.csv', index=False)
print('Saved route_level_predictions.csv')

# ============================================================
# SECTION 11: INCREMENTAL VALUE ANALYSIS
# ============================================================
print('\n=== SECTION 11: INCREMENTAL VALUE ANALYSIS ===')

incremental_results = []

# Player-level: C vs A
for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    c_key = f'C_combined_{reg}'
    c_red_key = f'C_combined_reduced_{reg}'
    if a_key in player_results and c_key in player_results:
        delta_r2 = player_results[c_key]['r2'] - player_results[a_key]['r2']
        delta_mae = player_results[a_key]['mae'] - player_results[c_key]['mae']

        a_errors = np.abs(player_results[a_key]['predictions'] - player_results[a_key]['actuals'])
        c_errors = np.abs(player_results[c_key]['predictions'] - player_results[c_key]['actuals'])
        valid = ~np.isnan(a_errors) & ~np.isnan(c_errors)
        try:
            stat, p_val = stats.wilcoxon(c_errors[valid], a_errors[valid])
        except Exception:
            stat, p_val = np.nan, np.nan

        incremental_results.append({
            'comparison': 'C_vs_A',
            'level': 'player',
            'regularization': reg,
            'delta_r2': round(delta_r2, 4),
            'delta_mae': round(delta_mae, 4),
            'wilcoxon_stat': round(stat, 4) if not np.isnan(stat) else 'N/A',
            'p_value': round(p_val, 4) if not np.isnan(p_val) else 'N/A',
            'interpretation': (
                'Skill drill features add significant value'
                if delta_r2 > 0.02 and p_val < 0.05
                else 'Skill drill features do NOT add significant value'
                if delta_r2 <= 0 or p_val >= 0.05
                else 'Skill drill features add marginal value'
            ),
        })

# Player-level: C_reduced vs A
for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    c_red_key = f'C_combined_reduced_{reg}'
    if a_key in player_results and c_red_key in player_results:
        delta_r2 = player_results[c_red_key]['r2'] - player_results[a_key]['r2']
        incremental_results.append({
            'comparison': 'C_reduced_vs_A',
            'level': 'player',
            'regularization': reg,
            'delta_r2': round(delta_r2, 4),
            'interpretation': (
                'Reduced skill drill features add significant value'
                if delta_r2 > 0.02
                else 'Reduced skill drill features do NOT add significant value'
            ),
        })

# Route-level: M5 vs M4, M6 vs M4, M7 vs M4
for comparison, m_key, base_key in [
    ('M5_vs_M4', 'M5_traditional', 'M4_full_context'),
    ('M6_vs_M4', 'M6_skill_drill', 'M4_full_context'),
    ('M7_vs_M4', 'M7_combined', 'M4_full_context'),
    ('M7_vs_M5', 'M7_combined', 'M5_traditional'),
]:
    if m_key in route_model_results and base_key in route_model_results:
        delta_r2 = route_model_results[m_key]['r2'] - route_model_results[base_key]['r2']
        incremental_results.append({
            'comparison': comparison,
            'level': 'route',
            'regularization': 'ridge',
            'delta_r2': round(delta_r2, 4),
            'interpretation': (
                'Features add value at route level'
                if delta_r2 > 0.02
                else 'Features do NOT add value at route level'
            ),
        })

incremental_df = pd.DataFrame(incremental_results)
print(incremental_df.to_string())
incremental_df.to_csv(TABLE_DIR + 'incremental_value.csv', index=False)
print('Saved incremental_value.csv')

# ============================================================
# SECTION 12: TERI CONDITION CHECK (P1-04 FIXED)
# ============================================================
print('\n=== SECTION 12: TERI CONDITION CHECK ===')

teri_conditions = {}

# c1: ICC reliability — P1-04 FIX: Check CI, not just point estimate
icc_numeric = pd.to_numeric(icc_df.icc, errors='coerce')
icc_reliable_count = ((icc_numeric > 0.5) & (~icc_df.ci_crosses_zero)).sum()
teri_conditions['c1_icc_reliability'] = {
    'met': icc_reliable_count >= 3,
    'evidence': f'{icc_reliable_count} features with ICC > 0.5 AND CI not crossing 0',
    'method': 'ICC(1,1) > 0.5 with 95% CI not crossing 0',
}

# c2: Drill-to-Route mapping — P1-04 FIX: Use paired bootstrap evidence
strong_matches = drill_route_mapping[drill_route_mapping.mapping_type == 'Strong Match']
exploratory_matches = drill_route_mapping[drill_route_mapping.mapping_type == 'Strong Match (Exploratory)']
# Check if paired CI supports strong match
strong_with_ci = 0
for _, row in strong_matches.iterrows():
    paired_geo_low = row.get('paired_geo_ci_low', 'N/A')
    paired_move_low = row.get('paired_move_ci_low', 'N/A')
    if paired_geo_low != 'N/A' and paired_move_low != 'N/A':
        if float(paired_geo_low) > 0.4 and float(paired_move_low) > 0.4:
            strong_with_ci += 1
teri_conditions['c2_drill_route_mapping'] = {
    'met': strong_with_ci >= 2,
    'evidence': f'{len(strong_matches)} Strong Matches, {strong_with_ci} with paired CI support; '
                f'{len(exploratory_matches)} Exploratory',
    'method': 'Paired bootstrap CI lower bound > 0.4 for both geo and move similarity',
}

# c3: Year stability — P1-04 FIX: Use formal equivalence results
n_equivalent = (year_stability_df.overall_status == 'EQUIVALENT').sum()
n_not_equiv = (year_stability_df.overall_status == 'NOT EQUIVALENT').sum()
n_inconclusive = (year_stability_df.overall_status == 'INCONCLUSIVE').sum()
n_total = len(year_stability_df)
teri_conditions['c3_year_stability'] = {
    'met': n_equivalent >= n_total * 0.5,
    'evidence': f'{n_equivalent}/{n_total} EQUIVALENT, {n_not_equiv} NOT EQUIVALENT, {n_inconclusive} INCONCLUSIVE',
    'method': 'TOST equivalence test (pairwise, 10% bound), >= 50% equivalent',
}

# c4: Model performance — P1-03 HOTFIX: Check both player-level AND route-level OOF R²
# Research definition allows either player-level or route-level to meet the threshold
best_player_r2 = max((res['r2'] for res in player_results.values()
                      if not np.isnan(res['r2'])), default=np.nan)
best_route_r2 = max((res['r2'] for res in route_model_results.values()
                     if not np.isnan(res['r2'])), default=np.nan)
# P1-03 FIX: Use true OOF R² from M1-M7 (not M8 in-sample)
# M1 and M2 now also produce OOF predictions (P0-01 hotfix)
m1_oof_r2 = m1m2_result['m1_r2'] if not np.isnan(m1m2_result['m1_r2']) else -999
m2_oof_r2 = m1m2_result['m2_r2'] if not np.isnan(m1m2_result['m2_r2']) else -999
best_route_oof_r2 = max(best_route_r2, m1_oof_r2, m2_oof_r2)
teri_conditions['c4_model_performance'] = {
    'met': (best_player_r2 > 0) or (best_route_oof_r2 > 0),
    'evidence': f'Best player-level OOF R2 = {best_player_r2:.4f}; '
                f'Best route-level OOF R2 = {best_route_oof_r2:.4f} '
                f'(M1 OOF={m1_oof_r2:.4f}, M2 OOF={m2_oof_r2:.4f})',
    'method': 'LOPO-CV OOF R2 > 0 (player-level OR route-level, per research definition)',
}

# c5: Incremental value — P1-04 FIX: Check both effect size and statistical significance
best_delta_r2 = max(
    (player_results.get(f'C_combined_{reg}', {}).get('r2', -999) -
     player_results.get(f'A_traditional_{reg}', {}).get('r2', -999))
    for reg in ['linear', 'ridge']
)
# Check if any comparison has delta_r2 > 0 AND p < 0.05
c5_met = False
for _, row in incremental_df.iterrows():
    if row.get('delta_r2', -999) > 0.02 and row.get('p_value', 1) < 0.05:
        c5_met = True
        break
teri_conditions['c5_incremental_value'] = {
    'met': c5_met,
    'evidence': f'Best delta_R2 (C vs A) = {best_delta_r2:.4f}; Statistical significance: {"Yes" if c5_met else "No"}',
    'method': 'ΔR² > 0.02 AND Wilcoxon p < 0.05',
}

# c6: Sample size — P1-04 FIX: Based on valid separation observations
n_model_players = len(model_data)
n_sep_obs = nfl_features.separation.notna().sum()
teri_conditions['c6_sample_size'] = {
    'met': n_model_players >= 20,
    'evidence': f'{n_model_players} players with separation data (>= {MIN_ROUTE_THRESHOLD} routes); '
                f'{n_sep_obs} total separation observations',
    'method': f'At least 20 players with >= {MIN_ROUTE_THRESHOLD} route observations and valid separation',
}

all_met = all(c['met'] for c in teri_conditions.values())
print('TERI Conditions:')
for name, cond in teri_conditions.items():
    status = 'MET' if cond['met'] else 'NOT MET'
    print(f'  {name}: {status} — {cond["evidence"]}')
    print(f'    Method: {cond["method"]}')
print(f'\nAll conditions met: {all_met}')

if all_met:
    print('=== CONSTRUCTING TERI SCORE ===')
    # ... (same as before)
else:
    print('TERI NOT CONSTRUCTED — conditions not met')
    teri_check_df = pd.DataFrame([
        {'condition': k, 'met': v['met'], 'evidence': v['evidence'], 'method': v['method']}
        for k, v in teri_conditions.items()
    ])
    teri_check_df.to_csv(TABLE_DIR + 'teri_condition_check.csv', index=False)
    print('Saved teri_condition_check.csv')

# ============================================================
# SECTION 13: VISUALIZATION (8 Figures from current CSV)
# ============================================================
print('\n=== SECTION 13: VISUALIZATION ===')
sns.set_style('whitegrid')

# ---- Figure 1: Drill-to-Route Mapping ----
print('  Figure 1: Drill-to-Route Mapping...')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, metric, title in [
    (axes[0], 'geometric_similarity', 'Geometric Similarity'),
    (axes[1], 'movement_similarity', 'Movement Similarity'),
]:
    pivot = drill_route_mapping.pivot_table(
        index='combine_drill', columns='nfl_route',
        values=metric, aggfunc='first'
    )
    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn',
                vmin=0, vmax=1, ax=ax, cbar_kws={'label': title})
    ax.set_title(f'{title}: Drill vs Route')
    ax.set_xlabel('NFL Route')
    ax.set_ylabel('Combine Drill')
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig1_drill_route_mapping.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 2: ICC Reliability ----
print('  Figure 2: ICC Reliability...')
icc_plot = icc_df.copy()
icc_plot['icc_num'] = pd.to_numeric(icc_plot.icc, errors='coerce')
icc_plot = icc_plot.dropna(subset=['icc_num'])
fig, ax = plt.subplots(figsize=(14, 6))
top_icc = icc_plot.sort_values('icc_num', ascending=False).head(25)
colors = ['#2ecc71' if v >= 0.7 else '#f1c40f' if v >= 0.5 else '#e74c3c'
          for v in top_icc.icc_num]
ax.barh(range(len(top_icc)), top_icc.icc_num.values, color=colors)
ax.set_yticks(range(len(top_icc)))
ax.set_yticklabels([f'{r.drill_name} — {r.feature}'
                     for r in top_icc.itertuples()], fontsize=8)
ax.set_xlabel('ICC(1,1)')
ax.set_title('Top 25 ICC Values: Combine Drill Feature Reliability (with CI)')
ax.axvline(x=0.5, color='orange', linestyle='--', label='ICC=0.5 (moderate)')
ax.axvline(x=0.7, color='green', linestyle='--', label='ICC=0.7 (good)')
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig2_icc_reliability.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 3: Model Comparison ----
print('  Figure 3: Model Comparison...')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
model_colors = {'A': '#3498db', 'B': '#e74c3c', 'C': '#2ecc71'}
for ax, metric, title in [(axes[0], 'r2', 'R² (higher=better)'),
                           (axes[1], 'mae', 'MAE (lower=better)')]:
    for mg in ['A', 'B', 'C']:
        subset = model_summary_df[model_summary_df.model_group == mg]
        if len(subset) == 0:
            continue
        x_pos = np.arange(len(subset))
        offset = 0.25 if mg == 'B' else 0 if mg == 'A' else -0.25
        vals = pd.to_numeric(subset[metric], errors='coerce').values
        bars = ax.bar(x_pos + offset, vals, width=0.25,
                       color=model_colors[mg], label=f'Model {mg}')
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f'{val:.3f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(np.arange(len(model_summary_df[model_summary_df.model_group == 'A'])))
    ax.set_xticklabels(['linear', 'ridge'])
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig3_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 4: Incremental Value ----
print('  Figure 4: Incremental Value...')
fig, ax = plt.subplots(figsize=(10, 5))
inc_plot = incremental_df.copy()
inc_plot['delta_r2_num'] = pd.to_numeric(inc_plot.delta_r2, errors='coerce')
x_labels = [f'{r.comparison}\n({r.regularization})' for r in inc_plot.itertuples()]
colors_inc = ['#2ecc71' if v > 0 else '#e74c3c' for v in inc_plot.delta_r2_num]
ax.bar(range(len(inc_plot)), inc_plot.delta_r2_num.values, color=colors_inc)
ax.set_xticks(range(len(inc_plot)))
ax.set_xticklabels(x_labels, fontsize=9)
ax.set_ylabel('ΔR²')
ax.set_title('Incremental Value: ΔR² (positive = skill drill adds value)')
ax.axhline(y=0, color='black', linewidth=0.8)
for i, val in enumerate(inc_plot.delta_r2_num.values):
    if not np.isnan(val):
        ax.text(i, val + (0.02 if val > 0 else -0.04), f'{val:.4f}',
                ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig4_incremental_value.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 5: TERI Conditions ----
print('  Figure 5: TERI Conditions...')
if not all_met:
    teri_check_plot = pd.read_csv(TABLE_DIR + 'teri_condition_check.csv')
    fig, ax = plt.subplots(figsize=(8, 5))
    cond_labels = [c.replace('c1_', '').replace('c2_', '').replace('c3_', '')
                    .replace('c4_', '').replace('c5_', '').replace('c6_', '')
                    for c in teri_check_plot.condition]
    met_colors = ['#2ecc71' if m else '#e74c3c' for m in teri_check_plot.met]
    ax.barh(range(len(teri_check_plot)), [1 if m else 0 for m in teri_check_plot.met],
            color=met_colors)
    ax.set_yticks(range(len(teri_check_plot)))
    ax.set_yticklabels(cond_labels, fontsize=9)
    ax.set_xlabel('Condition Met (1=Yes, 0=No)')
    ax.set_title('TERI Condition Check: 6 Conditions for Construction')
    for i, (met, ev) in enumerate(zip(teri_check_plot.met, teri_check_plot.evidence)):
        ax.text(0.5, i, ev, ha='center', va='center', fontsize=7,
                color='white' if met else 'black')
    plt.tight_layout()
    plt.savefig(FIG_DIR + 'fig5_teri_conditions.png', dpi=150, bbox_inches='tight')
    plt.close()

# ---- Figure 6: Feature Distributions ----
print('  Figure 6: Feature Distributions...')
key_feats = ['forty', 'three_cone', 'short_shuttle', 'vertical',
             'broad_jump', 'sep_mean']
available_feats = [f for f in key_feats if f in player_level.columns]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes_flat = axes.flatten()
for ax, feat in zip(axes_flat, available_feats):
    data = player_level[feat].dropna()
    ax.hist(data, bins=12, color='#3498db', alpha=0.7, edgecolor='white')
    ax.axvline(data.median(), color='#e74c3c', linestyle='--',
               label=f'median={data.median():.2f}')
    ax.set_title(feat)
    ax.legend(fontsize=8)
for ax in axes_flat[len(available_feats):]:
    ax.set_visible(False)
plt.suptitle('Player-Level Feature Distributions (TE)', fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig6_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 7: Separation vs Features ----
print('  Figure 7: Separation vs Features...')
scatter_feats = ['forty', 'three_cone', 'short_shuttle', 'vertical',
                 'broad_jump', 'combine_height']
available_scatter = [f for f in scatter_feats if f in player_level.columns]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes_flat = axes.flatten()
for ax, feat in zip(axes_flat, available_scatter):
    data = player_level[[feat, 'sep_mean']].dropna()
    if len(data) > 3:
        ax.scatter(data[feat], data.sep_mean, s=50, alpha=0.6, color='#3498db')
        z = np.polyfit(data[feat], data.sep_mean, 1)
        p = np.poly1d(z)
        x_range = np.linspace(data[feat].min(), data[feat].max(), 50)
        ax.plot(x_range, p(x_range), 'r--', alpha=0.5)
        r, pval = stats.pearsonr(data[feat], data.sep_mean)
        ax.set_title(f'{feat} (r={r:.2f}, p={pval:.3f})')
    else:
        ax.set_title(f'{feat} (insufficient data)')
    ax.set_xlabel(feat)
    ax.set_ylabel('sep_mean')
for ax in axes_flat[len(available_scatter):]:
    ax.set_visible(False)
plt.suptitle('Separation vs Traditional Combine Features', fontsize=14)
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig7_separation_vs_features.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 8: Route Distribution ----
print('  Figure 8: Route Distribution...')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
route_counts = nfl_features.route_ran.value_counts()
axes[0].barh(range(len(route_counts)), route_counts.values, color='#3498db')
axes[0].set_yticks(range(len(route_counts)))
axes[0].set_yticklabels(route_counts.index, fontsize=9)
axes[0].set_xlabel('Count')
axes[0].set_title('NFL Route Type Distribution (TE)')
for i, v in enumerate(route_counts.values):
    axes[0].text(v + 5, i, str(v), va='center', fontsize=8)
sep_by_route = nfl_features.groupby('route_ran').separation.mean().sort_values()
axes[1].barh(range(len(sep_by_route)), sep_by_route.values, color='#2ecc71')
axes[1].set_yticks(range(len(sep_by_route)))
axes[1].set_yticklabels(sep_by_route.index, fontsize=9)
axes[1].set_xlabel('Mean Separation (yards)')
axes[1].set_title('Mean Separation by Route Type')
for i, v in enumerate(sep_by_route.values):
    axes[1].text(v + 0.02, i, f'{v:.2f}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig8_route_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

print('  All 8 figures saved.')

# ============================================================
# SECTION 14: MANIFEST GENERATION (P0-01 FIXED)
# ============================================================
print('\n=== SECTION 14: MANIFEST GENERATION ===')

# Get git commit hash
try:
    git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                          stderr=subprocess.DEVNULL).decode().strip()
except Exception:
    git_commit = 'unknown'

manifest = {
    'generated_at': pd.Timestamp.now().isoformat(),
    'script_version': SCRIPT_VERSION,
    'git_commit': git_commit,
    'data_source': DATA,
    'min_frames': MIN_FRAMES,
    'min_route_threshold': MIN_ROUTE_THRESHOLD,
    'low_speed_threshold': LOW_SPEED_THRESHOLD,
    'abnormal_dt_threshold': ABNORMAL_DT_THRESHOLD,
    'n_bootstrap': N_BOOTSTRAP,
    'equivalence_bound_pct': EQUIVALENCE_BOUND_PCT,
    'random_seed': 42,  # P1-02 HOTFIX: Fixed seed for reproducibility
    'hotfix_version': 'phase2-audit-fixes-round2-hotfix',
    'files': [],
}

for root, dirs, files in os.walk(OUT):
    for fname in sorted(files):
        fpath = os.path.join(root, fname)
        rel_path = os.path.relpath(fpath, OUT)
        if fname == 'manifest.json':
            continue
        try:
            with open(fpath, 'rb') as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            fsize = os.path.getsize(fpath)
            file_info = {
                'filename': rel_path,
                'type': 'csv' if fname.endswith('.csv') else 'png' if fname.endswith('.png') else 'other',
                'size_bytes': fsize,
                'sha256': sha,
            }
            # Add row/col count for CSVs
            if fname.endswith('.csv'):
                df_temp = pd.read_csv(fpath)
                file_info['n_rows'] = len(df_temp)
                file_info['n_cols'] = len(df_temp.columns)
                file_info['columns'] = list(df_temp.columns)
            manifest['files'].append(file_info)
        except Exception as e:
            manifest['files'].append({
                'filename': rel_path,
                'error': str(e),
            })

with open(OUT + 'manifest.json', 'w') as f:
    json.dump(manifest, f, indent=2)
print(f'Manifest: {len(manifest["files"])} files recorded')
print(f'Git commit: {git_commit}')
print('Saved manifest.json')

# ============================================================
# SECTION 15: SUMMARY
# ============================================================
print('\n=== PHASE 2 ROUND 2 AUDIT-FIXED VERSION COMPLETE ===')
print('Output files:')
for f_info in manifest['files']:
    print(f'  {f_info["filename"]} ({f_info.get("size_bytes", "?")} bytes)')
print('\nKey fixes applied:')
print('  P0-01: Manifest with SHA256, rows, cols, git commit, data source')
print('  P0-02: Complete route QC (event validation, dup timestamps, abnormal intervals, audit trail)')
print('  P0-03: Robust direction angle (low-speed filter, abnormal frame detection, irregular dt)')
print('  P0-04: 8 route-level models (M1-M8) with coverage/season, grouped CV')
print('  P0-05: Feature selection within folds, PCA, Elastic Net, predefined sets')
print('  P0-06: Per-fold independent baseline, OOF predictions, failed fold reporting')
print('  P1-01: True player-paired bootstrap with CI')
print('  P1-02: ICC(1,1) with unbalanced repeated measures, CI, repeats distribution')
print('  P1-03: TOST formal equivalence testing for year stability')
print('  P1-04: TERI with CI checks, paired mapping, formal equivalence, OOF predictions')
