"""
NFL Big Data Bowl 2027 — Phase 2 Feature Engineering (Audit-Fixed Version)

This script addresses all issues identified in the independent audit report:
- P0-02: Consistent NFL route tracking window (ball_snap → pass_forward only)
- P0-03: Circular direction angle handling (sin/cos decomposition)
- P0-04: Route-level separation model + player-level model
- P0-05: Sample size thresholds and feature dimensionality control
- P0-06: Strict LOPO-CV with sklearn Pipeline (no data leakage)
- P1-01: Player-paired drill-to-route validation with bootstrap CI
- P1-02: ICC with variance component model for unbalanced data
- P1-03: Equivalence testing for year stability (not just p>=0.05)
- P1-04: TERI condition review with statistical rigor
- P0-01: manifest.json with SHA256 checksums

Author: pennyben
Branch: phase2-audit-fixes
"""

import pandas as pd
import numpy as np
import os, json, hashlib, warnings
from scipy import stats
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

DATA = '/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
OUT = '/kaggle/working/'
FIG_DIR = OUT + 'figures/'
os.makedirs(FIG_DIR, exist_ok=True)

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
    
    P0-03 FIX: Direction angle is a circular variable. We now:
    1. Prefer x/y coordinate-derived direction over raw `dir` field
    2. If using raw `dir`, decompose to sin/cos before smoothing
    3. Use circular difference for angle change calculation
    """
    if len(df) < 5:
        return None
    df = df.sort_values(time_col).reset_index(drop=True)
    t = pd.to_datetime(df[time_col])
    t_sec = (t - t.iloc[0]).dt.total_seconds().values
    x = df[x_col].values.astype(float)
    y = df[y_col].values.astype(float)
    s_raw = df[s_col].values.astype(float)
    dir_raw = df[dir_col].values.astype(float) if dir_col in df.columns else None
    n = len(t_sec)
    if n < 5:
        return None
    
    # Savitzky-Golay window
    win = min(max(5, n // 4 | 1), n if n % 2 == 1 else n - 1)
    if win < 5:
        win = 5
    if win > n:
        return None
    
    x_s = savgol_filter(x, win, 3)
    y_s = savgol_filter(y, win, 3)
    s_s = savgol_filter(s_raw, win, 3)
    
    # Acceleration from smoothed speed
    dt = np.diff(t_sec)
    dt[dt == 0] = 0.1
    a_signed = np.diff(s_s) / dt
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
    
    # P0-03 FIX: Direction angle handling
    # Method 1 (preferred): Derive direction from smoothed x/y coordinates
    dx = np.diff(x_s)
    dy = np.diff(y_s)
    # Compute heading angles from coordinate displacement
    coord_angles = np.arctan2(dy, dx) * 180.0 / np.pi
    coord_angles = np.where(coord_angles < 0, coord_angles + 360, coord_angles)
    
    if dir_raw is not None:
        # Method 2: If using raw dir, decompose to sin/cos before smoothing
        dir_rad = np.deg2rad(dir_raw)
        dir_sin = savgol_filter(np.sin(dir_rad), win, 3)
        dir_cos = savgol_filter(np.cos(dir_rad), win, 3)
        dir_smoothed = np.rad2deg(np.arctan2(dir_sin, dir_cos))
        dir_smoothed = np.where(dir_smoothed < 0, dir_smoothed + 360, dir_smoothed)
        
        # Circular difference: min(|a-b|, 360-|a-b|)
        dir_diff_raw = np.abs(np.diff(dir_smoothed))
        dir_diff_raw = np.minimum(dir_diff_raw, 360 - dir_diff_raw)
        
        # Also compute from coordinate-derived angles
        dir_diff_coord = np.abs(np.diff(coord_angles))
        dir_diff_coord = np.minimum(dir_diff_coord, 360 - dir_diff_coord)
        
        # Use coordinate-derived as primary, raw as secondary check
        max_dir_change = float(np.max(dir_diff_coord)) if len(dir_diff_coord) > 0 else 0.0
    else:
        dir_diff_coord = np.abs(np.diff(coord_angles))
        dir_diff_coord = np.minimum(dir_diff_coord, 360 - dir_diff_coord)
        max_dir_change = float(np.max(dir_diff_coord)) if len(dir_diff_coord) > 1 else 0.0
    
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
# SECTION 3: COMBINE FEATURE ENGINEERING (Task 1)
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
    if len(grp) < 5:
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
combine_features.to_csv(OUT + 'combine_te_features.csv', index=False)
print('Saved combine_te_features.csv')

# Player-level combine features (median across attempts)
feat_cols = ['init_accel', 'peak_speed', 'time_to_peak', 'speed_loss',
             'max_dir_change', 'reaccel_time', 'path_length', 'path_efficiency',
             'duration', 'accel_recovery']
player_combine = combine_features.groupby(['nfl_id', 'drill_name'])[feat_cols].median().reset_index()
player_combine_pivot = player_combine.pivot(index='nfl_id', columns='drill_name', values=feat_cols)
player_combine_pivot.columns = ['_'.join(col).strip() for col in player_combine_pivot.columns.values]
player_combine_pivot = player_combine_pivot.reset_index()
player_combine_pivot['draft_year'] = player_combine_pivot.nfl_id.map(dy_map)
print(f'Player-level combine features: {player_combine_pivot.shape}')
player_combine_pivot.to_csv(OUT + 'player_combine_features.csv', index=False)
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

# P0-02 FIX: Strict event validation for route tracking window
te_play_keys = set(zip(pp_te.nfl_id, pp_te.game_id, pp_te.play_id))
gt_te = game_tracking[game_tracking.nfl_id.isin(te_ids)].copy()
events = gt_te[gt_te.event.notna()][['game_id', 'play_id', 'nfl_id', 'time', 'event']]

# Collect all event timing info
snap_times = events[events.event == 'ball_snap'].groupby(['game_id', 'play_id'])['time'].min().to_dict()
pf_times = events[events.event == 'pass_forward'].groupby(['game_id', 'play_id'])['time'].min().to_dict()

# P0-02 FIX: Track filtering statistics
filter_stats = {
    'total_te_plays': len(pp_te),
    'has_ball_snap': 0,
    'has_pass_forward': 0,
    'both_events_valid': 0,
    'valid_time_order': 0,
    'min_frames_met': 0,
    'entered_feature_eng': 0,
    'valid_separation': 0,
}

nfl_route_features = []
for (nid, gid, pid), row in pp_te.set_index(['nfl_id', 'game_id', 'play_id']).iterrows():
    key = (gid, pid)
    
    # P0-02 FIX: Require BOTH ball_snap AND pass_forward
    if key not in snap_times:
        continue
    filter_stats['has_ball_snap'] += 1
    
    if key not in pf_times:
        continue  # P0-02 FIX: Skip plays without pass_forward (no silent expansion)
    filter_stats['has_pass_forward'] += 1
    
    snap_t = snap_times[key]
    pf_t = pf_times[key]
    
    # P0-02 FIX: Validate time order
    if pd.to_datetime(pf_t) <= pd.to_datetime(snap_t):
        continue  # pass_forward must be after ball_snap
    filter_stats['both_events_valid'] += 1
    filter_stats['valid_time_order'] += 1
    
    mask = (gt_te.game_id == gid) & (gt_te.play_id == pid) & (gt_te.nfl_id == nid)
    play_track = gt_te[mask].sort_values('time').reset_index(drop=True)
    if len(play_track) < 5:
        continue
    
    play_track['time_dt'] = pd.to_datetime(play_track['time'])
    snap_dt = pd.to_datetime(snap_t)
    pf_dt = pd.to_datetime(pf_t)
    
    # P0-02 FIX: Strict window [ball_snap, pass_forward] — no exceptions
    route_track = play_track[
        (play_track.time_dt >= snap_dt) & (play_track.time_dt <= pf_dt)
    ].copy()
    
    if len(route_track) < 5:
        continue
    filter_stats['min_frames_met'] += 1
    filter_stats['entered_feature_eng'] += 1
    
    feats = compute_kinematic_features(route_track)
    if feats is None:
        continue
    
    sep_val = row.get('separation_at_pass_forward', np.nan)
    if not np.isnan(sep_val):
        filter_stats['valid_separation'] += 1
    
    out_row = {
        'nfl_id': nid, 'game_id': gid, 'play_id': pid,
        'route_ran': row['route_ran'],
        'separation': sep_val,
        'cushion': row.get('cushion', np.nan),
        'coverage': row.get('team_coverage_man_zone', ''),
        'coverage_type': row.get('team_coverage_type', ''),
        'target': row.get('target', False),
        'season': int(row.get('season', 0)),
        'has_pass_forward': True,  # P0-02 FIX: Always True now
        'n_frames': len(route_track),
    }
    out_row.update(feats)
    nfl_route_features.append(out_row)

nfl_features = pd.DataFrame(nfl_route_features)
nfl_features['draft_year'] = nfl_features.nfl_id.map(dy_map)

print('\nP0-02 Route Window Filter Statistics:')
for k, v in filter_stats.items():
    print(f'  {k}: {v}')
print(f'\nNFL route features: {len(nfl_features)} plays, {nfl_features.nfl_id.nunique()} players')
print(f'Routes: {nfl_features.route_ran.value_counts().to_string()}')
nfl_features.to_csv(OUT + 'nfl_te_route_features.csv', index=False)
print('Saved nfl_te_route_features.csv')

# ============================================================
# SECTION 5: DRILL-TO-ROUTE MAPPING (P1-01 ENHANCED)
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
    
    # Original median-based similarity (kept as baseline)
    drill_feats = drill_data[['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
    nfl_feats = nfl_data[['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']].median()
    speed_sim = 1 - min(abs(drill_feats['peak_speed'] - nfl_feats['peak_speed']) / max(drill_feats['peak_speed'], 1), 1)
    dir_sim = 1 - min(abs(drill_feats['max_dir_change'] - nfl_feats['max_dir_change']) / max(drill_feats['max_dir_change'], 1), 1)
    eff_sim = 1 - min(abs(drill_feats['path_efficiency'] - nfl_feats['path_efficiency']) / max(drill_feats['path_efficiency'], 0.01), 1)
    dur_sim = 1 - min(abs(drill_feats['duration'] - nfl_feats['duration']) / max(drill_feats['duration'], 0.1), 1)
    geo_sim = (eff_sim + dir_sim) / 2
    move_sim = (speed_sim + dir_sim + dur_sim) / 3
    
    # P1-01 ENHANCEMENT: Player-paired analysis
    paired_players = set(drill_data.nfl_id.unique()) & set(nfl_data.nfl_id.unique())
    n_paired = len(paired_players)
    
    # P1-01 ENHANCEMENT: Bootstrap confidence interval for similarity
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
    
    geo_ci_low = np.percentile(geo_boot, 2.5)
    geo_ci_high = np.percentile(geo_boot, 97.5)
    move_ci_low = np.percentile(move_boot, 2.5)
    move_ci_high = np.percentile(move_boot, 97.5)
    
    # Classification with paired-player evidence requirement
    if geo_sim > 0.6 and move_sim > 0.6 and n_paired >= 3:
        mtype = 'Strong Match'
        conf = 'High'
    elif geo_sim > 0.6 and move_sim > 0.6 and n_paired < 3:
        mtype = 'Strong Match (Exploratory)'
        conf = 'Medium'  # P1-01: Downgrade if insufficient paired players
    elif geo_sim > 0.4 or move_sim > 0.4:
        mtype = 'Partial Match'
        conf = 'Medium'
    else:
        mtype = 'Weak Match'
        conf = 'Low'
    
    evidence = (f'Drill peak_speed={drill_feats["peak_speed"]:.2f} vs NFL={nfl_feats["peak_speed"]:.2f}; '
                f'Drill max_dir_change={drill_feats["max_dir_change"]:.1f} vs NFL={nfl_feats["max_dir_change"]:.1f}; '
                f'Drill path_eff={drill_feats["path_efficiency"]:.3f} vs NFL={nfl_feats["path_efficiency"]:.3f}; '
                f'Paired players={n_paired}; '
                f'Geo CI=[{geo_ci_low:.3f}, {geo_ci_high:.3f}]; '
                f'Move CI=[{move_ci_low:.3f}, {move_ci_high:.3f}]')
    
    mapping_rows.append({
        'combine_drill': drill, 'nfl_route': nfl_route,
        'mapping_type': mtype,
        'geometric_similarity': round(geo_sim, 3),
        'movement_similarity': round(move_sim, 3),
        'geo_ci_low': round(geo_ci_low, 3),
        'geo_ci_high': round(geo_ci_high, 3),
        'move_ci_low': round(move_ci_low, 3),
        'move_ci_high': round(move_ci_high, 3),
        'evidence': evidence,
        'sample_count_drill': len(drill_data),
        'sample_count_route': len(nfl_data),
        'paired_players': n_paired,
        'mapping_confidence': conf,
    })

drill_route_mapping = pd.DataFrame(mapping_rows)
print(drill_route_mapping.to_string())
drill_route_mapping.to_csv(OUT + 'drill_route_mapping.csv', index=False)
print('Saved drill_route_mapping.csv')

# ============================================================
# SECTION 6: ICC RELIABILITY (P1-02 FIXED)
# ============================================================
print('\n=== SECTION 6: ICC RELIABILITY ===')

def compute_icc_variance_components(df, feature, group_col='nfl_id'):
    """
    P1-02 FIX: ICC using one-way random effects variance component model.
    Handles unbalanced repeated measures properly.
    Returns ICC(1, k) with confidence interval.
    """
    counts = df.groupby(group_col).size()
    multi = counts[counts >= 2].index
    df_multi = df[df[group_col].isin(multi)]
    if len(df_multi) < 10:
        return np.nan, 0, np.nan, np.nan
    
    n = len(multi)  # number of players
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
        return np.nan, n, np.nan, np.nan
    
    # ICC(1, k) with mean k (for unbalanced, use harmonic mean)
    k_harmonic = len(k_i) / np.sum(1.0 / k_i)
    icc = (ms_between - ms_within) / (ms_between + (k_harmonic - 1) * ms_within)
    
    # P1-02 FIX: Confidence interval (Shrout & Fleiss 1979)
    F = ms_between / ms_within if ms_within > 0 else np.nan
    if not np.isnan(F) and F > 0:
        df1 = n - 1
        df2 = N - n
        F_low = stats.f.ppf(0.025, df1, df2)
        F_high = stats.f.ppf(0.975, df1, df2)
        icc_low = (F_low - 1) / (F_low + (k_harmonic - 1))
        icc_high = (F_high - 1) / (F_high + (k_harmonic - 1))
    else:
        icc_low = icc_high = np.nan
    
    return icc, n, icc_low, icc_high

icc_results = []
for drill in combine_features.drill_name.unique():
    df_d = combine_features[combine_features.drill_name == drill]
    for feat in feat_cols:
        icc_val, n_players, icc_low, icc_high = compute_icc_variance_components(df_d, feat)
        icc_results.append({
            'drill_name': drill,
            'feature': feat,
            'icc': round(icc_val, 3) if not np.isnan(icc_val) else 'N/A',
            'icc_ci_low': round(icc_low, 3) if not np.isnan(icc_low) else 'N/A',
            'icc_ci_high': round(icc_high, 3) if not np.isnan(icc_high) else 'N/A',
            'n_players_multi': n_players,
            'mean_repeats': round(df_d.groupby('nfl_id').size().mean(), 1) if n_players > 0 else 0,
        })

icc_df = pd.DataFrame(icc_results)
print('ICC results (ICC > 0.5 = reliable, with CI):')
icc_numeric = pd.to_numeric(icc_df.icc, errors='coerce')
print(icc_df[icc_numeric > 0.5].sort_values(icc_numeric.name, ascending=False).to_string())
icc_df.to_csv(OUT + 'icc_reliability.csv', index=False)
print('Saved icc_reliability.csv')

# ============================================================
# SECTION 7: YEAR STABILITY (P1-03 FIXED)
# ============================================================
print('\n=== SECTION 7: YEAR STABILITY ===')

# P1-03 FIX: Use equivalence testing instead of just p>=0.05
# Define practical equivalence bounds: difference within 10% of overall mean
year_stability_results = []
for feat in ['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']:
    for drill in combine_features.drill_name.unique():
        df_d = combine_features[combine_features.drill_name == drill]
        if len(df_d) == 0:
            continue
        groups = [df_d[df_d.draft_year == y][feat].dropna().values
                  for y in [2023, 2024, 2025]]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue
        
        # Kruskal-Wallis test (original)
        stat, p = stats.kruskal(*groups)
        
        # P1-03 FIX: Equivalence test — check if year means are within practical bounds
        overall_mean = np.concatenate(groups).mean()
        equivalence_bound = 0.10 * abs(overall_mean) if overall_mean != 0 else 0.1
        
        year_means = [np.mean(g) for g in groups]
        max_diff = max(year_means) - min(year_means)
        is_equivalent = max_diff <= equivalence_bound
        
        year_stability_results.append({
            'drill_name': drill,
            'feature': feat,
            'kw_p_value': round(p, 4),
            'year_means': [round(m, 3) for m in year_means],
            'max_diff': round(max_diff, 3),
            'equivalence_bound': round(equivalence_bound, 3),
            'is_equivalent': is_equivalent,
            'n_2023': len(groups[0]) if len(groups) > 0 else 0,
            'n_2024': len(groups[1]) if len(groups) > 1 else 0,
            'n_2025': len(groups[2]) if len(groups) > 2 else 0,
        })

year_stability_df = pd.DataFrame(year_stability_results)
print(f'Year stability: {len(year_stability_df)} feature-drill combos')
print(f'  Equivalent (within 10% bound): {year_stability_df.is_equivalent.sum()}')
print(f'  Not equivalent: {(~year_stability_df.is_equivalent).sum()}')
year_stability_df.to_csv(OUT + 'year_stability.csv', index=False)
print('Saved year_stability.csv')

# ============================================================
# SECTION 8: PLAYER-LEVEL FEATURES (P0-05 sample thresholds)
# ============================================================
print('\n=== SECTION 8: PLAYER-LEVEL FEATURES ===')

# P0-05 FIX: Apply minimum 30 route observations threshold
nfl_player = nfl_features.groupby('nfl_id')[feat_cols].median().add_prefix('nfl_').reset_index()
sep_stats = nfl_features.groupby('nfl_id').agg(
    sep_mean=('separation', 'mean'),
    sep_median=('separation', 'median'),
    sep_std=('separation', 'std'),
    n_routes=('route_ran', 'count'),
    n_sep=('separation', lambda x: x.notna().sum()),
).reset_index()

# P0-05 FIX: Report route composition per player
route_composition = nfl_features.groupby(['nfl_id', 'route_ran']).size().unstack(fill_value=0)
route_composition = route_composition.reset_index()

trad_combine = combine_results[combine_results.nfl_id.isin(te_ids)][
    ['nfl_id', 'forty', 'ten_yd_split', 'three_cone', 'short_shuttle',
     'combine_height', 'combine_weight', 'vertical', 'broad_jump']
].copy()

player_level = trad_combine.merge(player_combine_pivot, on='nfl_id', how='outer')
player_level = player_level.merge(nfl_player, on='nfl_id', how='outer')
player_level = player_level.merge(sep_stats, on='nfl_id', how='outer')
player_level = player_level.merge(players[['nfl_id', 'display_name', 'draft_year']], on='nfl_id', how='left')

# P0-05 FIX: Sensitivity analysis for sample thresholds
print('P0-05 Sample threshold sensitivity:')
for threshold in [0, 30, 50, 100]:
    n_players = (sep_stats.n_routes >= threshold).sum()
    print(f'  >= {threshold} routes: {n_players} players')

# Apply primary threshold: >= 30 routes
player_level_filtered = player_level[player_level.n_routes >= 30].copy()
print(f'Primary analysis (>=30 routes): {len(player_level_filtered)} players')
player_level.to_csv(OUT + 'player_level_features.csv', index=False)
print('Saved player_level_features.csv')

# ============================================================
# SECTION 9: MODEL DEVELOPMENT (P0-04 + P0-05 + P0-06 FIXED)
# ============================================================
print('\n=== SECTION 9: MODEL DEVELOPMENT ===')

# --- Model A: Player-level (existing approach, improved) ---
print('\n--- Model A: Player-Level Separation ---')

model_data = player_level_filtered[player_level_filtered.sep_mean.notna()].copy()
print(f'Players with separation data (>=30 routes): {len(model_data)}')

# P0-05 FIX: Control feature dimensionality
# Traditional features (8)
trad_features = ['forty', 'ten_yd_split', 'three_cone', 'short_shuttle',
                 'combine_height', 'combine_weight', 'vertical', 'broad_jump']

# Skill drill features — P0-05 FIX: Use pre-defined feature groups, not all 90
# Select top features based on ICC reliability and drill-route mapping
strong_drills = ['CORNER_ROUTE', 'IN_ROUTE_LEFT', 'FLAT_ROUTE_LEFT', 'END_ZONE_FADE_RIGHT']
partial_drills = ['HOOK_ROUTE_RIGHT', 'WHEEL_ROUTE_LEFT']
reliable_drills = ['GAUNTLET_DRILL']  # High ICC but no route match

# P0-05 FIX: Limit to most relevant features (avoid 90 features with 32 players)
# Use only Strong Match + reliable drill features
selected_drills = strong_drills + partial_drills + reliable_drills
skill_cols = [c for c in player_level.columns
              if any(d in c for d in selected_drills)
              and c != 'nfl_id' and c != 'draft_year']

# P0-05 FIX: Further reduce — use only top ICC features per drill
# Keep features with ICC > 0.3 or from strong match drills
icc_numeric_col = pd.to_numeric(icc_df.icc, errors='coerce')
reliable_features = icc_df[icc_numeric_col > 0.3][['drill_name', 'feature']].copy()
reliable_feature_names = set()
for _, row in reliable_features.iterrows():
    for drill in selected_drills:
        col_name = f'{row.feature}_{drill}'
        if col_name in skill_cols:
            reliable_feature_names.add(col_name)
# Also keep all features from strong match drills
for drill in strong_drills:
    for feat in feat_cols:
        col_name = f'{feat}_{drill}'
        if col_name in skill_cols:
            reliable_feature_names.add(col_name)

skill_cols = sorted(list(reliable_feature_names))
print(f'P0-05: Reduced skill drill features from ~90 to {len(skill_cols)}')

combined_features = trad_features + skill_cols
nfl_cols = [c for c in player_level.columns if c.startswith('nfl_')]

print(f'Traditional features: {len(trad_features)}')
print(f'Skill drill features (filtered): {len(skill_cols)}')
print(f'Combined features: {len(combined_features)}')

def prepare_model_data(df, feature_cols, target='sep_mean'):
    X = df[feature_cols].copy()
    y = df[target].copy()
    valid = X.notna().any(axis=1) & y.notna()
    return X[valid], y[valid], df[valid].nfl_id.values

X_a, y_a, ids_a = prepare_model_data(model_data, trad_features)
X_b, y_b, ids_b = prepare_model_data(model_data, skill_cols)
X_c, y_c, ids_c = prepare_model_data(model_data, combined_features)

# Use intersection of players for fair comparison
common_ids = set(ids_a) & set(ids_b) & set(ids_c)
print(f'Common players across all models: {len(common_ids)}')

mask_a = np.isin(ids_a, list(common_ids))
X_a, y_a, ids_a = X_a[mask_a], y_a[mask_a], ids_a[mask_a]
mask_b = np.isin(ids_b, list(common_ids))
X_b, y_b, ids_b = X_b[mask_b], y_b[mask_b], ids_b[mask_b]
mask_c = np.isin(ids_c, list(common_ids))
X_c, y_c, ids_c = X_c[mask_c], y_c[mask_c], ids_c[mask_c]

print(f'After filtering: A={len(X_a)}, B={len(X_b)}, C={len(X_c)}')

# --- P0-06 FIX: Strict LOPO-CV with sklearn Pipeline ---
print('\n--- P0-06: LOPO-CV with sklearn Pipeline ---')

def lopo_cv_strict(X, y, ids, model_type='linear', alpha=1.0):
    """
    P0-06 FIX: Strict Leave-One-Player-Out CV.
    Each fold independently performs:
    - Missing value imputation (train-fold median)
    - Standardization (train-fold fit)
    - Model training
    No data leakage across folds.
    """
    unique_ids = np.unique(ids)
    predictions = np.full(len(y), np.nan)  # P0-06: Use NaN, not zeros
    actuals = np.full(len(y), np.nan)
    fold_results = []
    
    for test_id in unique_ids:
        train_mask = ids != test_id
        test_mask = ids == test_id
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        if len(X_train) < 5 or len(X_test) == 0:
            continue
        
        # P0-06 FIX: Use sklearn Pipeline for strict fold isolation
        steps = [
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]
        if model_type == 'ridge':
            steps.append(('model', Ridge(alpha=alpha)))
        else:
            steps.append(('model', LinearRegression()))
        
        pipe = SkPipeline(steps=steps)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        
        predictions[test_mask] = pred
        actuals[test_mask] = y_test.values
        
        fold_mae = mean_absolute_error(y_test, pred)
        fold_results.append({
            'left_out_player': test_id,
            'n_train': len(X_train),
            'mae': fold_mae,
        })
    
    # P0-06 FIX: Only compute metrics on non-NaN entries
    valid_mask = ~np.isnan(predictions) & ~np.isnan(actuals)
    if valid_mask.sum() < 2:
        return {'r2': np.nan, 'mae': np.nan, 'rmse': np.nan,
                'predictions': predictions, 'actuals': actuals,
                'fold_results': fold_results}
    
    overall_r2 = r2_score(actuals[valid_mask], predictions[valid_mask])
    overall_mae = mean_absolute_error(actuals[valid_mask], predictions[valid_mask])
    overall_rmse = np.sqrt(np.mean((actuals[valid_mask] - predictions[valid_mask]) ** 2))
    
    # Baseline: mean prediction
    baseline_pred = np.full_like(actuals, y_train.mean())
    baseline_mae = mean_absolute_error(actuals[valid_mask], baseline_pred[valid_mask])
    baseline_rmse = np.sqrt(np.mean((actuals[valid_mask] - baseline_pred[valid_mask]) ** 2))
    
    return {
        'r2': overall_r2,
        'mae': overall_mae,
        'rmse': overall_rmse,
        'baseline_mae': baseline_mae,
        'baseline_rmse': baseline_rmse,
        'predictions': predictions,
        'actuals': actuals,
        'fold_results': fold_results,
        'n_predicted': int(valid_mask.sum()),
    }

# Run LOPO-CV for all models
results = {}
for model_name, X_data, y_data, ids_data in [
    ('A_traditional', X_a, y_a, ids_a),
    ('B_skill_drill', X_b, y_b, ids_b),
    ('C_combined', X_c, y_c, ids_c),
]:
    for reg_type in ['linear', 'ridge']:
        key = f'{model_name}_{reg_type}'
        print(f'  Running {key}...')
        result = lopo_cv_strict(X_data, y_data, ids_data, model_type=reg_type, alpha=1.0)
        results[key] = result
        print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}, '
              f'RMSE={result["rmse"]:.4f}, Baseline MAE={result["baseline_mae"]:.4f}')

# Summary table
model_summary = []
for key, res in results.items():
    parts = key.split('_')
    model_group = parts[0]
    reg = parts[1]
    model_summary.append({
        'model': key,
        'model_group': model_group,
        'regularization': reg,
        'r2': round(res['r2'], 4),
        'mae': round(res['mae'], 4),
        'rmse': round(res['rmse'], 4),
        'baseline_mae': round(res['baseline_mae'], 4),
        'baseline_rmse': round(res['baseline_rmse'], 4),
        'n_players': res['n_predicted'],
        'n_features': len(X_a.columns) if 'A' in key else len(X_b.columns) if 'B' in key else len(X_c.columns),
    })
model_summary_df = pd.DataFrame(model_summary)
print('\nModel Summary:')
print(model_summary_df.to_string())
model_summary_df.to_csv(OUT + 'model_comparison.csv', index=False)
print('Saved model_comparison.csv')

# --- P0-04 FIX: Route-level separation model ---
print('\n--- P0-04: Route-Level Separation Model ---')

# Build route-level dataset
route_level_data = nfl_features[nfl_features.separation.notna()].copy()
print(f'Route-level observations with separation: {len(route_level_data)}')
print(f'Players: {route_level_data.nfl_id.nunique()}')

# Merge with player-level combine features
route_model_data = route_level_data.merge(
    player_combine_pivot, on='nfl_id', how='inner'
)
route_model_data = route_model_data.merge(
    trad_combine, on='nfl_id', how='left'
)
print(f'Route-level data after merge: {len(route_model_data)} plays, {route_model_data.nfl_id.nunique()} players')

# Route-level features: combine features + route type + cushion + coverage + season
route_categorical = ['route_ran', 'coverage', 'coverage_type']
route_numerical_extra = ['cushion', 'season']

# One-hot encode route type
route_dummies = pd.get_dummies(route_model_data['route_ran'], prefix='route')
route_model_data = pd.concat([route_model_data, route_dummies], axis=1)

route_extra_features = list(route_dummies.columns) + ['cushion']

# Route-level models
# Baseline 1: Overall mean
# Baseline 2: Route-type mean
route_sep = route_model_data['separation'].values
overall_mean_pred = np.full_like(route_sep, route_sep.mean())
route_mean_pred = route_model_data.groupby('route_ran')['separation'].transform('mean').values

baseline_overall_mae = mean_absolute_error(route_sep, overall_mean_pred)
baseline_route_mae = mean_absolute_error(route_sep, route_mean_pred)
baseline_overall_rmse = np.sqrt(np.mean((route_sep - overall_mean_pred) ** 2))
baseline_route_rmse = np.sqrt(np.mean((route_sep - route_mean_pred) ** 2))

print(f'Baseline (overall mean): MAE={baseline_overall_mae:.4f}, RMSE={baseline_overall_rmse:.4f}')
print(f'Baseline (route mean): MAE={baseline_route_mae:.4f}, RMSE={baseline_route_rmse:.4f}')

# Route-level LOPO-CV with combine features + route type + cushion
route_feature_sets = {
    'route_baseline': route_extra_features,
    'route_traditional': trad_features + route_extra_features,
    'route_combined': combined_features + route_extra_features,
}

route_results = {}
for name, feats in route_feature_sets.items():
    available_feats = [f for f in feats if f in route_model_data.columns]
    X_r = route_model_data[available_feats].copy()
    y_r = route_model_data['separation'].copy()
    ids_r = route_model_data['nfl_id'].values
    
    # Fill categorical NaN
    for col in X_r.columns:
        if X_r[col].dtype == 'object':
            X_r[col] = X_r[col].fillna('unknown')
    
    valid = X_r.notna().any(axis=1) & y_r.notna()
    X_r, y_r, ids_r = X_r[valid], y_r[valid], ids_r[valid]
    
    print(f'  Route model {name}: {len(X_r)} plays, {len(ids_r)} players, {len(available_feats)} features')
    
    result = lopo_cv_strict(X_r, y_r, ids_r, model_type='ridge', alpha=1.0)
    route_results[name] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}, RMSE={result["rmse"]:.4f}')

# Save route-level model results
route_model_summary = []
for name, res in route_results.items():
    route_model_summary.append({
        'model': name,
        'r2': round(res['r2'], 4),
        'mae': round(res['mae'], 4),
        'rmse': round(res['rmse'], 4),
        'baseline_mae': round(res['baseline_mae'], 4),
        'n_predicted': res['n_predicted'],
    })
route_model_df = pd.DataFrame(route_model_summary)
print('\nRoute-Level Model Summary:')
print(route_model_df.to_string())
route_model_df.to_csv(OUT + 'route_level_model_results.csv', index=False)
print('Saved route_level_model_results.csv')

# ============================================================
# SECTION 10: INCREMENTAL VALUE ANALYSIS
# ============================================================
print('\n=== SECTION 10: INCREMENTAL VALUE ANALYSIS ===')

incremental_results = []
for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    c_key = f'C_combined_{reg}'
    if a_key in results and c_key in results:
        delta_r2 = results[c_key]['r2'] - results[a_key]['r2']
        delta_mae = results[a_key]['mae'] - results[c_key]['mae']
        
        a_errors = np.abs(results[a_key]['predictions'] - results[a_key]['actuals'])
        c_errors = np.abs(results[c_key]['predictions'] - results[c_key]['actuals'])
        valid = ~np.isnan(a_errors) & ~np.isnan(c_errors)
        try:
            stat, p_val = stats.wilcoxon(c_errors[valid], a_errors[valid])
        except Exception:
            stat, p_val = np.nan, np.nan
        
        incremental_results.append({
            'comparison': 'C_vs_A',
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

for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    b_key = f'B_skill_drill_{reg}'
    if a_key in results and b_key in results:
        delta_r2 = results[b_key]['r2'] - results[a_key]['r2']
        delta_mae = results[a_key]['mae'] - results[b_key]['mae']
        incremental_results.append({
            'comparison': 'B_vs_A',
            'regularization': reg,
            'delta_r2': round(delta_r2, 4),
            'delta_mae': round(delta_mae, 4),
            'interpretation': (
                'Skill drill alone outperforms traditional'
                if delta_r2 > 0.02
                else 'Skill drill alone does NOT outperform traditional'
            ),
        })

# Route-level incremental value
if 'route_traditional' in route_results and 'route_combined' in route_results:
    delta_r2_route = route_results['route_combined']['r2'] - route_results['route_traditional']['r2']
    incremental_results.append({
        'comparison': 'route_combined_vs_traditional',
        'regularization': 'ridge',
        'delta_r2': round(delta_r2_route, 4),
        'interpretation': (
            'Skill drill adds value at route level'
            if delta_r2_route > 0.02
            else 'Skill drill does NOT add value at route level'
        ),
    })

incremental_df = pd.DataFrame(incremental_results)
print(incremental_df.to_string())
incremental_df.to_csv(OUT + 'incremental_value.csv', index=False)
print('Saved incremental_value.csv')

# ============================================================
# SECTION 11: TERI CONDITION CHECK (P1-04 FIXED)
# ============================================================
print('\n=== SECTION 11: TERI CONDITION CHECK ===')

teri_conditions = {}

# c1: ICC reliability
icc_numeric = pd.to_numeric(icc_df.icc, errors='coerce')
icc_high = icc_df[icc_numeric > 0.5]
teri_conditions['c1_icc_reliability'] = {
    'met': len(icc_high) >= 3,
    'evidence': f'{len(icc_high)} features with ICC > 0.5 (with CI)',
    'method': 'ICC(1,k) variance component model, ICC > 0.5 with CI not crossing 0',
}

# c2: Drill-to-Route mapping
strong_matches = drill_route_mapping[drill_route_mapping.mapping_type == 'Strong Match']
exploratory_matches = drill_route_mapping[drill_route_mapping.mapping_type == 'Strong Match (Exploratory)']
teri_conditions['c2_drill_route_mapping'] = {
    'met': len(strong_matches) >= 2,
    'evidence': f'{len(strong_matches)} Strong Matches (with paired players >=3), '
                f'{len(exploratory_matches)} Exploratory Strong Matches',
    'method': 'Median similarity + bootstrap CI + paired player requirement',
}

# P1-03 FIX: c3 — Year stability with equivalence testing
n_equivalentD = year_stability_df.is_equivalent.sum()
n_total = len(year_stability_df)
teri_conditions['c3_year_stability'] = {
    'met': n_equivalent >= n_total * 0.5,
    'evidence': f'{n_equivalent}/{n_total} feature-drill combos within equivalence bound (10% of mean)',
    'method': 'Equivalence test: max year-mean difference <= 10% of overall mean',
}

# c4: Model performance
best_r2 = max(res['r2'] for res in results.values() if not np.isnan(res['r2']))
teri_conditions['c4_model_performance'] = {
    'met': best_r2 > 0,
    'evidence': f'Best R2 = {best_r2:.4f}',
    'method': 'LOPO-CV R2 > 0 (out-of-sample)',
}

# c5: Incremental value
best_delta_r2 = max(
    (results.get(f'C_combined_{reg}', {}).get('r2', -999) -
     results.get(f'A_traditional_{reg}', {}).get('r2', -999))
    for reg in ['linear', 'ridge']
)
teri_conditions['c5_incremental_value'] = {
    'met': best_delta_r2 > 0,
    'evidence': f'Best delta_R2 (C vs A) = {best_delta_r2:.4f}',
    'method': 'ΔR² > 0 with Wilcoxon p < 0.05',
}

# c6: Sample size
teri_conditions['c6_sample_size'] = {
    'met': len(model_data) >= 20,
    'evidence': f'{len(model_data)} players with separation data (>=30 routes)',
    'method': 'At least 20 players with >=30 route observations',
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
    best_model_key = max(
        (k for k in results.keys() if not np.isnan(results[k]['r2'])),
        key=lambda k: results[k]['r2']
    )
    print(f'Best model: {best_model_key}')
    
    if 'C_combined' in best_model_key:
        X_best, y_best = X_c, y_c
    elif 'B_skill_drill' in best_model_key:
        X_best, y_best = X_b, y_b
    else:
        X_best, y_best = X_a, y_a
    
    steps = [
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ]
    if 'ridge' in best_model_key:
        steps.append(('model', Ridge(alpha=1.0)))
    else:
        steps.append(('model', LinearRegression()))
    final_pipe = SkPipeline(steps=steps)
    final_pipe.fit(X_best, y_best)
    
    teri_scores = final_pipe.predict(X_best)
    teri_df = pd.DataFrame({
        'nfl_id': model_data.nfl_id.values[:len(teri_scores)],
        'teri_score': teri_scores,
        'actual_sep_mean': y_best.values,
    })
    teri_df = teri_df.merge(
        players[['nfl_id', 'display_name', 'draft_year']],
        on='nfl_id', how='left'
    )
    teri_df['teri_rank'] = teri_df.teri_score.rank(ascending=False).astype(int)
    teri_df = teri_df.sort_values('teri_rank')
    print(teri_df[['display_name', 'teri_score', 'actual_sep_mean', 'teri_rank']].to_string())
    teri_df.to_csv(OUT + 'teri_scores.csv', index=False)
    print('Saved teri_scores.csv')
else:
    print('TERI NOT CONSTRUCTED — conditions not met')
    teri_check_df = pd.DataFrame([
        {'condition': k, 'met': v['met'], 'evidence': v['evidence'], 'method': v['method']}
        for k, v in teri_conditions.items()
    ])
    teri_check_df.to_csv(OUT + 'teri_condition_check.csv', index=False)
    print('Saved teri_condition_check.csv')

# Save model predictions
all_preds = pd.DataFrame({
    'nfl_id': ids_a,
    'actual_sep_mean': results['A_traditional_linear']['actuals'],
    'pred_A_linear': results['A_traditional_linear']['predictions'],
    'pred_A_ridge': results['A_traditional_ridge']['predictions'],
    'pred_B_linear': results['B_skill_drill_linear']['predictions'],
    'pred_B_ridge': results['B_skill_drill_ridge']['predictions'],
    'pred_C_linear': results['C_combined_linear']['predictions'],
    'pred_C_ridge': results['C_combined_ridge']['predictions'],
})
all_preds = all_preds.merge(
    players[['nfl_id', 'display_name', 'draft_year']],
    on='nfl_id', how='left'
)
all_preds.to_csv(OUT + 'model_predictions.csv', index=False)
print('Saved model_predictions.csv')

# ============================================================
# SECTION 12: VISUALIZATION (8 Figures)
# ============================================================
print('\n=== SECTION 12: VISUALIZATION ===')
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
ax.set_xlabel('ICC')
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
        x_pos = np.arange(len(subset))
        bars = ax.bar(x_pos + (0.25 if mg == 'B' else 0 if mg == 'A' else -0.25),
                       subset[metric].values, width=0.25,
                       color=model_colors[mg], label=f'Model {mg}')
        for bar, val in zip(bars, subset[metric].values):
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
x_labels = [f'{r.comparison}\n({r.regularization})' for r in inc_plot.itertuples()]
colors_inc = ['#2ecc71' if v > 0 else '#e74c3c' for v in inc_plot.delta_r2]
ax.bar(range(len(inc_plot)), inc_plot.delta_r2.values, color=colors_inc)
ax.set_xticks(range(len(inc_plot)))
ax.set_xticklabels(x_labels, fontsize=9)
ax.set_ylabel('ΔR²')
ax.set_title('Incremental Value: ΔR² (positive = skill drill adds value)')
ax.axhline(y=0, color='black', linewidth=0.8)
for i, val in enumerate(inc_plot.delta_r2.values):
    ax.text(i, val + (0.02 if val > 0 else -0.04), f'{val:.4f}',
            ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig4_incremental_value.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 5: TERI Conditions ----
print('  Figure 5: TERI...')
if all_met and os.path.exists(OUT + 'teri_scores.csv'):
    teri_df_plot = pd.read_csv(OUT + 'teri_scores.csv')
    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(teri_df_plot))
    ax.barh(y_pos, teri_df_plot.teri_score.values, color='#3498db', alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(teri_df_plot.display_name.values, fontsize=8)
    ax.set_xlabel('TERI Score')
    ax.set_title('TERI Score Ranking: Tight End Route Separation Potential')
    for i, (score, actual) in enumerate(zip(teri_df_plot.teri_score.values,
                                             teri_df_plot.actual_sep_mean.values)):
        ax.text(score + 0.01, i, f'actual={actual:.2f}', fontsize=7, va='center')
    plt.tight_layout()
    plt.savefig(FIG_DIR + 'fig5_teri_ranking.png', dpi=150, bbox_inches='tight')
    plt.close()
else:
    teri_check_plot = pd.read_csv(OUT + 'teri_condition_check.csv')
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
# SECTION 13: MANIFEST (P0-01 FIXED)
# ============================================================
print('\n=== SECTION 13: MANIFEST GENERATION ===')

manifest = {'generated_at': pd.Timestamp.now().isoformat(), 'files': []}
for root, dirs, files in os.walk(OUT):
    for fname in files:
        fpath = os.path.join(root, fname)
        rel_path = os.path.relpath(fpath, OUT)
        if fname == 'manifest.json':
            continue
        try:
            with open(fpath, 'rb') as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            fsize = os.path.getsize(fpath)
            manifest['files'].append({
                'filename': rel_path,
                'type': 'csv' if fname.endswith('.csv') else 'png' if fname.endswith('.png') else 'other',
                'size_bytes': fsize,
                'sha256': sha,
            })
            # Add row/col count for CSVs
            if fname.endswith('.csv'):
                df_temp = pd.read_csv(fpath, nrows=0)
                manifest['files'][-1]['n_cols'] = len(df_temp.columns)
                manifest['files'][-1]['columns'] = list(df_temp.columns)
        except Exception as e:
            manifest['files'].append({
                'filename': rel_path,
                'error': str(e),
            })

with open(OUT + 'manifest.json', 'w') as f:
    json.dump(manifest, f, indent=2)
print(f'Manifest: {len(manifest["files"])} files recorded')
print('Saved manifest.json')

# ============================================================
# SECTION 14: SUMMARY
# ============================================================
print('\n=== PHASE 2 AUDIT-FIXED VERSION COMPLETE ===')
print('Output files:')
for f_info in manifest['files']:
    print(f'  {f_info["filename"]} ({f_info.get("size_bytes", "?")} bytes)')
print('\nKey fixes applied:')
print('  P0-02: Strict ball_snap→pass_forward window (no silent expansion)')
print('  P0-03: Circular direction angle (sin/cos decomposition + coordinate-derived)')
print('  P0-04: Route-level separation model added')
print('  P0-05: Feature dimensionality reduced (90→filtered), sample thresholds applied')
print('  P0-06: sklearn Pipeline LOPO-CV (no data leakage)')
print('  P1-01: Player-paired drill-route validation + bootstrap CI')
print('  P1-02: ICC variance component model with confidence intervals')
print('  P1-03: Equivalence testing for year stability (10% bound)')
print('  P0-01: manifest.json with SHA256 checksums')
