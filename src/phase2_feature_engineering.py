import pandas as pd
import numpy as np
import os, json, warnings
from scipy import stats
from scipy.signal import savgol_filter
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
DATA = '/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
OUT = '/kaggle/working/'
print('Environment ready.')

print('=== LOADING DATA ===')
players = pd.read_csv(DATA + 'players.csv')
combine_results = pd.read_csv(DATA + 'combine_results.csv')
combine_tracking = pd.read_csv(DATA + 'combine_tracking.csv')
player_career = pd.read_csv(DATA + 'player_career_successes.csv')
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
print('All loaded.')

te_ids = set(players[players.nfl_position == 'TE'].nfl_id)
te_players = players[players.nfl_position == 'TE'].copy()
print(f'TE players: {len(te_ids)}')
print(te_players[['nfl_id','display_name','draft_year']].to_string())

def compute_kinematic_features(df, time_col='time', x_col='x', y_col='y',
                                s_col='s', dir_col='dir'):
    """Extract 10 kinematic features from a tracking frame sequence."""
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
    win = min(max(5, n // 4 | 1), n if n % 2 == 1 else n - 1)
    if win < 5:
        win = 5
    if win > n:
        return None
    x_s = savgol_filter(x, win, 3)
    y_s = savgol_filter(y, win, 3)
    s_s = savgol_filter(s_raw, win, 3)
    dt = np.diff(t_sec)
    dt[dt == 0] = 0.1
    a_signed = np.diff(s_s) / dt
    a_signed = np.concatenate([a_signed, [a_signed[-1]]])
    mask_init = t_sec <= 0.5
    init_accel = float(np.mean(a_signed[mask_init])) if mask_init.any() else float(np.mean(a_signed[:3]))
    peak_speed = float(np.max(s_s))
    peak_idx = int(np.argmax(s_s))
    time_to_peak = float(t_sec[peak_idx])
    final_speed = float(s_s[-1])
    speed_loss = peak_speed - final_speed
    if dir_raw is not None:
        dir_s = savgol_filter(dir_raw, win, 3)
        dir_diff = np.abs(np.diff(dir_s))
        dir_diff = np.where(dir_diff > 180, 360 - dir_diff, dir_diff)
        max_dir_change = float(np.max(dir_diff)) if len(dir_diff) > 0 else 0.0
    else:
        angles = np.arctan2(np.diff(y_s), np.diff(x_s)) * 180 / np.pi
        angles = np.where(angles < 0, angles + 360, angles)
        dir_diff = np.abs(np.diff(angles))
        dir_diff = np.where(dir_diff > 180, 360 - dir_diff, dir_diff)
        max_dir_change = float(np.max(dir_diff)) if len(dir_diff) > 1 else 0.0
    min_a_idx = int(np.argmin(a_signed))
    if min_a_idx < n - 1:
        post_decel = a_signed[min_a_idx:]
        reaccel_idx = min_a_idx + int(np.argmax(post_decel))
        reaccel_time = float(t_sec[reaccel_idx] - t_sec[min_a_idx])
    else:
        reaccel_time = 0.0
    path_length = float(np.sum(np.sqrt(np.diff(x_s)**2 + np.diff(y_s)**2)))
    straight = float(np.sqrt((x_s[-1] - x_s[0])**2 + (y_s[-1] - y_s[0])**2))
    path_eff = straight / path_length if path_length > 0 else 0.0
    duration = float(t_sec[-1] - t_sec[0])
    if min_a_idx < n - 1:
        accel_recovery = float(np.mean(a_signed[min_a_idx:]))
    else:
        accel_recovery = 0.0
    return {
        'init_accel': init_accel, 'peak_speed': peak_speed,
        'time_to_peak': time_to_peak, 'speed_loss': speed_loss,
        'max_dir_change': max_dir_change, 'reaccel_time': reaccel_time,
        'path_length': path_length, 'path_efficiency': path_eff,
        'duration': duration, 'accel_recovery': accel_recovery,
    }

print('=== TASK 1: COMBINE FEATURE ENGINEERING ===')
ct_te = combine_tracking[
    (combine_tracking.drill_type == 'SKILL_DRILLS_TE') &
    (combine_tracking.entity_type == 'PLAYER') &
    (combine_tracking.nfl_id.notna()) &
    (combine_tracking.event_id.notna())
].copy()
ct_te['nfl_id'] = ct_te['nfl_id'].astype(int)
ct_te = ct_te[ct_te.nfl_id.isin(te_ids)]
print(f'TE combine tracking rows: {len(ct_te)}')
print(f'Drill names: {ct_te.drill_name.unique().tolist()}')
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

feat_cols = ['init_accel','peak_speed','time_to_peak','speed_loss',
             'max_dir_change','reaccel_time','path_length','path_efficiency',
             'duration','accel_recovery']
player_combine = combine_features.groupby(['nfl_id','drill_name'])[feat_cols].median().reset_index()
player_combine_pivot = player_combine.pivot(index='nfl_id', columns='drill_name', values=feat_cols)
player_combine_pivot.columns = ['_'.join(col).strip() for col in player_combine_pivot.columns.values]
player_combine_pivot = player_combine_pivot.reset_index()
player_combine_pivot['draft_year'] = player_combine_pivot.nfl_id.map(dy_map)
print(f'Player-level combine features: {player_combine_pivot.shape}')
player_combine_pivot.to_csv(OUT + 'player_combine_features.csv', index=False)
print('Saved player_combine_features.csv')

print('=== TASK 2: NFL ROUTE FEATURE ENGINEERING ===')
pp_te = player_play[
    (player_play.nfl_id.isin(te_ids)) &
    (player_play.route_ran.notna())
].copy()
pp_te = pp_te.merge(games[['game_id','season','season_type']], on='game_id', how='left')
pp_te = pp_te[pp_te.season_type == 'REG'].copy()
print(f'TE REG plays with route_ran: {len(pp_te)}')
print(f'Players: {pp_te.nfl_id.nunique()}')
print(f'Routes: {pp_te.route_ran.value_counts().to_string()}')

te_play_keys = set(zip(pp_te.nfl_id, pp_te.game_id, pp_te.play_id))
gt_te = game_tracking[game_tracking.nfl_id.isin(te_ids)].copy()
print(f'TE game tracking rows (all): {len(gt_te)}')
events = gt_te[gt_te.event.notna()][['game_id','play_id','nfl_id','time','event']]
snap_times = events[events.event == 'ball_snap'].groupby(['game_id','play_id'])['time'].min().to_dict()
pf_times = events[events.event == 'pass_forward'].groupby(['game_id','play_id'])['time'].min().to_dict()
print(f'Plays with ball_snap: {len(snap_times)}')
print(f'Plays with pass_forward: {len(pf_times)}')

nfl_route_features = []
processed = 0
for (nid, gid, pid), row in pp_te.set_index(['nfl_id','game_id','play_id']).iterrows():
    key = (gid, pid)
    if key not in snap_times:
        continue
    snap_t = snap_times[key]
    pf_t = pf_times.get(key, None)
    mask = (gt_te.game_id == gid) & (gt_te.play_id == pid) & (gt_te.nfl_id == nid)
    play_track = gt_te[mask].sort_values('time').reset_index(drop=True)
    if len(play_track) < 5:
        continue
    play_track['time_dt'] = pd.to_datetime(play_track['time'])
    snap_dt = pd.to_datetime(snap_t)
    route_track = play_track[play_track.time_dt >= snap_dt]
    if pf_t is not None:
        pf_dt = pd.to_datetime(pf_t)
        route_track = route_track[route_track.time_dt <= pf_dt]
    if len(route_track) < 5:
        continue
    feats = compute_kinematic_features(route_track)
    if feats is None:
        continue
    out_row = {
        'nfl_id': nid, 'game_id': gid, 'play_id': pid,
        'route_ran': row['route_ran'],
        'separation': row.get('separation_at_pass_forward', np.nan),
        'cushion': row.get('cushion', np.nan),
        'coverage': row.get('team_coverage_man_zone', ''),
        'coverage_type': row.get('team_coverage_type', ''),
        'target': row.get('target', False),
        'season': row.get('season', ''),
        'has_pass_forward': pf_t is not None,
        'n_frames': len(route_track),
    }
    out_row.update(feats)
    nfl_route_features.append(out_row)
    processed += 1
    if processed % 1000 == 0:
        print(f'  Processed {processed} plays...')
nfl_features = pd.DataFrame(nfl_route_features)
nfl_features['draft_year'] = nfl_features.nfl_id.map(dy_map)
print(f'NFL route features: {len(nfl_features)} plays, {nfl_features.nfl_id.nunique()} players')
nfl_features.to_csv(OUT + 'nfl_te_route_features.csv', index=False)
print('Saved nfl_te_route_features.csv')

print('=== TASK 3: DRILL-TO-ROUTE MAPPING ===')
mapping_rows = []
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
            'sample_count': len(drill_data),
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
            'sample_count': 0,
            'mapping_confidence': 'Low',
        })
        continue
    drill_feats = drill_data[['peak_speed','max_dir_change','path_efficiency','duration']].median()
    nfl_feats = nfl_data[['peak_speed','max_dir_change','path_efficiency','duration']].median()
    speed_sim = 1 - min(abs(drill_feats['peak_speed'] - nfl_feats['peak_speed']) / max(drill_feats['peak_speed'], 1), 1)
    dir_sim = 1 - min(abs(drill_feats['max_dir_change'] - nfl_feats['max_dir_change']) / max(drill_feats['max_dir_change'], 1), 1)
    eff_sim = 1 - min(abs(drill_feats['path_efficiency'] - nfl_feats['path_efficiency']) / max(drill_feats['path_efficiency'], 0.01), 1)
    dur_sim = 1 - min(abs(drill_feats['duration'] - nfl_feats['duration']) / max(drill_feats['duration'], 0.1), 1)
    geo_sim = (eff_sim + dir_sim) / 2
    move_sim = (speed_sim + dir_sim + dur_sim) / 3
    if geo_sim > 0.6 and move_sim > 0.6:
        mtype = 'Strong Match'
        conf = 'High'
    elif geo_sim > 0.4 or move_sim > 0.4:
        mtype = 'Partial Match'
        conf = 'Medium'
    else:
        mtype = 'Weak Match'
        conf = 'Low'
    evidence = (f'Drill peak_speed={drill_feats["peak_speed"]:.2f} vs NFL={nfl_feats["peak_speed"]:.2f}; '
                f'Drill max_dir_change={drill_feats["max_dir_change"]:.1f} vs NFL={nfl_feats["max_dir_change"]:.1f}; '
                f'Drill path_eff={drill_feats["path_efficiency"]:.3f} vs NFL={nfl_feats["path_efficiency"]:.3f}')
    mapping_rows.append({
        'combine_drill': drill, 'nfl_route': nfl_route,
        'mapping_type': mtype,
        'geometric_similarity': round(geo_sim, 3),
        'movement_similarity': round(move_sim, 3),
        'evidence': evidence,
        'sample_count': len(nfl_data),
        'mapping_confidence': conf,
    })
drill_route_mapping = pd.DataFrame(mapping_rows)
print(drill_route_mapping.to_string())
drill_route_mapping.to_csv(OUT + 'drill_route_mapping.csv', index=False)
print('Saved drill_route_mapping.csv')

print('=== TASK 4: STATISTICAL RELIABILITY ===')
def compute_icc(df, feature, group_col='nfl_id'):
    counts = df.groupby(group_col).size()
    multi = counts[counts >= 2].index
    df_multi = df[df[group_col].isin(multi)]
    if len(df_multi) < 10:
        return np.nan, 0
    k = df_multi.groupby(group_col).size().median()
    n = len(multi)
    grand_mean = df_multi[feature].mean()
    ss_between = df_multi.groupby(group_col)[feature].apply(lambda x: len(x) * (x.mean() - grand_mean)**2).sum()
    ss_within = df_multi.groupby(group_col)[feature].apply(lambda x: ((x - x.mean())**2).sum()).sum()
    ms_between = ss_between / (n - 1)
    ms_within = ss_within / (len(df_multi) - n)
    if ms_between + ms_within == 0:
        return np.nan, n
    icc = (ms_between - ms_within) / (ms_between + (k - 1) * ms_within)
    return icc, n
icc_results = []
for drill in combine_features.drill_name.unique():
    df_d = combine_features[combine_features.drill_name == drill]
    for feat in feat_cols:
        icc_val, n_players = compute_icc(df_d, feat)
        icc_results.append({
            'drill_name': drill, 'feature': feat,
            'icc': round(icc_val, 3) if not np.isnan(icc_val) else 'N/A',
            'n_players_multi': n_players,
        })
icc_df = pd.DataFrame(icc_results)
print('ICC results (ICC > 0.5 = reliable):')
print(icc_df[icc_df.icc != 'N/A'].sort_values('icc', ascending=False).head(20).to_string())
icc_df.to_csv(OUT + 'icc_reliability.csv', index=False)
print('Saved icc_reliability.csv')

print('=== YEAR-LEVEL FEATURE DISTRIBUTION ===')
for feat in ['peak_speed','max_dir_change','path_efficiency','duration']:
    print(f'\n--- {feat} by draft_year ---')
    for drill in ['CORNER_ROUTE','HOOK_ROUTE_RIGHT','WHEEL_ROUTE_LEFT']:
        df_d = combine_features[(combine_features.drill_name == drill)]
        if len(df_d) == 0:
            continue
        groups = [df_d[df_d.draft_year == y][feat].dropna().values for y in [2023,2024,2025]]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue
        stat, p = stats.kruskal(*groups)
        print(f'  {drill}: Kruskal-Wallis p={p:.4f}')
print('\n--- NFL features by season ---')
for feat in ['peak_speed','max_dir_change','path_efficiency']:
    groups = [nfl_features[nfl_features.season == s][feat].dropna().values for s in [2023,2024,2025]]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) >= 2:
        stat, p = stats.kruskal(*groups)
        print(f'  {feat}: Kruskal-Wallis p={p:.4f}')

print('=== BUILDING PLAYER-LEVEL FEATURES ===')
nfl_player = nfl_features.groupby('nfl_id')[feat_cols].median().add_prefix('nfl_').reset_index()
sep_stats = nfl_features.groupby('nfl_id').agg(
    sep_mean=('separation','mean'),
    sep_median=('separation','median'),
    sep_std=('separation','std'),
    n_routes=('route_ran','count'),
    n_sep=('separation', lambda x: x.notna().sum()),
).reset_index()
trad_combine = combine_results[combine_results.nfl_id.isin(te_ids)][
    ['nfl_id','forty','ten_yd_split','three_cone','short_shuttle',
     'combine_height','combine_weight','vertical','broad_jump']
].copy()
player_level = trad_combine.merge(player_combine_pivot, on='nfl_id', how='outer')
player_level = player_level.merge(nfl_player, on='nfl_id', how='outer')
player_level = player_level.merge(sep_stats, on='nfl_id', how='outer')
player_level = player_level.merge(players[['nfl_id','display_name','draft_year']], on='nfl_id', how='left')
print(f'Player-level features: {player_level.shape}')
player_level.to_csv(OUT + 'player_level_features.csv', index=False)
print('Saved player_level_features.csv')

# ============================================================
# TASK 5-8: MODELING, INCREMENTAL VALUE, TERI
# ============================================================
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import json

print('\n=== TASK 5: MODEL DEVELOPMENT ===')

# Filter to players with separation data
model_data = player_level[player_level.sep_mean.notna()].copy()
print(f'Players with separation data: {len(model_data)}')

# Define feature sets
trad_features = ['forty', 'ten_yd_split', 'three_cone', 'short_shuttle',
                 'combine_height', 'combine_weight', 'vertical', 'broad_jump']

# Skill drill features: use columns from player_combine_pivot
skill_cols = [c for c in player_level.columns
              if any(d in c for d in ['CORNER_ROUTE', 'HOOK_ROUTE_RIGHT',
                                       'WHEEL_ROUTE_LEFT', 'IN_ROUTE_LEFT',
                                       'FLAT_ROUTE_LEFT', 'END_ZONE_FADE_RIGHT',
                                       'GAUNTLET_DRILL', 'BLOCK_EXPLOSION',
                                       'OVER_SHOULDER_ADJUST'])
              and c != 'nfl_id' and c != 'draft_year']

# NFL route features
nfl_cols = [c for c in player_level.columns if c.startswith('nfl_')]

print(f'Traditional features: {len(trad_features)}')
print(f'Skill drill features: {len(skill_cols)}')
print(f'NFL route features: {len(nfl_cols)}')

# Prepare data for each model
def prepare_model_data(df, feature_cols, target='sep_mean'):
    X = df[feature_cols].copy()
    y = df[target].copy()
    # Drop rows with all NaN in features
    valid = X.notna().any(axis=1) & y.notna()
    return X[valid], y[valid], df[valid].nfl_id.values

# Model A: Traditional Combine
X_a, y_a, ids_a = prepare_model_data(model_data, trad_features)
print(f'\nModel A (Traditional): {len(X_a)} players, {len(trad_features)} features')

# Model B: Skill Drill
X_b, y_b, ids_b = prepare_model_data(model_data, skill_cols)
print(f'Model B (Skill Drill): {len(X_b)} players, {len(skill_cols)} features')

# Model C: Combined (Traditional + Skill Drill)
combined_features = trad_features + skill_cols
X_c, y_c, ids_c = prepare_model_data(model_data, combined_features)
print(f'Model C (Combined): {len(X_c)} players, {len(combined_features)} features')

# Use the intersection of players across all models for fair comparison
common_ids = set(ids_a) & set(ids_b) & set(ids_c)
print(f'Common players across all models: {len(common_ids)}')

# Filter to common players
mask_a = np.isin(ids_a, list(common_ids))
X_a, y_a, ids_a = X_a[mask_a], y_a[mask_a], ids_a[mask_a]
mask_b = np.isin(ids_b, list(common_ids))
X_b, y_b, ids_b = X_b[mask_b], y_b[mask_b], ids_b[mask_b]
mask_c = np.isin(ids_c, list(common_ids))
X_c, y_c, ids_c = X_c[mask_c], y_c[mask_c], ids_c[mask_c]

print(f'After filtering to common: A={len(X_a)}, B={len(X_b)}, C={len(X_c)}')

# ============================================================
# TASK 6: STATISTICAL METHODS — Leave-One-Player-Out CV
# ============================================================
print('\n=== TASK 6: LEAVE-ONE-PLAYER-OUT CV ===')

def lopo_cv(X, y, ids, model_type='linear', alpha=1.0):
    """Leave-One-Player-Out Cross-Validation."""
    unique_ids = np.unique(ids)
    predictions = np.zeros(len(y))
    actuals = np.zeros(len(y))
    fold_results = []

    for i, test_id in enumerate(unique_ids):
        train_mask = ids != test_id
        test_mask = ids == test_id

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        if len(X_train) < 5 or len(X_test) == 0:
            continue

        # Fill NaN with column median (computed from train only)
        col_medians = X_train.median()
        X_train_filled = X_train.fillna(col_medians)
        X_test_filled = X_test.fillna(col_medians)

        # Standardize
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_filled)
        X_test_scaled = scaler.transform(X_test_filled)

        if model_type == 'ridge':
            model = Ridge(alpha=alpha)
        else:
            model = LinearRegression()

        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)

        predictions[test_mask] = pred
        actuals[test_mask] = y_test.values

        fold_r2 = r2_score(y_test, pred) if len(y_test) > 1 else np.nan
        fold_mae = mean_absolute_error(y_test, pred)
        fold_results.append({
            'left_out_player': test_id,
            'n_train': len(X_train),
            'r2': fold_r2,
            'mae': fold_mae,
        })

    # Overall metrics
    overall_r2 = r2_score(actuals, predictions)
    overall_mae = mean_absolute_error(actuals, predictions)
    overall_rmse = np.sqrt(np.mean((actuals - predictions) ** 2))

    return {
        'r2': overall_r2,
        'mae': overall_mae,
        'rmse': overall_rmse,
        'predictions': predictions,
        'actuals': actuals,
        'fold_results': fold_results,
    }

# Run LOPO-CV for all three models with both Linear and Ridge
results = {}
for model_name, X_data, y_data, ids_data in [
    ('A_traditional', X_a, y_a, ids_a),
    ('B_skill_drill', X_b, y_b, ids_b),
    ('C_combined', X_c, y_c, ids_c),
]:
    for reg_type in ['linear', 'ridge']:
        key = f'{model_name}_{reg_type}'
        print(f'  Running {key}...')
        result = lopo_cv(X_data, y_data, ids_data, model_type=reg_type, alpha=1.0)
        results[key] = result
        print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}, '
              f'RMSE={result["rmse"]:.4f}')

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
        'n_players': len(res['fold_results']),
    })
model_summary_df = pd.DataFrame(model_summary)
print('\nModel Summary:')
print(model_summary_df.to_string())
model_summary_df.to_csv(OUT + 'model_comparison.csv', index=False)
print('Saved model_comparison.csv')

# ============================================================
# TASK 7: INCREMENTAL VALUE ANALYSIS
# ============================================================
print('\n=== TASK 7: INCREMENTAL VALUE ANALYSIS ===')

# Compare Model A vs Model C (Traditional vs Combined)
incremental_results = []
for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    c_key = f'C_combined_{reg}'
    if a_key in results and c_key in results:
        delta_r2 = results[c_key]['r2'] - results[a_key]['r2']
        delta_mae = results[a_key]['mae'] - results[c_key]['mae']
        delta_rmse = results[a_key]['rmse'] - results[c_key]['rmse']

        # Per-player comparison for significance test
        from scipy.stats import wilcoxon
        a_errors = np.abs(results[a_key]['predictions'] - results[a_key]['actuals'])
        c_errors = np.abs(results[c_key]['predictions'] - results[c_key]['actuals'])
        try:
            stat, p_val = wilcoxon(c_errors, a_errors)
        except Exception:
            stat, p_val = np.nan, np.nan

        incremental_results.append({
            'comparison': 'C_vs_A',
            'regularization': reg,
            'delta_r2': round(delta_r2, 4),
            'delta_mae': round(delta_mae, 4),
            'delta_rmse': round(delta_rmse, 4),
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

# Also compare B vs A
for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    b_key = f'B_skill_drill_{reg}'
    if a_key in results and b_key in results:
        delta_r2 = results[b_key]['r2'] - results[a_key]['r2']
        delta_mae = results[a_key]['mae'] - results[b_key]['mae']
        delta_rmse = results[a_key]['rmse'] - results[b_key]['rmse']

        incremental_results.append({
            'comparison': 'B_vs_A',
            'regularization': reg,
            'delta_r2': round(delta_r2, 4),
            'delta_mae': round(delta_mae, 4),
            'delta_rmse': round(delta_rmse, 4),
            'wilcoxon_stat': 'N/A',
            'p_value': 'N/A',
            'interpretation': (
                'Skill drill alone outperforms traditional'
                if delta_r2 > 0.02
                else 'Skill drill alone does NOT outperform traditional'
            ),
        })

incremental_df = pd.DataFrame(incremental_results)
print(incremental_df.to_string())
incremental_df.to_csv(OUT + 'incremental_value.csv', index=False)
print('Saved incremental_value.csv')

# ============================================================
# TASK 8: TERI INDICATOR
# ============================================================
print('\n=== TASK 8: TERI INDICATOR ===')

# Check 6 conditions for TERI construction
teri_conditions = {}

# Condition 1: ICC reliability — at least some features with ICC > 0.5
icc_numeric = pd.to_numeric(icc_df.icc, errors='coerce')
icc_high = icc_df[icc_numeric > 0.5]
teri_conditions['c1_icc_reliability'] = {
    'met': len(icc_high) >= 3,
    'evidence': f'{len(icc_high)} features with ICC > 0.5',
}

# Condition 2: Drill-to-Route mapping — at least 2 Strong Matches
strong_matches = drill_route_mapping[drill_route_mapping.mapping_type == 'Strong Match']
teri_conditions['c2_drill_route_mapping'] = {
    'met': len(strong_matches) >= 2,
    'evidence': f'{len(strong_matches)} Strong Matches',
}

# Condition 3: Year stability — features not drastically different across years
# (Some variation is expected; we check that not ALL features are significantly different)
year_stable_count = 0
year_total = 0
for feat in ['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']:
    for drill in ['CORNER_ROUTE', 'HOOK_ROUTE_RIGHT', 'WHEEL_ROUTE_LEFT']:
        df_d = combine_features[combine_features.drill_name == drill]
        if len(df_d) == 0:
            continue
        groups = [df_d[df_d.draft_year == y][feat].dropna().values
                  for y in [2023, 2024, 2025]]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue
        year_total += 1
        stat, p = stats.kruskal(*groups)
        if p >= 0.05:
            year_stable_count += 1
teri_conditions['c3_year_stability'] = {
    'met': year_stable_count >= year_total * 0.3,
    'evidence': f'{year_stable_count}/{year_total} feature-drill combos stable across years',
}

# Condition 4: Model performance — at least one model with positive R²
best_r2 = max(res['r2'] for res in results.values())
teri_conditions['c4_model_performance'] = {
    'met': best_r2 > 0,
    'evidence': f'Best R2 = {best_r2:.4f}',
}

# Condition 5: Incremental value — Combined model outperforms Traditional
best_delta_r2 = max(
    (results.get(f'C_combined_{reg}', {}).get('r2', 0) -
     results.get(f'A_traditional_{reg}', {}).get('r2', 0))
    for reg in ['linear', 'ridge']
)
teri_conditions['c5_incremental_value'] = {
    'met': best_delta_r2 > 0,
    'evidence': f'Best delta_R2 (C vs A) = {best_delta_r2:.4f}',
}

# Condition 6: Sample size — at least 20 players with separation data
teri_conditions['c6_sample_size'] = {
    'met': len(model_data) >= 20,
    'evidence': f'{len(model_data)} players with separation data',
}

# Determine if TERI can be constructed
all_met = all(c['met'] for c in teri_conditions.values())
print('TERI Conditions:')
for name, cond in teri_conditions.items():
    status = 'MET' if cond['met'] else 'NOT MET'
    print(f'  {name}: {status} — {cond["evidence"]}')
print(f'\nAll conditions met: {all_met}')

teri_result = {
    'all_conditions_met': all_met,
    'conditions': {k: v for k, v in teri_conditions.items()},
}

if all_met:
    print('=== CONSTRUCTING TERI SCORE ===')
    # Build TERI: weighted combination of skill drill features
    # Use the best performing model's coefficients
    best_model_key = max(results.keys(),
                         key=lambda k: results[k]['r2'])
    print(f'Best model: {best_model_key}')

    # Refit best model on all data
    if 'C_combined' in best_model_key:
        X_best, y_best = X_c, y_c
        feat_best = combined_features
    elif 'B_skill_drill' in best_model_key:
        X_best, y_best = X_b, y_b
        feat_best = skill_cols
    else:
        X_best, y_best = X_a, y_a
        feat_best = trad_features

    col_medians = X_best.median()
    X_best_filled = X_best.fillna(col_medians)
    scaler = StandardScaler()
    X_best_scaled = scaler.fit_transform(X_best_filled)

    reg_type = 'ridge' if 'ridge' in best_model_key else 'linear'
    if reg_type == 'ridge':
        final_model = Ridge(alpha=1.0)
    else:
        final_model = LinearRegression()
    final_model.fit(X_best_scaled, y_best)

    # TERI score: predicted separation from the model
    teri_scores = final_model.predict(X_best_scaled)
    teri_df = pd.DataFrame({
        'nfl_id': ids_a[:len(teri_scores)] if len(ids_a) == len(teri_scores)
                  else model_data.nfl_id.values[:len(teri_scores)],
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
    # Still save the condition check results
    teri_check_df = pd.DataFrame([
        {'condition': k, 'met': v['met'], 'evidence': v['evidence']}
        for k, v in teri_conditions.items()
    ])
    teri_check_df.to_csv(OUT + 'teri_condition_check.csv', index=False)
    print('Saved teri_condition_check.csv')

# Save all model predictions for visualization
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
# TASK 9: VISUALIZATION — 8 Figure Types
# ============================================================
print('\n=== TASK 9: VISUALIZATION ===')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
sns.set_style('whitegrid')
FIG_DIR = OUT + 'figures/'
os.makedirs(FIG_DIR, exist_ok=True)

# ---- Figure 1: Drill-to-Route Mapping Heatmap ----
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

# ---- Figure 2: ICC Reliability Distribution ----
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
ax.set_title('Top 25 ICC Values: Combine Drill Feature Reliability')
ax.axvline(x=0.5, color='orange', linestyle='--', label='ICC=0.5 (moderate)')
ax.axvline(x=0.7, color='green', linestyle='--', label='ICC=0.7 (good)')
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig2_icc_reliability.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 3: Model Comparison (R² and MAE) ----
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
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(np.arange(len(model_summary_df[model_summary_df.model_group=='A'])))
    ax.set_xticklabels(['linear', 'ridge'])
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR + 'fig3_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# ---- Figure 4: Incremental Value Analysis ----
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

# ---- Figure 5: TERI Score Ranking or Condition Check ----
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

# ---- Figure 6: Player-Level Feature Distributions ----
print('  Figure 6: Player Feature Distributions...')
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

# ---- Figure 7: Separation vs Key Features Scatter ----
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

# ---- Figure 8: Route Type Distribution ----
print('  Figure 8: Route Type Distribution...')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Left: NFL route counts
route_counts = nfl_features.route_ran.value_counts()
axes[0].barh(range(len(route_counts)), route_counts.values, color='#3498db')
axes[0].set_yticks(range(len(route_counts)))
axes[0].set_yticklabels(route_counts.index, fontsize=9)
axes[0].set_xlabel('Count')
axes[0].set_title('NFL Route Type Distribution (TE)')
for i, v in enumerate(route_counts.values):
    axes[0].text(v + 5, i, str(v), va='center', fontsize=8)
# Right: Separation by route type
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

print('  All 8 figures saved to /kaggle/working/figures/')

print('\n=== PHASE 2 ALL TASKS COMPLETE ===')
print('Output files:')
print('  combine_te_features.csv')
print('  player_combine_features.csv')
print('  nfl_te_route_features.csv')
print('  drill_route_mapping.csv')
print('  icc_reliability.csv')
print('  player_level_features.csv')
print('  model_comparison.csv')
print('  incremental_value.csv')
print('  teri_scores.csv OR teri_condition_check.csv')
print('  model_predictions.csv')
print('  figures/fig1_drill_route_mapping.png')
print('  figures/fig2_icc_reliability.png')
print('  figures/fig3_model_comparison.png')
print('  figures/fig4_incremental_value.png')
print('  figures/fig5_teri_ranking.png OR fig5_teri_conditions.png')
print('  figures/fig6_feature_distributions.png')
print('  figures/fig7_separation_vs_features.png')
print('  figures/fig8_route_distribution.png')
print('All outputs saved to /kaggle/working/')
