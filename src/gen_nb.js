// Generate Phase 2 Kaggle Notebook JSON
const fs = require('fs');

function mc(code, type) {
  const src = code.split('\n');
  if (type === 'md') return {cell_type:'markdown',metadata:{},source:src};
  return {cell_type:'code',execution_count:null,metadata:{},outputs:[],source:src};
}

const c = [];

// Cell 0: Title
c.push(mc('# Phase 2: Route-Specific Feature Engineering & Statistical Modeling\n# NFL Big Data Bowl 2027 — TE Route Separation Study','md'));

// Cell 1: Imports
c.push(mc(`import pandas as pd
import numpy as np
import os, json, warnings
from scipy import stats
from scipy.signal import savgol_filter
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
DATA = '/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
OUT = '/kaggle/working/'
print('Environment ready.')`));

// Cell 2: Data Loading
c.push(mc(`print('=== LOADING DATA ===')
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
print('All loaded.')`));

// Cell 3: TE Identification
c.push(mc(`te_ids = set(players[players.nfl_position == 'TE'].nfl_id)
te_players = players[players.nfl_position == 'TE'].copy()
print(f'TE players: {len(te_ids)}')
print(te_players[['nfl_id','display_name','draft_year']].to_string())`));

// Cell 4: Kinematic Features Helper
c.push(mc(`def compute_kinematic_features(df, time_col='time', x_col='x', y_col='y',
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
    }`));

// Cell 5: Combine Feature Engineering
c.push(mc(`print('=== TASK 1: COMBINE FEATURE ENGINEERING ===')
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
print('Saved combine_te_features.csv')`));

// Cell 6: Player-level Combine Features
c.push(mc(`feat_cols = ['init_accel','peak_speed','time_to_peak','speed_loss',
             'max_dir_change','reaccel_time','path_length','path_efficiency',
             'duration','accel_recovery']
player_combine = combine_features.groupby(['nfl_id','drill_name'])[feat_cols].median().reset_index()
player_combine_pivot = player_combine.pivot(index='nfl_id', columns='drill_name', values=feat_cols)
player_combine_pivot.columns = ['_'.join(col).strip() for col in player_combine_pivot.columns.values]
player_combine_pivot = player_combine_pivot.reset_index()
player_combine_pivot['draft_year'] = player_combine_pivot.nfl_id.map(dy_map)
print(f'Player-level combine features: {player_combine_pivot.shape}')
player_combine_pivot.to_csv(OUT + 'player_combine_features.csv', index=False)
print('Saved player_combine_features.csv')`));

// Cell 7: NFL Route Feature Engineering — Prep
c.push(mc(`print('=== TASK 2: NFL ROUTE FEATURE ENGINEERING ===')
pp_te = player_play[
    (player_play.nfl_id.isin(te_ids)) &
    (player_play.route_ran.notna())
].copy()
pp_te = pp_te.merge(games[['game_id','season','season_type']], on='game_id', how='left')
pp_te = pp_te[pp_te.season_type == 'REG'].copy()
print(f'TE REG plays with route_ran: {len(pp_te)}')
print(f'Players: {pp_te.nfl_id.nunique()}')
print(f'Routes: {pp_te.route_ran.value_counts().to_string()}')`));

// Cell 8: NFL Route Feature Engineering — Event times
c.push(mc(`te_play_keys = set(zip(pp_te.nfl_id, pp_te.game_id, pp_te.play_id))
gt_te = game_tracking[game_tracking.nfl_id.isin(te_ids)].copy()
print(f'TE game tracking rows (all): {len(gt_te)}')
events = gt_te[gt_te.event.notna()][['game_id','play_id','nfl_id','time','event']]
snap_times = events[events.event == 'ball_snap'].groupby(['game_id','play_id'])['time'].min().to_dict()
pf_times = events[events.event == 'pass_forward'].groupby(['game_id','play_id'])['time'].min().to_dict()
print(f'Plays with ball_snap: {len(snap_times)}')
print(f'Plays with pass_forward: {len(pf_times)}')`));

// Cell 9: NFL Route Feature Engineering — Compute
c.push(mc(`nfl_route_features = []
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
print('Saved nfl_te_route_features.csv')`));

// Cell 10: Drill-to-Route Mapping
c.push(mc(`print('=== TASK 3: DRILL-TO-ROUTE MAPPING ===')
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
print('Saved drill_route_mapping.csv')`));

// Cell 11: Statistical Reliability — ICC
c.push(mc(`print('=== TASK 4: STATISTICAL RELIABILITY ===')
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
print('Saved icc_reliability.csv')`));

// Cell 12: Year-level distribution check
c.push(mc(`print('=== YEAR-LEVEL FEATURE DISTRIBUTION ===')
for feat in ['peak_speed','max_dir_change','path_efficiency','duration']:
    print(f'\\n--- {feat} by draft_year ---')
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
print('\\n--- NFL features by season ---')
for feat in ['peak_speed','max_dir_change','path_efficiency']:
    groups = [nfl_features[nfl_features.season == s][feat].dropna().values for s in [2023,2024,2025]]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) >= 2:
        stat, p = stats.kruskal(*groups)
        print(f'  {feat}: Kruskal-Wallis p={p:.4f}')`));

// Cell 13: Player-level features merge
c.push(mc(`print('=== BUILDING PLAYER-LEVEL FEATURES ===')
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
print('Saved player_level_features.csv')`));

// Cell 14: Summary
c.push(mc(`print('=== PHASE 2 FEATURE ENGINEERING COMPLETE ===')
print(f'combine_te_features.csv: {len(combine_features)} attempts')
print(f'nfl_te_route_features.csv: {len(nfl_features)} plays')
print(f'player_level_features.csv: {len(player_level)} players')
print(f'drill_route_mapping.csv: {len(drill_route_mapping)} mappings')
print(f'icc_reliability.csv: {len(icc_df)} feature-drill combos')
print('All outputs saved to /kaggle/working/')`));

// Build notebook
const nb = {
  cells: c,
  metadata: {
    kernelspec: {display_name: 'Python 3', language: 'python', name: 'python3'},
    language_info: {name: 'python', version: '3.11'}
  },
  nbformat: 4,
  nbformat_minor: 4
};

fs.writeFileSync('phase2_feature_engineering.ipynb', JSON.stringify(nb, null, 1));
console.log(`Generated notebook with ${c.length} cells`);
