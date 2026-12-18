#!/usr/bin/env python3
"""Generate Phase 2 Kaggle Notebook JSON for TE Route Separation study."""
import json

def make_cell(code, cell_type="code"):
    src = code.split("\n") if isinstance(code, str) else code
    if cell_type == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": src}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}

cells = []

# ============================================================
# Cell 0: Title (markdown)
# ============================================================
cells.append(make_cell(
    "# Phase 2: Route-Specific Feature Engineering & Statistical Modeling\n"
    "# NFL Big Data Bowl 2027 — TE Route Separation Study",
    "markdown"
))

# ============================================================
# Cell 1: Imports & Config
# ============================================================
cells.append(make_cell(
    "import pandas as pd\n"
    "import numpy as np\n"
    "import os, json, warnings\n"
    "from scipy import stats\n"
    "from scipy.signal import savgol_filter\n"
    "warnings.filterwarnings('ignore')\n"
    "pd.set_option('display.max_columns', None)\n"
    "pd.set_option('display.width', 200)\n"
    "DATA = '/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'\n"
    "OUT = '/kaggle/working/'\n"
    "print('Environment ready.')"
))

# ============================================================
# Cell 2: Data Loading
# ============================================================
cells.append(make_cell(
    "print('=== LOADING DATA ===')\n"
    "players = pd.read_csv(DATA + 'players.csv')\n"
    "combine_results = pd.read_csv(DATA + 'combine_results.csv')\n"
    "combine_tracking = pd.read_csv(DATA + 'combine_tracking.csv')\n"
    "player_career = pd.read_csv(DATA + 'player_career_successes.csv')\n"
    "player_play = pd.read_csv(DATA + 'player_play.csv')\n"
    "games = pd.read_csv(DATA + 'games.csv')\n"
    "# Load game tracking in chunks to manage memory\n"
    "gt_parts = []\n"
    "for yr in [2023, 2024, 2025]:\n"
    "    df = pd.read_csv(DATA + f'game_tracking_{yr}.csv', low_memory=False)\n"
    "    gt_parts.append(df)\n"
    "    print(f'  gt_{yr}: {len(df)} rows')\n"
    "game_tracking = pd.concat(gt_parts, ignore_index=True)\n"
    "del gt_parts\n"
    "print(f'Total game_tracking: {len(game_tracking)} rows')\n"
    "print('All loaded.')"
))

# ============================================================
# Cell 3: TE Player Identification
# ============================================================
cells.append(make_cell(
    "te_ids = set(players[players.nfl_position == 'TE'].nfl_id)\n"
    "te_players = players[players.nfl_position == 'TE'].copy()\n"
    "print(f'TE players: {len(te_ids)}')\n"
    "print(te_players[['nfl_id','display_name','draft_year']].to_string())"
))

# ============================================================
# Cell 4: Combine Feature Engineering — Helper Functions
# ============================================================
cells.append(make_cell(
    "def compute_kinematic_features(df, time_col='time', x_col='x', y_col='y',\n"
    "                                s_col='s', dir_col='dir'):\n"
    "    \"\"\"Extract 10 kinematic features from a tracking frame sequence.\n"
    "    Returns a dict of feature values. Uses coordinate-based computation\n"
    "    with Savitzky-Golay smoothing for robustness.\"\"\"\n"
    "    if len(df) < 5:\n"
    "        return None\n"
    "    df = df.sort_values(time_col).reset_index(drop=True)\n"
    "    t = pd.to_datetime(df[time_col])\n"
    "    t_sec = (t - t.iloc[0]).dt.total_seconds().values\n"
    "    x = df[x_col].values.astype(float)\n"
    "    y = df[y_col].values.astype(float)\n"
    "    s_raw = df[s_col].values.astype(float)\n"
    "    dir_raw = df[dir_col].values.astype(float) if dir_col in df.columns else None\n"
    "    n = len(t_sec)\n"
    "    if n < 5:\n"
    "        return None\n"
    "    # Smoothing window (must be odd, <= n)\n"
    "    win = min(max(5, n // 4 | 1), n if n % 2 == 1 else n - 1)\n"
    "    if win < 5:\n"
    "        win = 5\n"
    "    if win > n:\n"
    "        return None\n"
    "    x_s = savgol_filter(x, win, 3)\n"
    "    y_s = savgol_filter(y, win, 3)\n"
    "    s_s = savgol_filter(s_raw, win, 3)\n"
    "    # Compute signed acceleration from speed derivative\n"
    "    dt = np.diff(t_sec)\n"
    "    dt[dt == 0] = 0.1  # avoid div-by-zero\n"
    "    a_signed = np.diff(s_s) / dt\n"
    "    a_signed = np.concatenate([a_signed, [a_signed[-1]]])  # pad\n"
    "    # 1. Initial Acceleration (first 0.5s mean signed accel)\n"
    "    mask_init = t_sec <= 0.5\n"
    "    init_accel = float(np.mean(a_signed[mask_init])) if mask_init.any() else float(np.mean(a_signed[:3]))\n"
    "    # 2. Peak Speed\n"
    "    peak_speed = float(np.max(s_s))\n"
    "    # 3. Time to Peak Speed\n"
    "    peak_idx = int(np.argmax(s_s))\n"
    "    time_to_peak = float(t_sec[peak_idx])\n"
    "    # 4. Speed Loss (peak - final)\n"
    "    final_speed = float(s_s[-1])\n"
    "    speed_loss = peak_speed - final_speed\n"
    "    # 5. Direction Change Magnitude (max single-frame dir change)\n"
    "    if dir_raw is not None:\n"
    "        dir_s = savgol_filter(dir_raw, win, 3)\n"
    "        dir_diff = np.abs(np.diff(dir_s))\n"
    "        dir_diff = np.where(dir_diff > 180, 360 - dir_diff, dir_diff)\n"
    "        max_dir_change = float(np.max(dir_diff)) if len(dir_diff) > 0 else 0.0\n"
    "    else:\n"
    "        # Compute from coordinates\n"
    "        angles = np.arctan2(np.diff(y_s), np.diff(x_s)) * 180 / np.pi\n"
    "        angles = np.where(angles < 0, angles + 360, angles)\n"
    "        dir_diff = np.abs(np.diff(angles))\n"
    "        dir_diff = np.where(dir_diff > 180, 360 - dir_diff, dir_diff)\n"
    "        max_dir_change = float(np.max(dir_diff)) if len(dir_diff) > 1 else 0.0\n"
    "    # 6. Re-acceleration Time (time from max decel to next accel peak)\n"
    "    min_a_idx = int(np.argmin(a_signed))\n"
    "    if min_a_idx < n - 1:\n"
    "        post_decel = a_signed[min_a_idx:]\n"
    "        reaccel_idx = min_a_idx + int(np.argmax(post_decel))\n"
    "        reaccel_time = float(t_sec[reaccel_idx] - t_sec[min_a_idx])\n"
    "    else:\n"
    "        reaccel_time = 0.0\n"
    "    # 7. Path Length (sum of distances)\n"
    "    path_length = float(np.sum(np.sqrt(np.diff(x_s)**2 + np.diff(y_s)**2)))\n"
    "    # 8. Path Efficiency (straight-line / path length)\n"
    "    straight = float(np.sqrt((x_s[-1] - x_s[0])**2 + (y_s[-1] - y_s[0])**2))\n"
    "    path_eff = straight / path_length if path_length > 0 else 0.0\n"
    "    # 9. Route Duration\n"
    "    duration = float(t_sec[-1] - t_sec[0])\n"
    "    # 10. Acceleration Recovery Profile (mean post-decel acceleration)\n"
    "    if min_a_idx < n - 1:\n"
    "        accel_recovery = float(np.mean(a_signed[min_a_idx:]))\n"
    "    else:\n"
    "        accel_recovery = 0.0\n"
    "    return {\n"
    "        'init_accel': init_accel,\n"
    "        'peak_speed': peak_speed,\n"
    "        'time_to_peak': time_to_peak,\n"
    "        'speed_loss': speed_loss,\n"
    "        'max_dir_change': max_dir_change,\n"
    "        'reaccel_time': reaccel_time,\n"
    "        'path_length': path_length,\n"
    "        'path_efficiency': path_eff,\n"
    "        'duration': duration,\n"
    "        'accel_recovery': accel_recovery,\n"
    "    }"
))

# ============================================================
# Cell 5: Combine Feature Engineering — Execution
# ============================================================
cells.append(make_cell(
    "print('=== TASK 1: COMBINE FEATURE ENGINEERING ===')\n"
    "# Filter: SKILL_DRILLS_TE, PLAYER entity, valid nfl_id and event_id\n"
    "ct_te = combine_tracking[\n"
    "    (combine_tracking.drill_type == 'SKILL_DRILLS_TE') &\n"
    "    (combine_tracking.entity_type == 'PLAYER') &\n"
    "    (combine_tracking.nfl_id.notna()) &\n"
    "    (combine_tracking.event_id.notna())\n"
    "].copy()\n"
    "ct_te['nfl_id'] = ct_te['nfl_id'].astype(int)\n"
    "ct_te = ct_te[ct_te.nfl_id.isin(te_ids)]\n"
    "print(f'TE combine tracking rows: {len(ct_te)}')\n"
    "print(f'Drill names: {ct_te.drill_name.unique().tolist()}')\n"
    "print(f'Players: {ct_te.nfl_id.nunique()}')\n"
    "# Group by (nfl_id, drill_name, event_id, attempt)\n"
    "combine_attempts = []\n"
    "group_cols = ['nfl_id', 'drill_name', 'event_id', 'attempt']\n"
    "for (nid, dn, eid, att), grp in ct_te.groupby(group_cols):\n"
    "    if len(grp) < 5:\n"
    "        continue\n"
    "    feats = compute_kinematic_features(grp)\n"
    "    if feats is None:\n"
    "        continue\n"
    "    row = {'nfl_id': nid, 'drill_name': dn, 'event_id': eid,\n"
    "           'attempt': att, 'n_frames': len(grp)}\n"
    "    row.update(feats)\n"
    "    combine_attempts.append(row)\n"
    "combine_features = pd.DataFrame(combine_attempts)\n"
    "# Add draft_year\n"
    "dy_map = players.set_index('nfl_id')['draft_year'].to_dict()\n"
    "combine_features['draft_year'] = combine_features.nfl_id.map(dy_map)\n"
    "print(f'Combine attempts: {len(combine_features)}')\n"
    "print(combine_features.groupby('drill_name').size().to_string())\n"
    "combine_features.to_csv(OUT + 'combine_te_features.csv', index=False)\n"
    "print('Saved combine_te_features.csv')"
))

# ============================================================
# Cell 6: Player-level Combine Features
# ============================================================
cells.append(make_cell(
    "# Aggregate attempt-level to player-level (median per player per drill)\n"
    "feat_cols = ['init_accel','peak_speed','time_to_peak','speed_loss',\n"
    "             'max_dir_change','reaccel_time','path_length','path_efficiency',\n"
    "             'duration','accel_recovery']\n"
    "player_combine = combine_features.groupby(['nfl_id','drill_name'])[feat_cols].median().reset_index()\n"
    "# Pivot: one row per player, columns prefixed by drill\n"
    "player_combine_pivot = player_combine.pivot(index='nfl_id', columns='drill_name', values=feat_cols)\n"
    "player_combine_pivot.columns = ['_'.join(col).strip() for col in player_combine_pivot.columns.values]\n"
    "player_combine_pivot = player_combine_pivot.reset_index()\n"
    "player_combine_pivot['draft_year'] = player_combine_pivot.nfl_id.map(dy_map)\n"
    "print(f'Player-level combine features: {player_combine_pivot.shape}')\n"
    "player_combine_pivot.to_csv(OUT + 'player_combine_features.csv', index=False)\n"
    "print('Saved player_combine_features.csv')"
))

# ============================================================
# Cell 7: NFL Route Feature Engineering — Preparation
# ============================================================
cells.append(make_cell(
    "print('=== TASK 2: NFL ROUTE FEATURE ENGINEERING ===')\n"
    "# Filter TE REG plays with route_ran\n"
    "pp_te = player_play[\n"
    "    (player_play.nfl_id.isin(te_ids)) &\n"
    "    (player_play.route_ran.notna())\n"
    "].copy()\n"
    "# Join with games to get season_type\n"
    "pp_te = pp_te.merge(games[['game_id','season','season_type']], on='game_id', how='left')\n"
    "pp_te = pp_te[pp_te.season_type == 'REG'].copy()\n"
    "print(f'TE REG plays with route_ran: {len(pp_te)}')\n"
    "print(f'Players: {pp_te.nfl_id.nunique()}')\n"
    "print(f'Routes: {pp_te.route_ran.value_counts().to_string()}')"
))

# ============================================================
# Cell 8: NFL Route Feature Engineering — Extract per-play tracking
# ============================================================
cells.append(make_cell(
    "# For each TE play, extract tracking from ball_snap to pass_forward\n"
    "# Only use frames BEFORE pass_forward (no future info leakage)\n"
    "te_play_keys = set(zip(pp_te.nfl_id, pp_te.game_id, pp_te.play_id))\n"
    "gt_te = game_tracking[\n"
    "    (game_tracking.nfl_id.isin(te_ids))\n"
    "].copy()\n"
    "print(f'TE game tracking rows (all): {len(gt_te)}')\n"
    "# Identify ball_snap and pass_forward events per play\n"
    "events = gt_te[gt_te.event.notna()][['game_id','play_id','nfl_id','time','event']]\n"
    "snap_times = events[events.event == 'ball_snap'].groupby(['game_id','play_id'])['time'].min().to_dict()\n"
    "pf_times = events[events.event == 'pass_forward'].groupby(['game_id','play_id'])['time'].min().to_dict()\n"
    "print(f'Plays with ball_snap: {len(snap_times)}')\n"
    "print(f'Plays with pass_forward: {len(pf_times)}')"
))

# ============================================================
# Cell 9: NFL Route Feature Engineering — Compute features
# ============================================================
cells.append(make_cell(
    "nfl_route_features = []\n"
    "processed = 0\n"
    "for (nid, gid, pid), row in pp_te.set_index(['nfl_id','game_id','play_id']).iterrows():\n"
    "    key = (gid, pid)\n"
    "    if key not in snap_times:\n"
    "        continue\n"
    "    snap_t = snap_times[key]\n"
    "    pf_t = pf_times.get(key, None)\n"
    "    # Get tracking for this player in this play\n"
    "    mask = (gt_te.game_id == gid) & (gt_te.play_id == pid) & (gt_te.nfl_id == nid)\n"
    "    play_track = gt_te[mask].sort_values('time').reset_index(drop=True)\n"
    "    if len(play_track) < 5:\n"
    "        continue\n"
    "    # Filter to ball_snap .. pass_forward (or play end if no pass_forward)\n"
    "    play_track['time_dt'] = pd.to_datetime(play_track['time'])\n"
    "    snap_dt = pd.to_datetime(snap_t)\n"
    "    route_track = play_track[play_track.time_dt >= snap_dt]\n"
    "    if pf_t is not None:\n"
    "        pf_dt = pd.to_datetime(pf_t)\n"
    "        route_track = route_track[route_track.time_dt <= pf_dt]\n"
    "    if len(route_track) < 5:\n"
    "        continue\n"
    "    feats = compute_kinematic_features(route_track)\n"
    "    if feats is None:\n"
    "        continue\n"
    "    out_row = {\n"
    "        'nfl_id': nid, 'game_id': gid, 'play_id': pid,\n"
    "        'route_ran': row['route_ran'],\n"
    "        'separation': row.get('separation_at_pass_forward', np.nan),\n"
    "        'cushion': row.get('cushion', np.nan),\n"
    "        'coverage': row.get('team_coverage_man_zone', ''),\n"
    "        'coverage_type': row.get('team_coverage_type', ''),\n"
    "        'target': row.get('target', False),\n"
    "        'season': row.get('season', ''),\n"
    "        'has_pass_forward': pf_t is not None,\n"
    "        'n_frames': len(route_track),\n"
    "    }\n"
    "    out_row.update(feats)\n"
    "    nfl_route_features.append(out_row)\n"
    "    processed += 1\n"
    "    if processed % 1000 == 0:\n"
    "        print(f'  Processed {processed} plays...')\n"
    "nfl_features = pd.DataFrame(nfl_route_features)\n"
    "nfl_features['draft_year'] = nfl_features.nfl_id.map(dy_map)\n"
    "print(f'NFL route features: {len(nfl_features)} plays, {nfl_features.nfl_id.nunique()} players')\n"
    "nfl_features.to_csv(OUT + 'nfl_te_route_features.csv', index=False)\n"
    "print('Saved nfl_te_route_features.csv')"
))

# ============================================================
# Cell 10: Drill-to-Route Mapping
# ============================================================
cells.append(make_cell(
    "print('=== TASK 3: DRILL-TO-ROUTE MAPPING ===')\n"
    "# Compare Combine drill trajectories with NFL route trajectories\n"
    "# using geometric similarity (path shape, direction changes)\n"
    "mapping_rows = []\n"
    "# Define candidate mappings based on name similarity\n"
    "candidate_maps = {\n"
    "    'CORNER_ROUTE': 'CORNER',\n"
    "    'HOOK_ROUTE_RIGHT': 'HITCH',\n"
    "    'WHEEL_ROUTE_LEFT': 'WHEEL',\n"
    "    'IN_ROUTE_LEFT': 'IN',\n"
    "    'FLAT_ROUTE_LEFT': 'FLAT',\n"
    "    'END_ZONE_FADE_RIGHT': 'GO',\n"
    "    'GAUNTLET_DRILL': None,  # General drill, no direct route match\n"
    "    'BLOCK_EXPLOSION': None,\n"
    "    'OVER_SHOULDER_ADJUST': None,\n"
    "}\n"
    "for drill, nfl_route in candidate_maps.items():\n"
    "    # Get sample combine trajectory\n"
    "    drill_data = combine_features[combine_features.drill_name == drill]\n"
    "    if len(drill_data) == 0:\n"
    "        continue\n"
    "    # Get sample NFL trajectory for this route\n"
    "    if nfl_route is None:\n"
    "        mapping_rows.append({\n"
    "            'combine_drill': drill, 'nfl_route': 'N/A',\n"
    "            'mapping_type': 'No Match',\n"
    "            'geometric_similarity': 0.0,\n"
    "            'movement_similarity': 0.0,\n"
    "            'evidence': 'Drill is not route-specific',\n"
    "            'sample_count': len(drill_data),\n"
    "            'mapping_confidence': 'Low',\n"
    "        })\n"
    "        continue\n"
    "    nfl_data = nfl_features[nfl_features.route_ran == nfl_route]\n"
    "    if len(nfl_data) == 0:\n"
    "        mapping_rows.append({\n"
    "            'combine_drill': drill, 'nfl_route': nfl_route,\n"
    "            'mapping_type': 'No Match',\n"
    "            'geometric_similarity': 0.0,\n"
    "            'movement_similarity': 0.0,\n"
    "            'evidence': 'No NFL route data for comparison',\n"
    "            'sample_count': 0,\n"
    "            'mapping_confidence': 'Low',\n"
    "        })\n"
    "        continue\n"
    "    # Compare key kinematic features\n"
    "    drill_feats = drill_data[['peak_speed','max_dir_change','path_efficiency','duration']].median()\n"
    "    nfl_feats = nfl_data[['peak_speed','max_dir_change','path_efficiency','duration']].median()\n"
    "    # Compute similarity scores (0-1)\n"
    "    speed_sim = 1 - min(abs(drill_feats['peak_speed'] - nfl_feats['peak_speed']) / max(drill_feats['peak_speed'], 1), 1)\n"
    "    dir_sim = 1 - min(abs(drill_feats['max_dir_change'] - nfl_feats['max_dir_change']) / max(drill_feats['max_dir_change'], 1), 1)\n"
    "    eff_sim = 1 - min(abs(drill_feats['path_efficiency'] - nfl_feats['path_efficiency']) / max(drill_feats['path_efficiency'], 0.01), 1)\n"
    "    dur_sim = 1 - min(abs(drill_feats['duration'] - nfl_feats['duration']) / max(drill_feats['duration'], 0.1), 1)\n"
    "    geo_sim = (eff_sim + dir_sim) / 2\n"
    "    move_sim = (speed_sim + dir_sim + dur_sim) / 3\n"
    "    # Determine mapping type\n"
    "    if geo_sim > 0.6 and move_sim > 0.6:\n"
    "        mtype = 'Strong Match'\n"
    "        conf = 'High'\n"
    "    elif geo_sim > 0.4 or move_sim > 0.4:\n"
    "        mtype = 'Partial Match'\n"
    "        conf = 'Medium'\n"
    "    else:\n"
    "        mtype = 'Weak Match'\n"
    "        conf = 'Low'\n"
    "    evidence = (f'Drill peak_speed={drill_feats[\"peak_speed\"]:.2f} vs NFL={nfl_feats[\"peak_speed\"]:.2f}; '\n"
    "                f'Drill max_dir_change={drill_feats[\"max_dir_change\"]:.1f} vs NFL={nfl_feats[\"max_dir_change\"]:.1f}; '\n"
    "                f'Drill path_eff={drill_feats[\"path_efficiency\"]:.3f} vs NFL={nfl_feats[\"path_efficiency\"]:.3f}')\n"
    "    mapping_rows.append({\n"
    "        'combine_drill': drill, 'nfl_route': nfl_route,\n"
    "        'mapping_type': mtype,\n"
    "        'geometric_similarity': round(geo_sim, 3),\n"
    "        'movement_similarity': round(move_sim, 3),\n"
    "        'evidence': evidence,\n"
    "        'sample_count': len(nfl_data),\n"
    "        'mapping_confidence': conf,\n"
    "    })\n"
    "drill_route_mapping = pd.DataFrame(mapping_rows)\n"
    "print(drill_route_mapping.to_string())\n"
    "drill_route_mapping.to_csv(OUT + 'drill_route_mapping.csv', index=False)\n"
    "print('Saved drill_route_mapping.csv')"
))

# ============================================================
# Cell 11: Statistical Reliability — ICC
# ============================================================
cells.append(make_cell(
    "print('=== TASK 4: STATISTICAL RELIABILITY ===')\n"
    "# ICC for combine features: players with multiple attempts per drill\n"
    "def compute_icc(df, feature, group_col='nfl_id', attempt_col='attempt'):\n"
    "    \"\"\"Compute ICC(1,1) for a feature across repeated attempts.\"\"\"\n"
    "    # Only use players with >=2 attempts\n"
    "    counts = df.groupby(group_col).size()\n"
    "    multi = counts[counts >= 2].index\n"
    "    df_multi = df[df[group_col].isin(multi)]\n"
    "    if len(df_multi) < 10:\n"
    "        return np.nan, 0\n"
    "    # One-way random effects ICC(1,1)\n"
    "    k = df_multi.groupby(group_col).size().median()\n"
    "    n = len(multi)\n"
    "    grand_mean = df_multi[feature].mean()\n"
    "    ss_between = df_multi.groupby(group_col)[feature].apply(lambda x: len(x) * (x.mean() - grand_mean)**2).sum()\n"
    "    ss_within = df_multi.groupby(group_col)[feature].apply(lambda x: ((x - x.mean())**2).sum()).sum()\n"
    "    ms_between = ss_between / (n - 1)\n"
    "    ms_within = ss_within / (len(df_multi) - n)\n"
    "    if ms_between + ms_within == 0:\n"
    "        return np.nan, n\n"
    "    icc = (ms_between - ms_within) / (ms_between + (k - 1) * ms_within)\n"
    "    return icc, n\n"
    "icc_results = []\n"
    "for drill in combine_features.drill_name.unique():\n"
    "    df_d = combine_features[combine_features.drill_name == drill]\n"
    "    for feat in feat_cols:\n"
    "        icc_val, n_players = compute_icc(df_d, feat)\n"
    "        icc_results.append({\n"
    "            'drill_name': drill, 'feature': feat,\n"
    "            'icc': round(icc_val, 3) if not np.isnan(icc_val) else 'N/A',\n"
    "            'n_players_multi': n_players,\n"
    "        })\n"
    "icc_df = pd.DataFrame(icc_results)\n"
    "print('ICC results (features with ICC > 0.5 are considered reliable):')\n"
    "print(icc_df[icc_df.icc != 'N/A'].sort_values('icc', ascending=False).head(20).to_string())\n"
    "icc_df.to_csv(OUT + 'icc_reliability.csv', index=False)\n"
    "print('Saved icc_reliability.csv')"
))

# ============================================================
# Cell 12: Year-level distribution check
# ============================================================
cells.append(make_cell(
    "# Check feature distributions across draft years\n"
    "print('=== YEAR-LEVEL FEATURE DISTRIBUTION ===')\n"
    "for feat in ['peak_speed','max_dir_change','path_efficiency','duration']:\n"
    "    print(f'\\n--- {feat} by draft_year ---')\n"
    "    for drill in ['CORNER_ROUTE','HOOK_ROUTE_RIGHT','WHEEL_ROUTE_LEFT']:\n"
    "        df_d = combine_features[(combine_features.drill_name == drill)]\n"
    "        if len(df_d) == 0:\n"
    "            continue\n"
    "        groups = [df_d[df_d.draft_year == y][feat].dropna().values for y in [2023,2024,2025]]\n"
    "        groups = [g for g in groups if len(g) > 0]\n"
    "        if len(groups) < 2:\n"
    "            continue\n"
    "        stat, p = stats.kruskal(*groups)\n"
    "        print(f'  {drill}: Kruskal-Wallis p={p:.4f}')\n"
    "# Check NFL features by season\n"
    "print('\\n--- NFL features by season ---')\n"
    "for feat in ['peak_speed','max_dir_change','path_efficiency']:\n"
    "    groups = [nfl_features[nfl_features.season == s][feat].dropna().values for s in [2023,2024,2025]]\n"
    "    groups = [g for g in groups if len(g) > 0]\n"
    "    if len(groups) >= 2:\n"
    "        stat, p = stats.kruskal(*groups)\n"
    "        print(f'  {feat}: Kruskal-Wallis p={p:.4f}')"
))

# ============================================================
# Cell 13: Player-level features merge
# ============================================================
cells.append(make_cell(
    "# Build player_level_features.csv: combine features + NFL aggregates + traditional combine\n"
    "print('=== BUILDING PLAYER-LEVEL FEATURES ===')\n"
    "# NFL player-level: median route features per player\n"
    "nfl_player = nfl_features.groupby('nfl_id')[feat_cols].median().add_prefix('nfl_').reset_index()\n"
    "# NFL separation stats per player\n"
    "sep_stats = nfl_features.groupby('nfl_id').agg(\n"
    "    sep_mean=('separation','mean'),\n"
    "    sep_median=('separation','median'),\n"
    "    sep_std=('separation','std'),\n"
    "    n_routes=('route_ran','count'),\n"
    "    n_sep=('separation', lambda x: x.notna().sum()),\n"
    ").reset_index()\n"
    "# Traditional combine results\n"
    "trad_combine = combine_results[combine_results.nfl_id.isin(te_ids)][\n"
    "    ['nfl_id','forty','ten_yd_split','three_cone','short_shuttle',\n"
    "     'combine_height','combine_weight','vertical','broad_jump']\n"
    "].copy()\n"
    "# Merge all\n"
    "player_level = trad_combine.merge(player_combine_pivot, on='nfl_id', how='outer')\n"
    "player_level = player_level.merge(nfl_player, on='nfl_id', how='outer')\n"
    "player_level = player_level.merge(sep_stats, on='nfl_id', how='outer')\n"
    "player_level = player_level.merge(players[['nfl_id','display_name','draft_year']], on='nfl_id', how='left')\n"
    "print(f'Player-level features: {player_level.shape}')\n"
    "player_level.to_csv(OUT + 'player_level_features.csv', index=False)\n"
    "print('Saved player_level_features.csv')"
))

# ============================================================
# Cell 14: Save summary and print
# ============================================================
cells.append(make_cell(
    "print('=== PHASE 2 FEATURE ENGINEERING COMPLETE ===')\n"
    "print(f'combine_te_features.csv: {len(combine_features)} attempts')\n"
    "print(f'nfl_te_route_features.csv: {len(nfl_features)} plays')\n"
    "print(f'player_level_features.csv: {len(player_level)} players')\n"
    "print(f'drill_route_mapping.csv: {len(drill_route_mapping)} mappings')\n"
    "print(f'icc_reliability.csv: {len(icc_df)} feature-drill combos')\n"
    "print('All outputs saved to /kaggle/working/')"
))

# ============================================================
# Build notebook JSON
# ============================================================
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("phase2_feature_engineering.ipynb", "w") as f:
    json.dump(nb, f)

print(f"Generated notebook with {len(cells)} cells")
