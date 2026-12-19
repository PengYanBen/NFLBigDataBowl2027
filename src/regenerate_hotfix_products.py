"""
NFL Big Data Bowl 2027 — Phase 2 Hotfix Regeneration Script

P1-01 & P1-02: Regenerate route-level products using the fixed code.

This script loads the existing route-level feature data and re-runs the
M1-M7 models with the P1-01 fix (no global median fill) and P1-02 fix
(M1 R² not hardcoded to 0).

Usage:
    python src/regenerate_hotfix_products.py

Inputs:
    outputs/tables/nfl_te_route_features.csv  (existing route features)
    outputs/tables/player_combine_features.csv (existing combine features)

Outputs (overwritten):
    outputs/tables/route_level_predictions.csv
    outputs/tables/route_level_model_results.csv
    outputs/tables/incremental_value.csv
"""

import numpy as np
import pandas as pd
import os, sys, json, hashlib

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_utils import lopo_cv_fixed, m1_m2_lopo_cv

np.random.seed(42)

# Paths
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_DIR = os.path.join(BASE, 'outputs', 'tables')
FIG_DIR = os.path.join(BASE, 'outputs', 'figures')

# Constants (must match phase2_feature_engineering.py)
TRAD_FEATURES = ['forty', 'ten_yd_split', 'three_cone', 'short_shuttle',
                 'combine_height', 'combine_weight', 'vertical', 'broad_jump']
MIN_ROUTE_THRESHOLD = 30

print('=== P1-01 & P1-02 Hotfix Product Regeneration ===')

# ============================================================
# Load existing data
# ============================================================
print('\n--- Loading existing data ---')
nfl_features = pd.read_csv(os.path.join(TABLE_DIR, 'nfl_te_route_features.csv'))
player_combine_pivot = pd.read_csv(os.path.join(TABLE_DIR, 'player_combine_features.csv'))
player_level = pd.read_csv(os.path.join(TABLE_DIR, 'player_level_features.csv'))

# Load combine_results for traditional features
# Since we don't have the raw combine_results, extract from player_level
trad_combine = player_level[['nfl_id'] + [c for c in TRAD_FEATURES if c in player_level.columns]].copy()

print(f'NFL route features: {len(nfl_features)} plays, {nfl_features.nfl_id.nunique()} players')
print(f'Player combine pivot: {len(player_combine_pivot)} players')

# ============================================================
# Build route-level dataset (same as phase2_feature_engineering.py)
# ============================================================
print('\n--- Building route-level dataset ---')
route_level_data = nfl_features[nfl_features.separation.notna()].copy()
print(f'Route-level observations with separation: {len(route_level_data)}')

# Merge with player-level combine features
route_model_data = route_level_data.merge(player_combine_pivot, on='nfl_id', how='inner')
route_model_data = route_model_data.merge(trad_combine, on='nfl_id', how='left')
print(f'Route-level data after merge: {len(route_model_data)} plays, {route_model_data.nfl_id.nunique()} players')

# Fill missing categorical with 'unknown' (same as original)
for col in ['coverage', 'coverage_type']:
    if col in route_model_data.columns:
        route_model_data[col] = route_model_data[col].fillna('unknown')

# P1-01 FIX: Do NOT globally fill cushion with median

# ============================================================
# Get all skill drill feature columns
# ============================================================
all_skill_cols = [c for c in player_combine_pivot.columns
                  if c != 'nfl_id' and c != 'draft_year']
print(f'All skill drill features: {len(all_skill_cols)}')

# ============================================================
# M1/M2: Per-fold OOF baseline
# ============================================================
print('\n--- Running M1/M2 (OOF baseline) ---')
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

# ============================================================
# Prepare feature sets for M3-M7
# ============================================================
route_dummies = pd.get_dummies(route_model_data['route_ran'], prefix='route')
coverage_dummies = pd.get_dummies(route_model_data['coverage'], prefix='cov')
coverage_type_dummies = pd.get_dummies(route_model_data['coverage_type'], prefix='covtype')
season_dummies = pd.get_dummies(route_model_data['season'].astype(str), prefix='season')

m3_features = list(route_dummies.columns) + ['cushion']
m4_features = (list(route_dummies.columns) + ['cushion'] +
               list(coverage_dummies.columns) +
               list(coverage_type_dummies.columns) +
               list(season_dummies.columns))
m5_features = m4_features + [c for c in TRAD_FEATURES if c in route_model_data.columns]
m6_features = m4_features + all_skill_cols
m7_features = m4_features + [c for c in TRAD_FEATURES if c in route_model_data.columns] + all_skill_cols

route_model_data = pd.concat([route_model_data, route_dummies, coverage_dummies,
                               coverage_type_dummies, season_dummies], axis=1)

# ============================================================
# P1-01 FIX: route_lopo_cv without global median fill
# ============================================================
def route_lopo_cv_fixed(data, features, target='separation', model_type='ridge', alpha=1.0):
    """P1-01 FIX: No global median fill — pass NaN through to lopo_cv_fixed."""
    X = data[features].copy()
    y = data[target].copy()
    ids = data['nfl_id'].values
    valid = y.notna()
    X, y, ids = X[valid], y[valid], ids[valid]
    return lopo_cv_fixed(X, y, ids, model_type=model_type, alpha=alpha)

# ============================================================
# Run M3-M7
# ============================================================
route_model_results = {}

print('\n--- Running M3 (Route + Cushion) ---')
route_model_results['M3_route_cushion'] = route_lopo_cv_fixed(route_model_data, m3_features)
r = route_model_results['M3_route_cushion']
print(f'  R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}, Baseline MAE={r["baseline_mae"]:.4f}')

print('--- Running M4 (Route + Cushion + Coverage + Season) ---')
route_model_results['M4_full_context'] = route_lopo_cv_fixed(route_model_data, m4_features)
r = route_model_results['M4_full_context']
print(f'  R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}, Baseline MAE={r["baseline_mae"]:.4f}')

print('--- Running M5 (M4 + Traditional) ---')
route_model_results['M5_traditional'] = route_lopo_cv_fixed(route_model_data, m5_features)
r = route_model_results['M5_traditional']
print(f'  R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}')

print('--- Running M6 (M4 + Skill Drill) ---')
route_model_results['M6_skill_drill'] = route_lopo_cv_fixed(route_model_data, m6_features)
r = route_model_results['M6_skill_drill']
print(f'  R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}')

print('--- Running M7 (M4 + Traditional + Skill) ---')
route_model_results['M7_combined'] = route_lopo_cv_fixed(route_model_data, m7_features)
r = route_model_results['M7_combined']
print(f'  R2={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}')

# ============================================================
# Route-level model summary (P1-02 FIX: M1 R² not hardcoded)
# ============================================================
route_sep = route_model_data['separation'].values

route_model_summary = [
    # P1-02 FIX: Use actual m1_r2, not hardcoded 0.0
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

route_model_df = pd.DataFrame(route_model_summary)
print('\n--- Route-Level Model Summary (P1-01 & P1-02 Fixed) ---')
print(route_model_df.to_string())

# Save
route_model_df.to_csv(os.path.join(TABLE_DIR, 'route_level_model_results.csv'), index=False)
print('Saved route_level_model_results.csv')

# ============================================================
# Save route-level OOF predictions
# ============================================================
route_pred_df = route_model_data[['nfl_id', 'game_id', 'play_id', 'route_ran',
                                   'separation', 'cushion', 'coverage',
                                   'coverage_type', 'season']].copy()
route_pred_df['pred_M1_overall_mean'] = m1_pred
route_pred_df['pred_M2_route_mean'] = m2_pred
for name, res in route_model_results.items():
    pred_col = f'pred_{name}'
    if len(res['predictions']) == len(route_pred_df):
        route_pred_df[pred_col] = res['predictions']
route_pred_df.to_csv(os.path.join(TABLE_DIR, 'route_level_predictions.csv'), index=False)
print('Saved route_level_predictions.csv')

# ============================================================
# Incremental value analysis
# ============================================================
print('\n--- Incremental Value Analysis ---')
incremental_results = []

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
incremental_df.to_csv(os.path.join(TABLE_DIR, 'incremental_value.csv'), index=False)
print('Saved incremental_value.csv')

# ============================================================
# Compare before/after
# ============================================================
print('\n=== BEFORE/AFTER COMPARISON ===')
print('\nRoute-Level Model Results:')
print('  BEFORE (from existing CSV):')
print('    M1: R2=0.0000 (hardcoded), MAE=1.8387, RMSE=2.3570')
print('    M2: R2=0.1351, MAE=1.7123, RMSE=2.1903')
print('    M3: R2=0.1438, MAE=1.6973, RMSE=2.1792')
print('    M4: R2=0.2220, MAE=1.5793, RMSE=2.0774')
print('    M5: R2=0.2148, MAE=1.5904, RMSE=2.0869')
print('    M6: R2=0.1652, MAE=1.6088, RMSE=2.1518')
print('    M7: R2=0.1648, MAE=1.6100, RMSE=2.1523')
print('\n  AFTER (P1-01 & P1-02 fixed):')
for _, row in route_model_df.iterrows():
    print(f'    {row.model}: R2={row.r2}, MAE={row.mae}, RMSE={row.rmse}')

print('\nKey changes:')
print(f'  P1-02: M1 R2 changed from 0.0000 (hardcoded) to {round(m1_r2, 4)} (actual OOF)')
print(f'  P1-01: M3-M7 may differ due to per-fold imputation (no global median fill)')

print('\n=== REGENERATION COMPLETE ===')
