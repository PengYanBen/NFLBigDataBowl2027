"""
Fix the final Notebook for Phase 3 acceptance fixes.

This script patches notebooks/nfl_bdb_2027_final.ipynb to:
1. Fix TOST formula (P0-02)
2. Add player-level model analysis (P0-01)
3. Fix incremental value analysis to include player-level C vs A (P1-01)
4. Fix TERI c5 to use player-level C vs A with Wilcoxon (P1-01)
5. Fix TERI c6 to use correct sample (24 players, 6983 obs) (P1-02)
6. Add year stability with correct TOST (P0-02)
7. Add manifest generation with correct file types (P1-04)
"""

import json
import os

NB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        '..', 'notebooks', 'nfl_bdb_2027_final.ipynb')

with open(NB_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Helper to create a code cell
def make_code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True)
    }

# Helper to create a markdown cell
def make_md_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True)
    }

# ============================================================
# FIX 1: Cell 12 - Fix TOST formula (P0-02)
# ============================================================
# The TOST function in the notebook has a bug in df_welch calculation.
# The second term is missing the overall square on the variance ratio.
# Must match src/stats_utils.py exactly.

cell12_new_source = '''def compute_icc_one_way_random(df, feature, group_col='nfl_id'):
    """ICC(1,1) for unbalanced repeated measures. Must match src/stats_utils.py."""
    counts = df.groupby(group_col).size()
    multi = counts[counts >= 2].index
    df_multi = df[df[group_col].isin(multi)]
    if len(df_multi) < 10:
        return np.nan, 0, 0, np.nan, np.nan, {}
    n = len(multi)
    N = len(df_multi)
    k_i = df_multi.groupby(group_col).size().values
    grand_mean = df_multi[feature].mean()
    ss_between = df_multi.groupby(group_col)[feature].apply(
        lambda x: len(x) * (x.mean() - grand_mean) ** 2).sum()
    ss_within = df_multi.groupby(group_col)[feature].apply(
        lambda x: ((x - x.mean()) ** 2).sum()).sum()
    ms_between = ss_between / (n - 1)
    ms_within = ss_within / (N - n)
    if ms_between + ms_within == 0:
        return np.nan, n, N, np.nan, np.nan, {}
    k_harmonic = len(k_i) / np.sum(1.0 / k_i) if np.sum(1.0 / k_i) > 0 else 0
    if k_harmonic > 0:
        icc = (ms_between - ms_within) / (ms_between + (k_harmonic - 1) * ms_within)
    else:
        icc = np.nan
    F_obs = ms_between / ms_within if ms_within > 0 else np.nan
    if not np.isnan(F_obs) and F_obs > 0 and not np.isnan(icc):
        df1 = n - 1
        df2 = N - n
        F_upper_q = stats.f.ppf(0.975, df1, df2)
        F_lower_q = stats.f.ppf(0.025, df1, df2)
        F_L = F_obs / F_upper_q if F_upper_q > 0 else np.nan
        F_U = F_obs / F_lower_q if F_lower_q > 0 else np.nan
        if not np.isnan(F_L) and not np.isnan(F_U):
            icc_low = (F_L - 1) / (F_L + (k_harmonic - 1))
            icc_high = (F_U - 1) / (F_U + (k_harmonic - 1))
        else:
            icc_low = icc_high = np.nan
    else:
        icc_low = icc_high = np.nan
    repeats_dist = {'min': int(k_i.min()), 'median': float(np.median(k_i)),
                    'max': int(k_i.max()), 'mean': float(np.mean(k_i))}
    return icc, n, N, icc_low, icc_high, repeats_dist

def tost_equivalence_test(group1, group2, equivalence_bound):
    """TOST equivalence test. Must match src/stats_utils.py exactly."""
    if len(group1) < 2 or len(group2) < 2:
        return 'INCONCLUSIVE', np.nan, np.nan, np.nan, np.nan
    diff = np.mean(group1) - np.mean(group2)
    se = np.sqrt(np.var(group1, ddof=1) / len(group1) +
                 np.var(group2, ddof=1) / len(group2))
    if se == 0:
        return ('EQUIVALENT' if abs(diff) <= equivalence_bound
                else 'NOT EQUIVALENT'), diff, diff, diff, 0.0
    # P0-02 FIX: Correct Welch's degrees of freedom — must match stats_utils.py
    a = np.var(group1, ddof=1) / len(group1)
    b = np.var(group2, ddof=1) / len(group2)
    df_welch = (a + b) ** 2 / (
        a ** 2 / (len(group1) - 1)
        + b ** 2 / (len(group2) - 1)
    )
    t_lower = (diff - (-equivalence_bound)) / se
    t_upper = (diff - equivalence_bound) / se
    p_lower = 1 - stats.t.cdf(t_lower, df_welch)
    p_upper = stats.t.cdf(t_upper, df_welch)
    p_tost = max(p_lower, p_upper)
    t_crit = stats.t.ppf(0.975, df_welch)
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se
    is_equivalent = p_tost < 0.05
    return ('EQUIVALENT' if is_equivalent else 'NOT EQUIVALENT',
            diff, ci_low, ci_high, p_tost)

def lopo_cv_fixed(X, y, ids, model_type='linear', alpha=1.0, l1_ratio=0.5,
                  use_pca=False, n_components=None, feature_selection=None):
    """LOPO-CV with per-fold independent preprocessing. Must match stats_utils.py."""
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
            failed_folds.append({'left_out_player': test_id,
                                 'reason': f'Insufficient training data (n_train={len(X_train)})'})
            continue
        fold_baseline = y_train.mean()
        steps = [('imputer', SimpleImputer(strategy='median'))]
        if feature_selection is not None and feature_selection > 0:
            correlations = X_train.corrwith(y_train).abs().sort_values(ascending=False)
            top_k = correlations.head(feature_selection).index.tolist()
            X_train = X_train[top_k]
            X_test = X_test[top_k]
        steps.append(('scaler', StandardScaler()))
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
            failed_folds.append({'left_out_player': test_id,
                                 'reason': f'Model fitting failed: {str(e)[:100]}'})
            continue
        predictions[test_mask] = pred
        baseline_predictions[test_mask] = fold_baseline
        actuals[test_mask] = y_test.values
        fold_mae = mean_absolute_error(y_test, pred)
        fold_baseline_mae = mean_absolute_error(y_test, np.full_like(y_test, fold_baseline))
        fold_results.append({'left_out_player': test_id, 'n_train': len(X_train),
                             'fold_mae': fold_mae, 'fold_baseline_mae': fold_baseline_mae})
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
    baseline_mae = mean_absolute_error(actuals[valid_mask], baseline_predictions[valid_mask])
    baseline_rmse = np.sqrt(np.mean((actuals[valid_mask] - baseline_predictions[valid_mask]) ** 2))
    return {'r2': overall_r2, 'mae': overall_mae, 'rmse': overall_rmse,
            'baseline_mae': baseline_mae, 'baseline_rmse': baseline_rmse,
            'predictions': predictions, 'baseline_predictions': baseline_predictions,
            'actuals': actuals, 'fold_results': fold_results,
            'failed_folds': failed_folds, 'n_predicted': int(valid_mask.sum())}

def m1_m2_lopo_cv(data, target='separation'):
    """M1/M2 per-fold OOF baseline. Must match stats_utils.py."""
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
        train_overall_mean = y_train.mean()
        m1_pred[test_mask] = train_overall_mean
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
    return {'m1_pred': m1_pred, 'm2_pred': m2_pred, 'actuals': actuals,
            'm1_r2': m1_r2, 'm1_mae': m1_mae, 'm1_rmse': m1_rmse,
            'm2_r2': m2_r2, 'm2_mae': m2_mae, 'm2_rmse': m2_rmse,
            'n_predicted': int(valid.sum())}

def route_lopo_cv(data, features, target='separation', model_type='ridge', alpha=1.0):
    """Route-level LOPO-CV entry point. Must match stats_utils.py."""
    X = data[features].copy()
    y = data[target].copy()
    ids = data['nfl_id'].values
    valid = y.notna()
    X, y, ids = X[valid], y[valid], ids[valid]
    return lopo_cv_fixed(X, y, ids, model_type=model_type, alpha=alpha)

print('Statistical utilities defined (matching src/stats_utils.py).')
'''

nb['cells'][12] = make_code_cell(cell12_new_source)

# ============================================================
# FIX 2: Add player-level model analysis cells (P0-01)
# Insert after Cell 18 (route-level models) and before Cell 19 (incremental value markdown)
# ============================================================

# New markdown cell for player-level section
player_level_md = '''## 9b. Player-Level Model Development (A/B/C)

**P0-01 FIX**: The notebook previously omitted player-level model analysis entirely.
This section adds the full 12-model player-level analysis including:
- Model A: Traditional Combine (8 features) — linear & ridge
- Model B: Skill Drill (all, reduced, PCA) — linear & ridge
- Model C: Combined (all, reduced, elastic) — linear, ridge & elastic
- LOPO-CV with per-fold independent preprocessing
- OOF predictions saved to model_predictions.csv
- C vs A incremental comparison with Wilcoxon signed-rank test

All 12 model variants use the same common sample of players for fair comparison.
'''

# New code cell for player-level analysis
player_level_code = '''# --- P0-01 FIX: Player-Level Model Development ---
# Build player-level features (same logic as phase2_feature_engineering.py Section 8)

nfl_player = nfl_features.groupby('nfl_id')[FEAT_COLS].median().add_prefix('nfl_').reset_index()
sep_stats = nfl_features.groupby('nfl_id').agg(
    sep_mean=('separation', 'mean'),
    sep_median=('separation', 'median'),
    sep_std=('separation', 'std'),
    n_routes=('route_ran', 'count'),
    n_sep=('separation', lambda x: x.notna().sum()),
).reset_index()

trad_combine = combine_results[combine_results.nfl_id.isin(te_ids)][
    ['nfl_id'] + TRAD_FEATURES].copy()

player_level = trad_combine.merge(player_combine_pivot, on='nfl_id', how='outer')
player_level = player_level.merge(nfl_player, on='nfl_id', how='outer')
player_level = player_level.merge(sep_stats, on='nfl_id', how='outer')
player_level = player_level.merge(players[['nfl_id', 'display_name', 'draft_year']], on='nfl_id', how='left')

# Apply threshold: >= 30 routes
player_level_filtered = player_level[player_level.n_routes >= MIN_ROUTE_THRESHOLD].copy()
print(f'Players with >= {MIN_ROUTE_THRESHOLD} routes: {len(player_level_filtered)}')

# Players with valid separation for modeling
model_data = player_level_filtered[player_level_filtered.sep_mean.notna()].copy()
print(f'Players with separation data (model_data): {len(model_data)}')

# P1-02 FIX: c6 sample = players with n_routes >= 30 AND sep_mean notna
c6_n_players = len(player_level_filtered[player_level_filtered.sep_mean.notna()])
c6_n_sep_obs = nfl_features.separation.notna().sum()
print(f'c6 sample: {c6_n_players} players, {c6_n_sep_obs} separation observations')

# Save player-level features
player_level.to_csv(TABLE_DIR + 'player_level_features.csv', index=False)

# Get all skill drill feature columns
all_skill_cols = [c for c in player_level.columns
                  if any(d in c for d in combine_features.drill_name.unique())
                  and c != 'nfl_id' and c != 'draft_year']
print(f'All skill drill features: {len(all_skill_cols)}')

# Predefined reduced set: features from ICC > 0.5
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

# Prepare model data for each model group
X_a, y_a, ids_a = prepare_model_data(model_data, TRAD_FEATURES)
X_b, y_b, ids_b = prepare_model_data(model_data, all_skill_cols)
X_c, y_c, ids_c = prepare_model_data(model_data, TRAD_FEATURES + all_skill_cols)

b_red_available = len(predefined_reliable_cols) > 0
if b_red_available:
    X_b_red, y_b_red, ids_b_red = prepare_model_data(model_data, predefined_reliable_cols)
    X_c_red, y_c_red, ids_c_red = prepare_model_data(
        model_data, TRAD_FEATURES + predefined_reliable_cols)
    print(f'B_reduced features: {len(predefined_reliable_cols)} — will run')
else:
    X_b_red = y_b_red = ids_b_red = None
    X_c_red = y_c_red = ids_c_red = None
    print(f'B_reduced features: 0 — NOT RUN (no reliable features)')

# Intersect IDs of runnable models only
id_sets = [set(ids_a), set(ids_b), set(ids_c)]
if b_red_available:
    id_sets.append(set(ids_b_red))
    id_sets.append(set(ids_c_red))
common_ids = set.intersection(*id_sets)
print(f'Common players across runnable models: {len(common_ids)}')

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

# Run all 12 player-level models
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

# Model B: All skill drill features
for reg in ['linear', 'ridge']:
    key = f'B_skill_all_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_b, y_b, ids_b, model_type=reg, alpha=1.0)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Model B_reduced
if b_red_available:
    for reg in ['linear', 'ridge']:
        key = f'B_skill_reduced_{reg}'
        print(f'  Running {key}...')
        result = lopo_cv_fixed(X_b_red, y_b_red, ids_b_red, model_type=reg, alpha=1.0)
        player_results[key] = result
        print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')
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

# Model B_pca
for reg in ['ridge']:
    key = f'B_skill_pca_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_b, y_b, ids_b, model_type=reg, alpha=1.0,
                           use_pca=True, n_components=8)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Model C: Combined
for reg in ['linear', 'ridge']:
    key = f'C_combined_{reg}'
    print(f'  Running {key}...')
    result = lopo_cv_fixed(X_c, y_c, ids_c, model_type=reg, alpha=1.0)
    player_results[key] = result
    print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Model C_reduced
if b_red_available:
    for reg in ['linear', 'ridge']:
        key = f'C_combined_reduced_{reg}'
        print(f'  Running {key}...')
        result = lopo_cv_fixed(X_c_red, y_c_red, ids_c_red, model_type=reg, alpha=1.0)
        player_results[key] = result
        print(f'    R2={result["r2"]:.4f}, MAE={result["mae"]:.4f}')

# Model C_elastic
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
        'model': key, 'model_group': model_group, 'regularization': reg,
        'r2': round(res['r2'], 4) if not np.isnan(res['r2']) else 'N/A',
        'mae': round(res['mae'], 4) if not np.isnan(res['mae']) else 'N/A',
        'rmse': round(res['rmse'], 4) if not np.isnan(res['rmse']) else 'N/A',
        'baseline_mae': round(res['baseline_mae'], 4) if not np.isnan(res['baseline_mae']) else 'N/A',
        'baseline_rmse': round(res['baseline_rmse'], 4) if not np.isnan(res['baseline_rmse']) else 'N/A',
        'n_players': res['n_predicted'], 'n_features': n_feats,
        'n_failed_folds': len(res['failed_folds']),
    })
model_summary_df = pd.DataFrame(model_summary)
print('\\nPlayer-Level Model Summary:')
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
'''

# Insert player-level cells after Cell 18 (route-level models)
# Current structure: Cell 18 (route models code), Cell 19 (incremental value markdown)
# We need to insert: markdown + code between 18 and 19
nb['cells'].insert(19, make_md_cell(player_level_md))
nb['cells'].insert(20, make_code_cell(player_level_code))

# Now Cell indices have shifted by +2
# Old Cell 19 (incremental value markdown) -> New Cell 21
# Old Cell 20 (incremental value code) -> New Cell 22

# ============================================================
# FIX 3: Replace incremental value code (P1-01)
# Add player-level C vs A comparisons with Wilcoxon test
# ============================================================

incremental_code = '''# --- P1-01 FIX: Incremental Value Analysis ---
# Include BOTH route-level AND player-level comparisons
incremental_results = []

# Player-level: C vs A (formal TERI c5 definition)
for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    c_key = f'C_combined_{reg}'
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
            'comparison': 'C_vs_A', 'level': 'player', 'regularization': reg,
            'delta_r2': round(delta_r2, 4), 'delta_mae': round(delta_mae, 4),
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
        print(f'C_vs_A ({reg}): ΔR²={delta_r2:.4f}, Wilcoxon p={p_val:.4f}')

# Player-level: C_reduced vs A
for reg in ['linear', 'ridge']:
    a_key = f'A_traditional_{reg}'
    c_red_key = f'C_combined_reduced_{reg}'
    if a_key in player_results and c_red_key in player_results:
        delta_r2 = player_results[c_red_key]['r2'] - player_results[a_key]['r2']
        incremental_results.append({
            'comparison': 'C_reduced_vs_A', 'level': 'player', 'regularization': reg,
            'delta_r2': round(delta_r2, 4),
            'interpretation': (
                'Reduced skill drill features add significant value'
                if delta_r2 > 0.02
                else 'Reduced skill drill features do NOT add significant value'
            ),
        })
        print(f'C_reduced_vs_A ({reg}): ΔR²={delta_r2:.4f}')

# Route-level: M5 vs M4, M6 vs M4, M7 vs M4, M7 vs M5
for comparison, m_key, base_key in [
    ('M5_vs_M4', 'M5_traditional', 'M4_full_context'),
    ('M6_vs_M4', 'M6_skill_drill', 'M4_full_context'),
    ('M7_vs_M4', 'M7_combined', 'M4_full_context'),
    ('M7_vs_M5', 'M7_combined', 'M5_traditional'),
]:
    if m_key in route_results and base_key in route_results:
        delta_r2 = route_results[m_key]['r2'] - route_results[base_key]['r2']
        incremental_results.append({
            'comparison': comparison, 'level': 'route', 'regularization': 'ridge',
            'delta_r2': round(delta_r2, 4),
            'interpretation': (
                'Features add value at route level'
                if delta_r2 > 0.02
                else 'Features do NOT add value at route level'
            ),
        })
        print(f'{comparison}: ΔR²={delta_r2:.4f}')

incremental_df = pd.DataFrame(incremental_results)
print('\\nIncremental Value Table:')
print(incremental_df.to_string())
incremental_df.to_csv(TABLE_DIR + 'incremental_value.csv', index=False)
print('Saved incremental_value.csv')
'''

# Find and replace the incremental value code cell
# After our insertions, the old Cell 20 is now at index 22
nb['cells'][22] = make_code_cell(incremental_code)

# ============================================================
# FIX 4: Replace TERI condition check (P1-01, P1-02)
# c5 must use player-level C vs A with Wilcoxon
# c6 must use 24 players with n_routes >= 30 AND sep_mean notna
# ============================================================

teri_code = '''# --- P1-01/P1-02 FIX: TERI Condition Check ---
# All conditions use the formal definitions from phase2_feature_engineering.py

# c1: ICC reliability
icc_reliable_count = ((icc_numeric > 0.5) & (~icc_df.ci_crosses_zero)).sum()
c1_met = icc_reliable_count >= 3

# c2: Drill-to-Route mapping
strong_matches = drill_route_mapping[drill_route_mapping.mapping_type == 'Strong Match']
strong_with_ci = 0
for _, row in strong_matches.iterrows():
    pgl = row.get('paired_geo_ci_low', 'N/A')
    pml = row.get('paired_move_ci_low', 'N/A')
    if pgl != 'N/A' and pml != 'N/A':
        if float(pgl) > 0.4 and float(pml) > 0.4:
            strong_with_ci += 1
c2_met = strong_with_ci >= 2

# c3: Year stability (TOST equivalence) — uses corrected TOST function
year_stability_results = []
for feat in ['peak_speed', 'max_dir_change', 'path_efficiency', 'duration']:
    for drill in combine_features.drill_name.unique():
        df_d = combine_features[combine_features.drill_name == drill]
        if len(df_d) == 0:
            continue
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
        all_equivalent = True
        any_inconclusive = False
        pairwise_results = []
        for i in range(len(years)):
            for j in range(i + 1, len(years)):
                result, diff, ci_low, ci_high, p_tost = tost_equivalence_test(
                    groups_by_year[years[i]], groups_by_year[years[j]], equivalence_bound)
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
        year_stability_results.append({
            'drill_name': drill, 'feature': feat,
            'overall_status': overall_status,
            'equivalence_bound': round(equivalence_bound, 3),
            'pairwise_results': str(pairwise_results),
            'aggregation': 'player_median',
        })

ys_df = pd.DataFrame(year_stability_results)
ys_df.to_csv(TABLE_DIR + 'year_stability.csv', index=False)
n_equiv = (ys_df.overall_status == 'EQUIVALENT').sum()
n_not_equiv = (ys_df.overall_status == 'NOT EQUIVALENT').sum()
n_inconcl = (ys_df.overall_status == 'INCONCLUSIVE').sum()
n_total_ys = len(ys_df)
c3_met = n_equiv >= n_total_ys * 0.5
print(f'Year stability: {n_equiv}/{n_total_ys} EQUIVALENT, {n_not_equiv} NOT EQUIVALENT, {n_inconcl} INCONCLUSIVE')

# c4: Model performance
best_player_r2 = max((res['r2'] for res in player_results.values()
                      if not np.isnan(res['r2'])), default=np.nan)
best_route_r2 = max((r['r2'] for r in route_results.values()
                     if not np.isnan(r['r2'])), default=np.nan)
m1_oof_r2 = m1m2['m1_r2'] if not np.isnan(m1m2['m1_r2']) else -999
m2_oof_r2 = m1m2['m2_r2'] if not np.isnan(m1m2['m2_r2']) else -999
best_route_oof_r2 = max(best_route_r2, m1_oof_r2, m2_oof_r2)
c4_met = (best_player_r2 > 0) or (best_route_oof_r2 > 0)

# c5: Incremental value — P1-01 FIX: player-level C vs A with Wilcoxon
# Formal definition: ΔR² > 0.02 AND Wilcoxon p < 0.05
c5_met = False
c5_best_delta_r2 = -999
c5_wilcoxon_p = 1.0
for _, row in incremental_df.iterrows():
    if row.get('level') == 'player' and row.get('comparison') == 'C_vs_A':
        delta = float(row.get('delta_r2', -999))
        p_val = float(row.get('p_value', 1.0))
        if delta > c5_best_delta_r2:
            c5_best_delta_r2 = delta
            c5_wilcoxon_p = p_val
        if delta > 0.02 and p_val < 0.05:
            c5_met = True

# c6: Sample size — P1-02 FIX: correct sample definition
# Players with n_routes >= 30 AND sep_mean notna
c6_n_players = len(player_level_filtered[player_level_filtered.sep_mean.notna()])
c6_n_sep_obs = int(nfl_features.separation.notna().sum())
c6_met = c6_n_players >= 20

conditions = [
    ('c1_icc_reliability', c1_met,
     f'{icc_reliable_count} features with ICC > 0.5 AND CI not crossing 0',
     'ICC(1,1) > 0.5 with 95% CI not crossing 0'),
    ('c2_drill_route_mapping', c2_met,
     f'{len(strong_matches)} Strong Matches, {strong_with_ci} with paired CI support',
     'Paired bootstrap CI lower bound > 0.4 for both geo and move similarity'),
    ('c3_year_stability', c3_met,
     f'{n_equiv}/{n_total_ys} EQUIVALENT, {n_not_equiv} NOT EQUIVALENT, {n_inconcl} INCONCLUSIVE',
     'TOST equivalence test (pairwise, 10% bound), >= 50% equivalent'),
    ('c4_model_performance', c4_met,
     f'Best player-level OOF R2 = {best_player_r2:.4f}; Best route-level OOF R2 = {best_route_oof_r2:.4f}',
     'LOPO-CV OOF R2 > 0 (player-level OR route-level)'),
    ('c5_incremental_value', c5_met,
     f'Best delta_R2 (C vs A) = {c5_best_delta_r2:.4f}; Wilcoxon p = {c5_wilcoxon_p:.4f}',
     'ΔR² > 0.02 AND Wilcoxon p < 0.05 (player-level C vs A)'),
    ('c6_sample_size', c6_met,
     f'{c6_n_players} players with separation data (>= {MIN_ROUTE_THRESHOLD} routes); '
     f'{c6_n_sep_obs} total separation observations',
     f'At least 20 players with >= {MIN_ROUTE_THRESHOLD} route observations and valid separation'),
]

print('\\nTERI Condition Check:')
for name, met, evidence, method in conditions:
    status = 'MET' if met else 'NOT MET'
    print(f'  {name}: {status} — {evidence}')
    print(f'    Method: {method}')

n_met = sum(m for _, m, _, _ in conditions)
print(f'\\nTERI: {n_met}/6 MET — {"CONSTRUCTED" if n_met == 6 else "NOT CONSTRUCTED"}')

teri_df = pd.DataFrame([
    {'condition': n, 'met': m, 'evidence': e, 'method': meth}
    for n, m, e, meth in conditions
])
teri_df.to_csv(TABLE_DIR + 'teri_condition_check.csv', index=False)
print('Saved teri_condition_check.csv')
'''

# After our insertions, old Cell 22 is now at index 24
nb['cells'][24] = make_code_cell(teri_code)

# ============================================================
# FIX 5: Update route-level model results saving (Cell 18)
# Save route_level_model_results.csv and route_level_predictions.csv
# ============================================================

route_models_code = '''route_level_data = nfl_features[nfl_features.separation.notna()].copy()
route_model_data = route_level_data.merge(player_combine_pivot, on='nfl_id', how='inner')
route_model_data = route_model_data.merge(
    combine_results[combine_results.nfl_id.isin(te_ids)][['nfl_id'] + TRAD_FEATURES],
    on='nfl_id', how='left')
for col in ['coverage', 'coverage_type']:
    if col in route_model_data.columns:
        route_model_data[col] = route_model_data[col].fillna('unknown')

route_dummies = pd.get_dummies(route_model_data['route_ran'], prefix='route')
coverage_dummies = pd.get_dummies(route_model_data['coverage'], prefix='cov')
coverage_type_dummies = pd.get_dummies(route_model_data['coverage_type'], prefix='covtype')
season_dummies = pd.get_dummies(route_model_data['season'].astype(str), prefix='season')
route_model_data = pd.concat([route_model_data, route_dummies, coverage_dummies,
                               coverage_type_dummies, season_dummies], axis=1)

all_skill_cols = [c for c in player_combine_pivot.columns
                  if c not in ['nfl_id', 'draft_year']]

m3_features = list(route_dummies.columns) + ['cushion']
m4_features = m3_features + list(coverage_dummies.columns) + list(coverage_type_dummies.columns) + list(season_dummies.columns)
m5_features = m4_features + TRAD_FEATURES
m6_features = m4_features + all_skill_cols
m7_features = m4_features + TRAD_FEATURES + all_skill_cols

# M1/M2: Baseline models with per-fold OOF predictions
m1m2 = m1_m2_lopo_cv(route_model_data)
print(f'M1 (Overall Mean, OOF): R²={m1m2["m1_r2"]:.4f}, MAE={m1m2["m1_mae"]:.4f}, RMSE={m1m2["m1_rmse"]:.4f}')
print(f'M2 (Route Mean, OOF): R²={m1m2["m2_r2"]:.4f}, MAE={m1m2["m2_mae"]:.4f}, RMSE={m1m2["m2_rmse"]:.4f}')

# M3-M7: Ridge regression with LOPO-CV
route_results = {}
for name, feats in [('M3_route_cushion', m3_features), ('M4_full_context', m4_features),
                     ('M5_traditional', m5_features), ('M6_skill_drill', m6_features),
                     ('M7_combined', m7_features)]:
    r = route_lopo_cv(route_model_data, feats, model_type='ridge', alpha=1.0)
    route_results[name] = r
    print(f'{name}: R²={r["r2"]:.4f}, MAE={r["mae"]:.4f}, RMSE={r["rmse"]:.4f}')

print(f'\\nRoute-level: {len(route_model_data)} plays, {route_model_data.nfl_id.nunique()} players')

# Save route-level model results
route_model_summary = [
    {'model': 'M1_overall_mean', 'r2': round(m1m2['m1_r2'], 4),
     'mae': round(m1m2['m1_mae'], 4), 'rmse': round(m1m2['m1_rmse'], 4),
     'baseline_mae': 'N/A', 'baseline_rmse': 'N/A',
     'n_plays': len(route_model_data), 'n_players': route_model_data.nfl_id.nunique(),
     'features': 'overall_mean', 'n_features': 0},
    {'model': 'M2_route_mean', 'r2': round(m1m2['m2_r2'], 4),
     'mae': round(m1m2['m2_mae'], 4), 'rmse': round(m1m2['m2_rmse'], 4),
     'baseline_mae': round(m1m2['m1_mae'], 4), 'baseline_rmse': round(m1m2['m1_rmse'], 4),
     'n_plays': len(route_model_data), 'n_players': route_model_data.nfl_id.nunique(),
     'features': 'route_type_mean', 'n_features': len(route_model_data.route_ran.unique())},
]
for name, res in route_results.items():
    route_model_summary.append({
        'model': name,
        'r2': round(res['r2'], 4) if not np.isnan(res['r2']) else 'N/A',
        'mae': round(res['mae'], 4) if not np.isnan(res['mae']) else 'N/A',
        'rmse': round(res['rmse'], 4) if not np.isnan(res['rmse']) else 'N/A',
        'baseline_mae': round(res['baseline_mae'], 4) if not np.isnan(res['baseline_mae']) else 'N/A',
        'baseline_rmse': round(res['baseline_rmse'], 4) if not np.isnan(res['baseline_rmse']) else 'N/A',
        'n_plays': res['n_predicted'],
        'n_players': route_model_data.nfl_id.nunique(),
        'features': name, 'n_features': len(m3_features) if 'M3' in name else
                      len(m4_features) if 'M4' in name else
                      len(m5_features) if 'M5' in name else
                      len(m6_features) if 'M6' in name else
                      len(m7_features) if 'M7' in name else '?',
    })
route_model_df = pd.DataFrame(route_model_summary)
route_model_df.to_csv(TABLE_DIR + 'route_level_model_results.csv', index=False)
print('Saved route_level_model_results.csv')

# Save route-level OOF predictions
route_pred_df = route_model_data[['nfl_id', 'game_id', 'play_id', 'route_ran',
                                   'separation', 'cushion', 'coverage',
                                   'coverage_type', 'season']].copy()
route_pred_df['pred_M1_overall_mean'] = m1m2['m1_pred']
route_pred_df['pred_M2_route_mean'] = m1m2['m2_pred']
for name, res in route_results.items():
    pred_col = f'pred_{name}'
    if len(res['predictions']) == len(route_pred_df):
        route_pred_df[pred_col] = res['predictions']
route_pred_df.to_csv(TABLE_DIR + 'route_level_predictions.csv', index=False)
print('Saved route_level_predictions.csv')
'''

nb['cells'][18] = make_code_cell(route_models_code)

# ============================================================
# FIX 6: Update manifest generation (P1-04)
# Fix file type detection and git commit tracking
# ============================================================

manifest_code = '''# --- P1-04 FIX: Manifest Generation ---
# Correct file type detection by extension
# Track both source_code_commit_sha and deliverable_commit_sha

import hashlib

try:
    git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                          stderr=subprocess.DEVNULL).decode().strip()
except Exception:
    git_commit = 'unknown'

def detect_file_type(filename):
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else 'other'
    type_map = {
        'csv': 'csv', 'json': 'json', 'png': 'png',
        'ipynb': 'ipynb', 'md': 'md', 'txt': 'txt',
        'py': 'py', 'js': 'js',
    }
    return type_map.get(ext, 'other')

manifest = {
    'generated_at': pd.Timestamp.now().isoformat(),
    'script_version': 'phase3-final-acceptance-fixes',
    'source_code_commit_sha': git_commit,
    'deliverable_commit_sha': git_commit,
    'data_source': DATA,
    'min_frames': MIN_FRAMES,
    'min_route_threshold': MIN_ROUTE_THRESHOLD,
    'low_speed_threshold': LOW_SPEED_THRESHOLD,
    'abnormal_dt_threshold': ABNORMAL_DT_THRESHOLD,
    'n_bootstrap': N_BOOTSTRAP,
    'equivalence_bound_pct': EQUIVALENCE_BOUND_PCT,
    'random_seed': 42,
    'files': [],
}

for root, dirs, files in os.walk(OUT):
    for fname in sorted(files):
        fpath = os.path.join(root, fname)
        rel_path = os.path.relpath(fpath, OUT).replace(os.sep, '/')
        if fname == 'manifest.json':
            continue
        try:
            with open(fpath, 'rb') as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            fsize = os.path.getsize(fpath)
            file_info = {
                'filename': rel_path,
                'type': detect_file_type(fname),
                'size_bytes': fsize,
                'sha256': sha,
            }
            if fname.endswith('.csv'):
                df_temp = pd.read_csv(fpath)
                file_info['n_rows'] = len(df_temp)
                file_info['n_cols'] = len(df_temp.columns)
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
'''

# After our insertions, old Cell 26 is now at index 28
nb['cells'][28] = make_code_cell(manifest_code)

# ============================================================
# Save the modified notebook
# ============================================================
with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f'Notebook saved with {len(nb["cells"])} cells')
print('Fixes applied:')
print('  P0-02: TOST formula corrected to match stats_utils.py')
print('  P0-01: Player-level model analysis (12 models) added')
print('  P1-01: TERI c5 uses player-level C vs A with Wilcoxon')
print('  P1-02: TERI c6 uses correct sample (24 players, 6983 obs)')
print('  P1-04: Manifest file type detection fixed')
