"""
NFL Big Data Bowl 2027 — Statistical Utilities Module

P1-04 HOTFIX: Extracted from phase2_feature_engineering.py so that tests
can import and verify the actual production functions rather than
copying formulas.

This module contains the pure statistical / model-assist functions that
are independently testable.  The main script imports from here so there
is a single source of truth.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer


# ============================================================
# ICC(1,1) — One-way random effects, single measurement
# ============================================================

def compute_icc_one_way_random(df, feature, group_col='nfl_id'):
    """
    ICC(1,1) for unbalanced repeated measures.

    CI uses the observed F value (Shrout & Fleiss 1979):
        F_L = F_obs / F_{1-a/2}(df1, df2)
        F_U = F_obs / F_{a/2}(df1, df2)
        ICC_low  = (F_L - 1) / (F_L + (k_harmonic - 1))
        ICC_high = (F_U - 1) / (F_U + (k_harmonic - 1))

    Returns
    -------
    icc : float
    n_players : int
    n_total : int
    icc_ci_low : float
    icc_ci_high : float
    repeats_dist : dict
    """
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
        lambda x: len(x) * (x.mean() - grand_mean) ** 2
    ).sum()
    ss_within = df_multi.groupby(group_col)[feature].apply(
        lambda x: ((x - x.mean()) ** 2).sum()
    ).sum()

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

    repeats_dist = {
        'min': int(k_i.min()),
        'median': float(np.median(k_i)),
        'max': int(k_i.max()),
        'mean': float(np.mean(k_i)),
    }
    return icc, n, N, icc_low, icc_high, repeats_dist


# ============================================================
# TOST Equivalence Test
# ============================================================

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
    se = np.sqrt(np.var(group1, ddof=1) / len(group1) +
                 np.var(group2, ddof=1) / len(group2))
    if se == 0:
        return ('EQUIVALENT' if abs(diff) <= equivalence_bound
                else 'NOT EQUIVALENT'), diff, diff, diff, 0.0

    df_welch = (np.var(group1, ddof=1) / len(group1) +
                np.var(group2, ddof=1) / len(group2)) ** 2 / \
               ((np.var(group1, ddof=1) / len(group1)) ** 2 / (len(group1) - 1) +
                (np.var(group2, ddof=1) / len(group2)) ** 2 / (len(group2) - 1))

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


# ============================================================
# LOPO-CV with per-fold independent preprocessing
# ============================================================

def lopo_cv_fixed(X, y, ids, model_type='linear', alpha=1.0, l1_ratio=0.5,
                  use_pca=False, n_components=None, feature_selection=None):
    """
    Strict Leave-One-Player-Out CV.

    Each fold independently:
    1. Computes its own training-set mean baseline
    2. Performs imputation, scaling, feature selection, PCA — all within train fold
    3. Saves OOF predictions and baseline OOF predictions
    4. Reports fold failures with reasons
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
            steps.append(('model', ElasticNet(alpha=alpha, l1_ratio=l1_ratio,
                                               max_iter=5000)))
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
        fold_baseline_mae = mean_absolute_error(
            y_test, np.full_like(y_test, fold_baseline))
        fold_results.append({
            'left_out_player': test_id,
            'n_train': len(X_train),
            'fold_mae': fold_mae,
            'fold_baseline_mae': fold_baseline_mae,
        })

    valid_mask = ~np.isnan(predictions) & ~np.isnan(actuals)
    if valid_mask.sum() < 2:
        return {'r2': np.nan, 'mae': np.nan, 'rmse': np.nan,
                'baseline_mae': np.nan, 'baseline_rmse': np.nan,
                'predictions': predictions,
                'baseline_predictions': baseline_predictions,
                'actuals': actuals, 'fold_results': fold_results,
                'failed_folds': failed_folds, 'n_predicted': 0}

    overall_r2 = r2_score(actuals[valid_mask], predictions[valid_mask])
    overall_mae = mean_absolute_error(actuals[valid_mask], predictions[valid_mask])
    overall_rmse = np.sqrt(np.mean(
        (actuals[valid_mask] - predictions[valid_mask]) ** 2))
    baseline_mae = mean_absolute_error(
        actuals[valid_mask], baseline_predictions[valid_mask])
    baseline_rmse = np.sqrt(np.mean(
        (actuals[valid_mask] - baseline_predictions[valid_mask]) ** 2))

    return {
        'r2': overall_r2, 'mae': overall_mae, 'rmse': overall_rmse,
        'baseline_mae': baseline_mae, 'baseline_rmse': baseline_rmse,
        'predictions': predictions,
        'baseline_predictions': baseline_predictions,
        'actuals': actuals, 'fold_results': fold_results,
        'failed_folds': failed_folds,
        'n_predicted': int(valid_mask.sum()),
    }


# ============================================================
# M1/M2 per-fold OOF baseline
# ============================================================

def m1_m2_lopo_cv(data, target='separation'):
    """
    M1 (overall mean) and M2 (route mean) with per-fold OOF predictions.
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

    return {
        'm1_pred': m1_pred, 'm2_pred': m2_pred, 'actuals': actuals,
        'm1_r2': m1_r2, 'm1_mae': m1_mae, 'm1_rmse': m1_rmse,
        'm2_r2': m2_r2, 'm2_mae': m2_mae, 'm2_rmse': m2_rmse,
        'n_predicted': int(valid.sum()),
    }


# ============================================================
# Route-level LOPO-CV entry point
# ============================================================

def route_lopo_cv(data, features, target='separation', model_type='ridge',
                  alpha=1.0):
    """
    Route-level LOPO-CV with player grouping.

    This is the production entry point for M3–M7 route-level models.
    It extracts features and target from a DataFrame, filters out rows
    where the target is NaN, and delegates to ``lopo_cv_fixed``.

    P1-01 FIX: No global median fill — missing values are passed through
    to ``lopo_cv_fixed``, where ``SimpleImputer`` fits on each training
    fold only.  This ensures test players' data cannot influence the
    imputation median.
    """
    X = data[features].copy()
    y = data[target].copy()
    ids = data['nfl_id'].values

    valid = y.notna()
    X, y, ids = X[valid], y[valid], ids[valid]

    return lopo_cv_fixed(X, y, ids, model_type=model_type, alpha=alpha)
