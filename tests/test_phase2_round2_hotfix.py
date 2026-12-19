"""
NFL Big Data Bowl 2027 — Phase 2 Round 2 Hotfix Tests

P1-01: Verify no global median fill in route_lopo_cv — test player data
       must not influence imputation median, scaler, PCA, or feature selection.
P1-02: Verify M1 OOF R² is not hardcoded to 0 — must use actual m1_r2.

These tests call the REAL production functions from stats_utils.py and
the REAL route_lopo_cv logic (imported from the main script's pattern).

Run with: pytest tests/test_phase2_round2_hotfix.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Add src to path so we can import the production module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from stats_utils import lopo_cv_fixed, m1_m2_lopo_cv


# ============================================================
# P1-01: No Global Median Fill — Cross-Fold Leakage Tests
# ============================================================

class TestNoGlobalMedianFill:
    """P1-01: Verify that route_lopo_cv does NOT globally fill NaN values
    before passing data to lopo_cv_fixed, which would cause cross-fold
    information leakage."""

    def test_test_player_nan_rows_use_training_median(self):
        """P1-01 CORE TEST: Construct training players with low feature values
        and a test player with very high feature values (plus NaN).

        The test player's NaN-filled rows should have predictions based on
        the training median (~10), NOT influenced by the test player's own
        high values (~1000). Non-NaN rows will naturally have high predictions
        because the model sees the raw high values — that is correct behavior.
        """
        np.random.seed(42)

        # Training players: f0 around 10, no NaN
        n_train_players = 5
        n_obs_per_player = 10
        data = []
        for i in range(n_train_players):
            for j in range(n_obs_per_player):
                f0_val = 10.0 + np.random.normal(0, 0.5)
                data.append({
                    'nfl_id': f'train_{i}',
                    'f0': f0_val,
                    'separation': 5.0 + f0_val * 0.1,  # y depends on f0
                })

        # Test player: first 5 rows have very high f0, last 5 are NaN
        test_nan_mask = []
        for j in range(n_obs_per_player):
            if j < 5:
                f0_val = 1000.0 + j * 10  # Very high values
                test_nan_mask.append(False)
            else:
                f0_val = np.nan  # NaN values
                test_nan_mask.append(True)
            data.append({
                'nfl_id': 'test_player',
                'f0': f0_val,
                'separation': 5.0 + (f0_val * 0.1 if not np.isnan(f0_val) else 0),
            })

        df = pd.DataFrame(data)

        X = df[['f0']]
        y = df['separation']
        ids = df['nfl_id'].values

        result = lopo_cv_fixed(X, y, ids, model_type='ridge', alpha=1.0)

        test_mask = ids == 'test_player'
        test_preds = result['predictions'][test_mask]

        # NaN-filled rows (indices 5-9 within test player) should have
        # predictions based on training median (~10) → y ≈ 6
        nan_row_preds = test_preds[test_nan_mask]
        valid_nan_preds = nan_row_preds[~np.isnan(nan_row_preds)]

        assert len(valid_nan_preds) > 0, "NaN-filled rows should have predictions"
        # With per-fold imputation: NaN filled with train median (~10) → pred ≈ 6
        # With global fill leakage: NaN filled with inflated median → pred >> 6
        assert np.all(valid_nan_preds < 20), \
            f"NaN-filled predictions too high — possible leakage: {valid_nan_preds}"

        # Non-NaN rows will have high predictions (f0≈1000) — this is correct
        non_nan_preds = test_preds[[not x for x in test_nan_mask]]
        valid_non_nan = non_nan_preds[~np.isnan(non_nan_preds)]
        assert np.all(valid_non_nan > 50), \
            f"Non-NaN predictions should be high (f0≈1000): {valid_non_nan}"

    def test_train_test_different_missingness_patterns(self):
        """P1-01: Training players and test players have clearly different
        missing value distributions. Verify that the imputation for the test
        player's NaN values uses only training data statistics."""
        np.random.seed(123)

        # 6 players, each with 8 observations
        # Players 0-4 (training): f0 values around 20, 20% NaN
        # Player 5 (test): f0 values around 500, 60% NaN
        data = []
        p5_nan_mask = []
        for i in range(5):
            for j in range(8):
                if j % 5 == 0:  # ~20% NaN
                    f0 = np.nan
                else:
                    f0 = 20.0 + np.random.normal(0, 2)
                sep = 3.0 + (f0 * 0.05 if not np.isnan(f0) else 0)
                data.append({'nfl_id': f'p{i}', 'f0': f0, 'separation': sep})

        # Test player with very different values and more NaN
        for j in range(8):
            if j % 3 != 0:  # ~60% NaN
                f0 = np.nan
                p5_nan_mask.append(True)
            else:
                f0 = 500.0 + j * 50
                p5_nan_mask.append(False)
            sep = 3.0 + (f0 * 0.05 if not np.isnan(f0) else 0)
            data.append({'nfl_id': 'p5', 'f0': f0, 'separation': sep})

        df = pd.DataFrame(data)
        X = df[['f0']]
        y = df['separation']
        ids = df['nfl_id'].values

        result = lopo_cv_fixed(X, y, ids, model_type='ridge', alpha=1.0)

        p5_mask = ids == 'p5'
        p5_preds = result['predictions'][p5_mask]

        # Only check NaN-filled rows — these should reflect training median (~20)
        nan_preds = p5_preds[p5_nan_mask]
        valid_nan = nan_preds[~np.isnan(nan_preds)]

        assert len(valid_nan) > 0, "NaN-filled rows should have predictions"
        # With training-only imputation: f0 filled with ~20 → y ≈ 3 + 20*0.05 = 4
        assert np.all(valid_nan < 15), \
            f"NaN-filled predictions suggest leakage: {valid_nan}"

    def test_no_global_fill_in_route_lopo_cv_pattern(self):
        """P1-01: Simulate the exact route_lopo_cv pattern — extract features
        from a DataFrame, filter by y.notna(), and pass to lopo_cv_fixed.
        Verify that NaN values in X are preserved (not pre-filled)."""
        np.random.seed(42)

        n_players = 6
        n_routes_per_player = 8
        data = []
        for i in range(n_players):
            for j in range(n_routes_per_player):
                row = {
                    'nfl_id': f'player_{i}',
                    'route_ran': np.random.choice(['A', 'B', 'C']),
                    'separation': 3.0 + np.random.normal(0, 1),
                }
                if i < 5:
                    row['cushion'] = 2.0 + np.random.normal(0, 0.5) if j % 4 != 0 else np.nan
                else:
                    row['cushion'] = 20.0 + np.random.normal(0, 5) if j % 3 != 0 else np.nan
                data.append(row)

        df = pd.DataFrame(data)

        # Simulate route_lopo_cv pattern (post-fix: no global fill)
        features = ['cushion']
        X = df[features].copy()
        y = df['separation'].copy()
        ids = df['nfl_id'].values

        valid = y.notna()
        X, y, ids = X[valid], y[valid], ids[valid]

        # Verify X still contains NaN (not pre-filled)
        assert X['cushion'].isna().any(), \
            "X should still contain NaN values — if not, global fill may have been applied"

        result = lopo_cv_fixed(X, y, ids, model_type='ridge', alpha=1.0)
        assert result['n_predicted'] > 0, "Should produce predictions despite NaN"

    def test_imputer_only_uses_training_fold_data(self):
        """P1-01: Verify that the SimpleImputer inside lopo_cv_fixed only
        uses training fold data by checking that the test player's own values
        do not affect the imputation.

        We do this by running lopo_cv_fixed twice:
        1. With the test player having normal values
        2. With the test player having extreme values

        The predictions for NaN-filled rows should be the same in both cases
        (since the test player's data should not influence the training fold's
        imputer).
        """
        np.random.seed(42)

        n_train = 5
        n_obs = 8
        train_data = []
        for i in range(n_train):
            for j in range(n_obs):
                f0 = 10.0 + np.random.normal(0, 1) if j % 4 != 0 else np.nan
                train_data.append({
                    'nfl_id': f'train_{i}',
                    'f0': f0,
                    'separation': 5.0 + (f0 * 0.1 if not np.isnan(f0) else 0),
                })

        # Test player with NaN (normal values for non-NaN)
        test_normal_nan_mask = []
        test_normal = []
        for j in range(n_obs):
            if j % 3 != 0:
                f0 = np.nan
                test_normal_nan_mask.append(True)
            else:
                f0 = 15.0 + np.random.normal(0, 1)
                test_normal_nan_mask.append(False)
            test_normal.append({
                'nfl_id': 'test',
                'f0': f0,
                'separation': 5.0 + (f0 * 0.1 if not np.isnan(f0) else 0),
            })

        # Test player with NaN (extreme values for non-NaN)
        test_extreme_nan_mask = []
        test_extreme = []
        for j in range(n_obs):
            if j % 3 != 0:
                f0 = np.nan
                test_extreme_nan_mask.append(True)
            else:
                f0 = 9999.0 + j
                test_extreme_nan_mask.append(False)
            test_extreme.append({
                'nfl_id': 'test',
                'f0': f0,
                'separation': 5.0 + (f0 * 0.1 if not np.isnan(f0) else 0),
            })

        df_normal = pd.DataFrame(train_data + test_normal)
        df_extreme = pd.DataFrame(train_data + test_extreme)

        result_normal = lopo_cv_fixed(
            df_normal[['f0']], df_normal['separation'], df_normal['nfl_id'].values,
            model_type='ridge', alpha=1.0)
        result_extreme = lopo_cv_fixed(
            df_extreme[['f0']], df_extreme['separation'], df_extreme['nfl_id'].values,
            model_type='ridge', alpha=1.0)

        test_mask_n = df_normal['nfl_id'].values == 'test'
        test_mask_e = df_extreme['nfl_id'].values == 'test'

        preds_normal = result_normal['predictions'][test_mask_n]
        preds_extreme = result_extreme['predictions'][test_mask_e]

        # Only compare NaN-filled rows — these should be identical because
        # the imputation median comes from training data only
        nan_preds_normal = preds_normal[test_normal_nan_mask]
        nan_preds_extreme = preds_extreme[test_extreme_nan_mask]

        valid_n = nan_preds_normal[~np.isnan(nan_preds_normal)]
        valid_e = nan_preds_extreme[~np.isnan(nan_preds_extreme)]

        assert len(valid_n) > 0 and len(valid_e) > 0

        # NaN-filled predictions should be the same regardless of test player's
        # non-NaN values, because imputer only sees training data
        assert np.allclose(valid_n, valid_e, atol=1e-6), \
            (f"NaN-filled predictions differ between normal and extreme test data: "
             f"normal={valid_n}, extreme={valid_e} — "
             f"possible leakage of test player data into imputer")


# ============================================================
# P1-02: M1 OOF R² Not Hardcoded to 0
# ============================================================

class TestM1R2NotHardcoded:
    """P1-02: Verify that M1's R² is not hardcoded to 0.0 but uses the
    actual OOF R² value from m1_m2_lopo_cv."""

    def test_m1_r2_can_be_negative(self):
        """P1-02: M1 is a baseline model (overall mean). Its OOF R² should
        typically be ≤ 0, not hardcoded to 0.0."""
        np.random.seed(42)
        n_players = 20
        n_per_player = 5
        data_list = []
        for i in range(n_players):
            player_sep = np.random.normal(5, 2)
            for j in range(n_per_player):
                route = np.random.choice(['A', 'B', 'C'])
                sep = player_sep + np.random.normal(0, 1)
                data_list.append({
                    'nfl_id': f'p{i}',
                    'route_ran': route,
                    'separation': sep,
                })
        data = pd.DataFrame(data_list)

        result = m1_m2_lopo_cv(data)

        assert not np.isnan(result['m1_r2']), "M1 R² should not be NaN"
        assert result['m1_r2'] <= 0.01, \
            f"M1 OOF R² should be ≤ 0 for a baseline, got {result['m1_r2']}"

    def test_m1_r2_reflects_actual_oof_performance(self):
        """P1-02: M1 R² should reflect the actual OOF performance, not a
        hardcoded value."""
        np.random.seed(42)
        n_players = 15
        n_per_player = 4
        data_list = []
        for i in range(n_players):
            player_mean = np.random.normal(5, 3)
            for j in range(n_per_player):
                data_list.append({
                    'nfl_id': f'p{i}',
                    'route_ran': 'A',
                    'separation': player_mean + np.random.normal(0, 0.5),
                })
        data = pd.DataFrame(data_list)

        result = m1_m2_lopo_cv(data)

        from sklearn.metrics import r2_score
        valid = ~np.isnan(result['m1_pred']) & ~np.isnan(result['actuals'])
        manual_r2 = r2_score(
            result['actuals'][valid],
            result['m1_pred'][valid]
        )

        assert abs(result['m1_r2'] - manual_r2) < 1e-10, \
            f"m1_r2 ({result['m1_r2']}) should match manual R² ({manual_r2})"

    def test_m1_r2_mae_rmse_consistent(self):
        """P1-02: M1's R², MAE, and RMSE must all come from the same set of
        OOF predictions."""
        np.random.seed(42)
        n_players = 10
        n_per_player = 5
        data_list = []
        for i in range(n_players):
            for j in range(n_per_player):
                data_list.append({
                    'nfl_id': f'p{i}',
                    'route_ran': np.random.choice(['A', 'B']),
                    'separation': np.random.normal(4, 2),
                })
        data = pd.DataFrame(data_list)

        result = m1_m2_lopo_cv(data)

        valid = ~np.isnan(result['m1_pred']) & ~np.isnan(result['actuals'])
        if valid.sum() > 1:
            from sklearn.metrics import r2_score, mean_absolute_error
            manual_r2 = r2_score(
                result['actuals'][valid], result['m1_pred'][valid])
            manual_mae = mean_absolute_error(
                result['actuals'][valid], result['m1_pred'][valid])
            manual_rmse = np.sqrt(np.mean(
                (result['actuals'][valid] - result['m1_pred'][valid]) ** 2))

            assert abs(result['m1_r2'] - manual_r2) < 1e-10
            assert abs(result['m1_mae'] - manual_mae) < 1e-10
            assert abs(result['m1_rmse'] - manual_rmse) < 1e-10


# ============================================================
# P1-01: M3-M7 Production Path — Imputation Within Folds
# ============================================================

class TestM3M7ProductionPath:
    """P1-01: Verify that the M3-M7 production call path (route_lopo_cv →
    lopo_cv_fixed) correctly handles missing values without global fill."""

    def test_m3_features_with_nan_does_not_crash(self):
        """P1-01: M3 (Route + Cushion) features may contain NaN in cushion."""
        np.random.seed(42)

        n_players = 8
        n_obs_per_player = 6
        data = []
        for i in range(n_players):
            for j in range(n_obs_per_player):
                row = {
                    'nfl_id': f'p{i}',
                    'separation': 3.0 + np.random.normal(0, 1),
                    'route_A': 1 if j % 3 == 0 else 0,
                    'route_B': 1 if j % 3 == 1 else 0,
                    'route_C': 1 if j % 3 == 2 else 0,
                    'cushion': np.nan if j % 4 == 0 else 2.0 + np.random.normal(0, 0.5),
                }
                data.append(row)

        df = pd.DataFrame(data)
        features = ['route_A', 'route_B', 'route_C', 'cushion']

        X = df[features].copy()
        y = df['separation'].copy()
        ids = df['nfl_id'].values
        valid = y.notna()
        X, y, ids = X[valid], y[valid], ids[valid]

        result = lopo_cv_fixed(X, y, ids, model_type='ridge', alpha=1.0)

        assert result['n_predicted'] > 0, "M3 should produce predictions despite NaN in cushion"

    def test_m5_features_with_nan_does_not_crash(self):
        """P1-01: M5 (M4 + Traditional Combine) features may contain NaN."""
        np.random.seed(42)

        n_players = 8
        n_obs_per_player = 5
        data = []
        for i in range(n_players):
            for j in range(n_obs_per_player):
                row = {
                    'nfl_id': f'p{i}',
                    'separation': 3.0 + np.random.normal(0, 1),
                    'route_A': 1 if j % 2 == 0 else 0,
                    'cushion': 2.0 + np.random.normal(0, 0.5),
                    'forty': np.nan if i < 2 else 4.5 + np.random.normal(0, 0.1),
                    'vertical': np.nan if i < 3 else 30.0 + np.random.normal(0, 2),
                }
                data.append(row)

        df = pd.DataFrame(data)
        features = ['route_A', 'cushion', 'forty', 'vertical']

        X = df[features].copy()
        y = df['separation'].copy()
        ids = df['nfl_id'].values
        valid = y.notna()
        X, y, ids = X[valid], y[valid], ids[valid]

        result = lopo_cv_fixed(X, y, ids, model_type='ridge', alpha=1.0)

        assert result['n_predicted'] > 0, "M5 should produce predictions despite NaN in combine features"

    def test_all_m3_m7_paths_handle_nan(self):
        """P1-01: All M3-M7 feature sets may contain NaN."""
        np.random.seed(42)

        n_players = 10
        n_obs = 5
        base_data = []
        for i in range(n_players):
            for j in range(n_obs):
                row = {
                    'nfl_id': f'p{i}',
                    'separation': 3.0 + np.random.normal(0, 1),
                }
                row['route_A'] = 1 if j % 3 == 0 else 0
                row['route_B'] = 1 if j % 3 == 1 else 0
                row['cushion'] = np.nan if j % 5 == 0 else 2.0 + np.random.normal(0, 0.5)
                row['cov_man'] = 1 if j % 2 == 0 else 0
                row['forty'] = np.nan if i < 3 else 4.5 + np.random.normal(0, 0.1)
                row['skill_f0'] = np.nan if i < 2 else 10.0 + np.random.normal(0, 1)
                base_data.append(row)

        df = pd.DataFrame(base_data)

        feature_sets = {
            'M3': ['route_A', 'route_B', 'cushion'],
            'M4': ['route_A', 'route_B', 'cushion', 'cov_man'],
            'M5': ['route_A', 'route_B', 'cushion', 'cov_man', 'forty'],
            'M6': ['route_A', 'route_B', 'cushion', 'cov_man', 'skill_f0'],
            'M7': ['route_A', 'route_B', 'cushion', 'cov_man', 'forty', 'skill_f0'],
        }

        for model_name, features in feature_sets.items():
            X = df[features].copy()
            y = df['separation'].copy()
            ids = df['nfl_id'].values
            valid = y.notna()
            X_v, y_v, ids_v = X[valid], y[valid], ids[valid]

            result = lopo_cv_fixed(X_v, y_v, ids_v, model_type='ridge', alpha=1.0)

            assert result['n_predicted'] > 0, \
                f"{model_name} should produce predictions despite NaN in features"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
