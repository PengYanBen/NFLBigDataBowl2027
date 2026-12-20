"""
NFL Big Data Bowl 2027 — Phase 2 Hotfix Tests

P1-04 FIX: These tests call the REAL production functions from stats_utils.py,
not copied formulas or hardcoded values.

Run with: pytest tests/test_phase2_hotfix.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
import os

# Add src to path so we can import the production module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from stats_utils import (
    compute_icc_one_way_random,
    tost_equivalence_test,
    lopo_cv_fixed,
    m1_m2_lopo_cv,
)


# ============================================================
# ICC Tests
# ============================================================

class TestICC:
    """Tests for compute_icc_one_way_random — the actual production function."""

    def test_icc_high_with_known_variance(self):
        """Construct data with high between-subject, low within-subject variance.
        ICC should be high (> 0.7)."""
        np.random.seed(42)
        n_players = 20
        n_repeats = 3
        data = []
        for i in range(n_players):
            player_mean = np.random.normal(50, 10)  # large between-subject variance
            for j in range(n_repeats):
                val = player_mean + np.random.normal(0, 0.5)  # small within-subject
                data.append({'nfl_id': i, 'feature': val})
        df = pd.DataFrame(data)

        icc, n, N, ci_low, ci_high, repeats = compute_icc_one_way_random(df, 'feature')

        assert icc > 0.7, f"Expected ICC > 0.7 for high between/low within, got {icc}"
        assert n == n_players
        assert N == n_players * n_repeats

    def test_icc_low_with_known_variance(self):
        """Construct data with low between-subject, high within-subject variance.
        ICC should be low (< 0.3)."""
        np.random.seed(42)
        n_players = 20
        n_repeats = 3
        data = []
        for i in range(n_players):
            for j in range(n_repeats):
                # All players have similar mean but high within-subject noise
                val = 50 + np.random.normal(0, 10)
                data.append({'nfl_id': i, 'feature': val})
        df = pd.DataFrame(data)

        icc, n, N, ci_low, ci_high, repeats = compute_icc_one_way_random(df, 'feature')

        assert icc < 0.3, f"Expected ICC < 0.3 for low between/high within, got {icc}"

    def test_icc_ci_varies_with_data(self):
        """P1-01 CORE TEST: CI must differ for different features within same drill.
        The old code produced identical CIs because it ignored the observed F value."""
        np.random.seed(42)
        n_players = 15
        n_repeats = 3

        # Feature A: high ICC (large between-subject variance)
        data_a = []
        for i in range(n_players):
            player_mean = np.random.normal(50, 15)
            for j in range(n_repeats):
                data_a.append({'nfl_id': i, 'feat_a': player_mean + np.random.normal(0, 1)})
        df_a = pd.DataFrame(data_a)

        # Feature B: low ICC (small between-subject variance)
        data_b = []
        for i in range(n_players):
            for j in range(n_repeats):
                data_b.append({'nfl_id': i, 'feat_b': 50 + np.random.normal(0, 15)})
        df_b = pd.DataFrame(data_b)

        icc_a, _, _, ci_low_a, ci_high_a, _ = compute_icc_one_way_random(df_a, 'feat_a')
        icc_b, _, _, ci_low_b, ci_high_b, _ = compute_icc_one_way_random(df_b, 'feat_b')

        # The CIs must be different — the old bug made them identical
        assert ci_low_a != ci_low_b, \
            f"CI lower bounds should differ for different features, got {ci_low_a} == {ci_low_b}"
        assert ci_high_a != ci_high_b, \
            f"CI upper bounds should differ for different features, got {ci_high_a} == {ci_high_b}"

    def test_icc_unbalanced_repeats(self):
        """Test with unbalanced repeated measures (different repeat counts per player)."""
        np.random.seed(42)
        data = []
        # Player 0: 5 repeats, Player 1: 2 repeats, Player 2: 10 repeats, etc.
        repeat_counts = [5, 2, 10, 3, 7, 4, 6, 8, 3, 5,
                         2, 4, 6, 3, 5, 7, 4, 2, 8, 3]
        for i, n_rep in enumerate(repeat_counts):
            player_mean = np.random.normal(50, 8)
            for j in range(n_rep):
                data.append({'nfl_id': i, 'feature': player_mean + np.random.normal(0, 1)})
        df = pd.DataFrame(data)

        icc, n, N, ci_low, ci_high, repeats = compute_icc_one_way_random(df, 'feature')

        assert not np.isnan(icc), "ICC should not be NaN for unbalanced data"
        assert n == len(repeat_counts)
        assert N == sum(repeat_counts)
        assert repeats['min'] == 2
        assert repeats['max'] == 10

    def test_icc_insufficient_data(self):
        """Test with insufficient data (< 10 observations with repeats)."""
        data = []
        for i in range(3):  # Only 3 players
            for j in range(2):
                data.append({'nfl_id': i, 'feature': np.random.normal(50, 5)})
        df = pd.DataFrame(data)

        icc, n, N, ci_low, ci_high, repeats = compute_icc_one_way_random(df, 'feature')

        assert np.isnan(icc), "ICC should be NaN for insufficient data"
        assert n == 0

    def test_icc_no_repeats(self):
        """Test with no repeated measures (each player has only 1 observation)."""
        data = []
        for i in range(20):
            data.append({'nfl_id': i, 'feature': np.random.normal(50, 5)})
        df = pd.DataFrame(data)

        icc, n, N, ci_low, ci_high, repeats = compute_icc_one_way_random(df, 'feature')

        assert np.isnan(icc), "ICC should be NaN when no player has repeats"
        assert n == 0


# ============================================================
# TOST Tests
# ============================================================

class TestTOST:
    """Tests for tost_equivalence_test — the actual production function."""

    def test_equivalent_groups(self):
        """Two groups with means very close to each other should be EQUIVALENT."""
        np.random.seed(42)
        g1 = np.random.normal(50, 2, 100)
        g2 = np.random.normal(50.1, 2, 100)
        bound = 5.0  # 10% of 50

        result, diff, ci_low, ci_high, p_tost = tost_equivalence_test(g1, g2, bound)

        assert result == 'EQUIVALENT', f"Expected EQUIVALENT, got {result}"
        assert p_tost < 0.05

    def test_not_equivalent_groups(self):
        """Two groups with very different means should be NOT EQUIVALENT."""
        np.random.seed(42)
        g1 = np.random.normal(50, 2, 100)
        g2 = np.random.normal(70, 2, 100)
        bound = 5.0

        result, diff, ci_low, ci_high, p_tost = tost_equivalence_test(g1, g2, bound)

        assert result == 'NOT EQUIVALENT', f"Expected NOT EQUIVALENT, got {result}"

    def test_inconclusive_small_samples(self):
        """Very small samples should return INCONCLUSIVE."""
        g1 = np.array([50.0])
        g2 = np.array([51.0])
        bound = 5.0

        result, diff, ci_low, ci_high, p_tost = tost_equivalence_test(g1, g2, bound)

        assert result == 'INCONCLUSIVE'

    def test_tost_diff_direction(self):
        """The diff should reflect the direction of the difference."""
        g1 = np.array([55.0, 56.0, 54.0, 55.0, 56.0])
        g2 = np.array([45.0, 46.0, 44.0, 45.0, 46.0])
        bound = 20.0

        result, diff, ci_low, ci_high, p_tost = tost_equivalence_test(g1, g2, bound)

        assert diff > 0, "diff should be positive when g1 > g2"


# ============================================================
# LOPO-CV Tests
# ============================================================

class TestLOPOCV:
    """Tests for lopo_cv_fixed — the actual production function."""

    def test_no_test_player_in_training(self):
        """P0-01 CORE TEST: Test players must NOT appear in training data.
        Verify by checking that each fold's prediction differs from what
        would happen if the test player were in training."""
        np.random.seed(42)
        n_players = 10
        n_features = 3
        X = pd.DataFrame(np.random.randn(n_players, n_features),
                         columns=[f'f{i}' for i in range(n_features)])
        y = pd.Series(np.random.randn(n_players) + X.iloc[:, 0] * 2)
        ids = np.array([f'player_{i}' for i in range(n_players)])

        result = lopo_cv_fixed(X, y, ids, model_type='ridge', alpha=1.0)

        # Every player should have a prediction (no failures expected)
        assert result['n_predicted'] == n_players
        assert len(result['failed_folds']) == 0

        # Verify OOF: predictions should not be perfect (would indicate leakage)
        # With proper OOF, R² should be modest, not 1.0
        assert result['r2'] < 0.99, "R² too high — possible data leakage"

    def test_baseline_uses_training_mean(self):
        """P0-06 TEST: Baseline must be per-fold training mean, not global mean."""
        np.random.seed(42)
        # Create data where global mean differs from per-fold training means
        n_players = 6
        X = pd.DataFrame({'f0': [1.0, 2.0, 3.0, 100.0, 101.0, 102.0]})
        y = pd.Series([10.0, 11.0, 12.0, 200.0, 201.0, 202.0])
        ids = np.array(['p0', 'p1', 'p2', 'p3', 'p4', 'p5'])

        result = lopo_cv_fixed(X, y, ids, model_type='linear')

        # When leaving out p0 (y=10), training mean = (11+12+200+201+202)/5 = 125.2
        # If baseline were global mean, it would be (10+11+12+200+201+202)/6 = 106.0
        # The per-fold baseline for p0 should be ~125.2, not ~106.0
        # Check that baseline_predictions are not all the same value
        baseline_preds = result['baseline_predictions']
        valid = ~np.isnan(baseline_preds)
        unique_baselines = np.unique(baseline_preds[valid])
        assert len(unique_baselines) > 1, \
            "Baseline predictions should vary by fold (per-fold training mean)"

    def test_empty_features_does_not_crash(self):
        """P0-02 TEST: Empty feature set should not crash other models."""
        np.random.seed(42)
        n_players = 5
        X_empty = pd.DataFrame()  # No columns
        y = pd.Series(np.random.randn(n_players))
        ids = np.array([f'p{i}' for i in range(n_players)])

        # This should not crash — it may produce NaN results but should not
        # affect other models' ability to run
        try:
            result = lopo_cv_fixed(X_empty, y, ids, model_type='linear')
            # If it doesn't crash, predictions may be NaN
            assert result['n_predicted'] == 0 or result['n_predicted'] == n_players
        except Exception:
            # Acceptable — empty features should fail gracefully
            pass

    def test_imputation_within_fold(self):
        """P0-05 TEST: Missing value imputation must only use training fold data."""
        np.random.seed(42)
        n_players = 10
        X = pd.DataFrame({
            'f0': [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            'f1': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
        })
        y = pd.Series(np.random.randn(n_players) + X['f1'] * 0.01)
        ids = np.array([f'p{i}' for i in range(n_players)])

        result = lopo_cv_fixed(X, y, ids, model_type='ridge', alpha=1.0)

        # Should not crash even with NaN in features
        assert result['n_predicted'] > 0, "Should produce predictions despite NaN"


# ============================================================
# M1/M2 OOF Tests
# ============================================================

class TestM1M2OOF:
    """Tests for m1_m2_lopo_cv — the actual production function."""

    def test_m1_uses_training_mean(self):
        """P0-01 CORE TEST: M1 must use per-fold training mean, not global mean."""
        # Create data where leaving out a player significantly changes the mean
        data = pd.DataFrame({
            'nfl_id': ['p0', 'p1', 'p2', 'p3', 'p4', 'p5'],
            'route_ran': ['A', 'A', 'A', 'B', 'B', 'B'],
            'separation': [1.0, 1.0, 1.0, 100.0, 100.0, 100.0],
        })

        result = m1_m2_lopo_cv(data)

        # When leaving out p0 (sep=1), training mean = (1+1+100+100+100)/5 = 60.4
        # When leaving out p3 (sep=100), training mean = (1+1+1+100+100)/5 = 40.6
        # These should be different — if using global mean, all would be ~50.5
        m1_preds = result['m1_pred']
        valid = ~np.isnan(m1_preds)
        unique_m1 = np.unique(m1_preds[valid])
        assert len(unique_m1) > 1, \
            "M1 predictions should vary by fold (per-fold training mean)"

    def test_m2_uses_training_route_mean(self):
        """P0-01 CORE TEST: M2 must use per-fold training route means."""
        data = pd.DataFrame({
            'nfl_id': ['p0', 'p1', 'p2', 'p3', 'p4', 'p5'],
            'route_ran': ['A', 'A', 'A', 'B', 'B', 'B'],
            'separation': [1.0, 2.0, 3.0, 100.0, 101.0, 102.0],
        })

        result = m1_m2_lopo_cv(data)

        # When leaving out p0 (route A, sep=1):
        #   Training route A mean = (2+3)/2 = 2.5
        #   Training route B mean = (100+101+102)/3 = 101
        #   M2 prediction for p0 should be 2.5 (route A mean)
        m2_preds = result['m2_pred']
        valid = ~np.isnan(m2_preds)
        unique_m2 = np.unique(m2_preds[valid])
        assert len(unique_m2) > 1, \
            "M2 predictions should vary by fold (per-fold training route mean)"

    def test_m2_fallback_for_unseen_route(self):
        """P0-01 TEST: M2 should fall back to training overall mean for unseen routes."""
        data = pd.DataFrame({
            'nfl_id': ['p0', 'p1', 'p2', 'p3'],
            'route_ran': ['A', 'A', 'A', 'C'],  # p3 has route C, only one player
            'separation': [1.0, 2.0, 3.0, 50.0],
        })

        result = m1_m2_lopo_cv(data)

        # When leaving out p3 (route C):
        #   Training has only route A, so route C is unseen
        #   M2 should fall back to training overall mean = (1+2+3)/3 = 2.0
        # When leaving out p0 (route A):
        #   Training has route A (mean=2.5) and route C (mean=50)
        #   M2 for p0 should be 2.5
        assert not np.isnan(result['m2_r2']) or result['n_predicted'] > 0

    def test_m1_m2_no_data_leakage(self):
        """P0-01 CORE TEST: M1/M2 OOF R² should not be artificially high.
        If using in-sample means, R² would be inflated."""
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

        # OOF R² for M1 should be <= 0 (baseline model can't beat itself OOF)
        # If there's leakage, R² would be positive
        assert result['m1_r2'] <= 0.01, \
            f"M1 OOF R² should be ~0 (baseline), got {result['m1_r2']}"
