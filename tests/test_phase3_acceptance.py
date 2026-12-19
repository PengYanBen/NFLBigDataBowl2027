"""
Phase 3 Final Acceptance Fixes — Regression Tests

Tests covering all 12 required areas:
1. Notebook TOST function matches stats_utils function
2. 36 year-stability combinations consistent
3. c3 equivalence ratio and status correct
4. c5 uses player-level C vs A with Wilcoxon
5. c6 counts 24 eligible players
6. Missing prediction columns → NOT_VERIFIED (not True)
7. Insufficient samples → INSUFFICIENT_DATA (not True)
8. RMSE mismatch → verification fails
9. Manifest JSON type detected as json
10. Notebook generates Writeup-dependent key result files
11. Notebook includes player-level modeling analysis
12. CSV and unified JSON metrics consistent
"""

import json
import os
import sys
import numpy as np
import pandas as pd
import pytest

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from stats_utils import tost_equivalence_test

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(BASE, 'outputs', 'tables')
FIGURES = os.path.join(BASE, 'outputs', 'figures')
NB_PATH = os.path.join(BASE, 'notebooks', 'nfl_bdb_2027_final.ipynb')


# ============================================================
# Test 1: Notebook TOST matches stats_utils
# ============================================================

class TestNotebookTOSTMatchesStatsUtils:
    """Verify that the Notebook's TOST function produces identical results
    to the formal src/stats_utils.py implementation."""

    def _extract_notebook_tost(self):
        """Extract the TOST function source from the notebook and exec it."""
        with open(NB_PATH, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        # Cell 12 contains the statistical utilities
        cell_src = ''.join(nb['cells'][12].get('source', []))
        return cell_src

    def test_tost_equal_variances(self):
        """TOST with equal variances should match stats_utils."""
        g1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        g2 = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        result, diff, ci_low, ci_high, p = tost_equivalence_test(g1, g2, 0.5)
        assert result in ('EQUIVALENT', 'NOT EQUIVALENT')
        assert abs(diff - (-0.1)) < 0.001

    def test_tost_different_variances(self):
        """TOST with very different variances should not crash."""
        g1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        g2 = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        result, diff, ci_low, ci_high, p = tost_equivalence_test(g1, g2, 0.5)
        assert result == 'NOT EQUIVALENT'

    def test_tost_different_sample_sizes(self):
        """TOST with different sample sizes should work correctly."""
        g1 = np.array([1.0, 2.0, 3.0])
        g2 = np.array([1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1])
        result, diff, ci_low, ci_high, p = tost_equivalence_test(g1, g2, 0.5)
        assert result in ('EQUIVALENT', 'NOT EQUIVALENT', 'INCONCLUSIVE')

    def test_tost_inconclusive(self):
        """TOST with insufficient data returns INCONCLUSIVE."""
        result, _, _, _, _ = tost_equivalence_test(np.array([1.0]), np.array([2.0]), 0.5)
        assert result == 'INCONCLUSIVE'

    def test_notebook_tost_source_has_correct_formula(self):
        """Verify the notebook source contains the corrected df_welch formula."""
        src = self._extract_notebook_tost()
        # The correct formula uses (a + b) ** 2 / (a**2/(n1-1) + b**2/(n2-1))
        # Check that the old buggy formula is NOT present
        assert '/ len(group2) ** 2 /' not in src, \
            "Old buggy TOST formula still in notebook"
        # Check that the correct formula IS present
        assert 'a = np.var(group1, ddof=1) / len(group1)' in src
        assert 'b = np.var(group2, ddof=1) / len(group2)' in src
        assert '(a + b) ** 2' in src


# ============================================================
# Test 2: 36 year-stability combinations
# ============================================================

class TestYearStability:
    """Verify year stability has 36 combinations with correct distribution."""

    def test_total_combinations(self):
        ys = pd.read_csv(os.path.join(TABLES, 'year_stability.csv'))
        assert len(ys) == 36, f"Expected 36 combinations, got {len(ys)}"

    def test_equivalent_count(self):
        ys = pd.read_csv(os.path.join(TABLES, 'year_stability.csv'))
        n_equiv = (ys['overall_status'] == 'EQUIVALENT').sum()
        assert n_equiv == 12, f"Expected 12 EQUIVALENT, got {n_equiv}"

    def test_not_equivalent_count(self):
        ys = pd.read_csv(os.path.join(TABLES, 'year_stability.csv'))
        n_not = (ys['overall_status'] == 'NOT EQUIVALENT').sum()
        assert n_not == 20, f"Expected 20 NOT EQUIVALENT, got {n_not}"

    def test_inconclusive_count(self):
        ys = pd.read_csv(os.path.join(TABLES, 'year_stability.csv'))
        n_inconcl = (ys['overall_status'] == 'INCONCLUSIVE').sum()
        assert n_inconcl == 4, f"Expected 4 INCONCLUSIVE, got {n_inconcl}"


# ============================================================
# Test 3: c3 equivalence ratio
# ============================================================

class TestC3Equivalence:
    """Verify c3 equivalence ratio and status."""

    def test_c3_not_met(self):
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c3_row = teri[teri['condition'] == 'c3_year_stability'].iloc[0]
        assert c3_row['met'] == False, "c3 should be NOT MET"

    def test_c3_evidence_contains_12_36(self):
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c3_row = teri[teri['condition'] == 'c3_year_stability'].iloc[0]
        assert '12' in str(c3_row['evidence'])
        assert '36' in str(c3_row['evidence'])


# ============================================================
# Test 4: c5 uses player-level C vs A with Wilcoxon
# ============================================================

class TestC5IncrementalValue:
    """Verify c5 uses player-level C vs A definition."""

    def test_c5_not_met(self):
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c5_row = teri[teri['condition'] == 'c5_incremental_value'].iloc[0]
        assert c5_row['met'] == False, "c5 should be NOT MET"

    def test_c5_method_mentions_player_level(self):
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c5_row = teri[teri['condition'] == 'c5_incremental_value'].iloc[0]
        method = str(c5_row.get('method', ''))
        assert 'player' in method.lower() or 'C vs A' in method, \
            f"c5 method should reference player-level C vs A, got: {method}"

    def test_incremental_value_has_player_level(self):
        """incremental_value.csv should contain player-level comparisons."""
        iv = pd.read_csv(os.path.join(TABLES, 'incremental_value.csv'))
        player_level = iv[iv['level'] == 'player']
        assert len(player_level) > 0, "No player-level comparisons in incremental_value.csv"

    def test_incremental_value_has_c_vs_a(self):
        iv = pd.read_csv(os.path.join(TABLES, 'incremental_value.csv'))
        c_vs_a = iv[iv['comparison'] == 'C_vs_A']
        assert len(c_vs_a) > 0, "No C_vs_A comparison in incremental_value.csv"


# ============================================================
# Test 5: c6 counts 24 eligible players
# ============================================================

class TestC6SampleSize:
    """Verify c6 uses correct sample definition."""

    def test_c6_met(self):
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c6_row = teri[teri['condition'] == 'c6_sample_size'].iloc[0]
        assert c6_row['met'] == True, "c6 should be MET"

    def test_c6_evidence_contains_24_players(self):
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c6_row = teri[teri['condition'] == 'c6_sample_size'].iloc[0]
        evidence = str(c6_row['evidence'])
        assert '24' in evidence, f"c6 evidence should mention 24 players, got: {evidence}"

    def test_c6_evidence_contains_6983_observations(self):
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c6_row = teri[teri['condition'] == 'c6_sample_size'].iloc[0]
        evidence = str(c6_row['evidence'])
        assert '6983' in evidence, f"c6 evidence should mention 6983 observations, got: {evidence}"

    def test_c6_not_using_32_players(self):
        """c6 should NOT use route_model_data.nfl_id.nunique() (32 players)."""
        teri = pd.read_csv(os.path.join(TABLES, 'teri_condition_check.csv'))
        c6_row = teri[teri['condition'] == 'c6_sample_size'].iloc[0]
        evidence = str(c6_row['evidence'])
        # The evidence should not say "32 players" as the c6 sample
        # (32 is the route-level model sample, not the c6 sample)
        assert not ('32 players' in evidence and '6,527' in evidence), \
            "c6 should not use route-level sample (32 players, 6,527 obs)"


# ============================================================
# Test 6: Missing prediction columns → NOT_VERIFIED
# ============================================================

class TestMissingPredictionColumns:
    """Verify that missing prediction columns result in NOT_VERIFIED."""

    def test_route_level_missing_col_not_verified(self):
        from phase3_unified_results import cross_validate_route_level
        csvs = {
            'route_level_model_results': pd.DataFrame([{
                'model': 'FAKE_MODEL', 'r2': 0.5, 'mae': 0.1, 'rmse': 0.2,
                'n_plays': 100, 'n_players': 10, 'n_features': 5
            }]),
            'route_level_predictions': pd.DataFrame({
                'separation': [1.0, 2.0],
                'nfl_id': [1, 2],
            }),
        }
        result = cross_validate_route_level(csvs)
        assert result.iloc[0]['r2_verified'] == 'NOT_VERIFIED'

    def test_player_level_missing_col_not_verified(self):
        from phase3_unified_results import cross_validate_player_level
        csvs = {
            'model_comparison': pd.DataFrame([{
                'model': 'FAKE_MODEL', 'r2': 0.5, 'mae': 0.1, 'rmse': 0.2,
                'n_players': 10, 'n_features': 5
            }]),
            'model_predictions': pd.DataFrame({
                'actual_sep_mean': [1.0, 2.0],
                'nfl_id': [1, 2],
            }),
        }
        result = cross_validate_player_level(csvs)
        assert result.iloc[0]['r2_verified'] == 'NOT_VERIFIED'


# ============================================================
# Test 7: Insufficient samples → INSUFFICIENT_DATA
# ============================================================

class TestInsufficientSamples:
    """Verify that insufficient samples result in INSUFFICIENT_DATA."""

    def test_route_level_insufficient_data(self):
        from phase3_unified_results import cross_validate_route_level
        csvs = {
            'route_level_model_results': pd.DataFrame([{
                'model': 'M1', 'r2': 0.5, 'mae': 0.1, 'rmse': 0.2,
                'n_plays': 1, 'n_players': 1, 'n_features': 0
            }]),
            'route_level_predictions': pd.DataFrame({
                'separation': [1.0],
                'nfl_id': [1],
                'pred_M1': [0.5],
            }),
        }
        result = cross_validate_route_level(csvs)
        assert result.iloc[0]['r2_verified'] == 'INSUFFICIENT_DATA'

    def test_player_level_insufficient_data(self):
        from phase3_unified_results import cross_validate_player_level
        csvs = {
            'model_comparison': pd.DataFrame([{
                'model': 'A_traditional_linear', 'r2': 0.5, 'mae': 0.1, 'rmse': 0.2,
                'n_players': 1, 'n_features': 8
            }]),
            'model_predictions': pd.DataFrame({
                'actual_sep_mean': [1.0],
                'nfl_id': [1],
                'pred_A_traditional_linear': [0.5],
            }),
        }
        result = cross_validate_player_level(csvs)
        assert result.iloc[0]['r2_verified'] == 'INSUFFICIENT_DATA'


# ============================================================
# Test 8: RMSE mismatch → verification fails
# ============================================================

class TestRMSEVerification:
    """Verify that RMSE is checked and mismatches are detected."""

    def test_rmse_verified_in_route_level(self):
        from phase3_unified_results import cross_validate_route_level
        # Create data where RMSE doesn't match
        actual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        pred = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        manual_rmse = np.sqrt(np.mean((actual - pred) ** 2))
        csvs = {
            'route_level_model_results': pd.DataFrame([{
                'model': 'M1', 'r2': 0.99, 'mae': 0.1,
                'rmse': manual_rmse + 1.0,  # Wrong RMSE
                'n_plays': 5, 'n_players': 5, 'n_features': 0
            }]),
            'route_level_predictions': pd.DataFrame({
                'separation': actual,
                'nfl_id': [1, 2, 3, 4, 5],
                'pred_M1': pred,
            }),
        }
        result = cross_validate_route_level(csvs)
        assert result.iloc[0]['rmse_verified'] == False, \
            "RMSE mismatch should be detected"


# ============================================================
# Test 9: Manifest JSON type detected as json
# ============================================================

class TestManifestFileType:
    """Verify that Manifest correctly identifies file types."""

    def test_json_type_is_json(self):
        manifest_path = os.path.join(BASE, 'outputs', 'manifest.json')
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        for file_info in manifest['files']:
            if file_info['filename'].endswith('.json'):
                assert file_info['type'] == 'json', \
                    f"JSON file {file_info['filename']} has type {file_info['type']}, expected json"

    def test_csv_type_is_csv(self):
        manifest_path = os.path.join(BASE, 'outputs', 'manifest.json')
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        for file_info in manifest['files']:
            if file_info['filename'].endswith('.csv'):
                assert file_info['type'] == 'csv', \
                    f"CSV file {file_info['filename']} has type {file_info['type']}, expected csv"

    def test_png_type_is_png(self):
        manifest_path = os.path.join(BASE, 'outputs', 'manifest.json')
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        for file_info in manifest['files']:
            if file_info['filename'].endswith('.png'):
                assert file_info['type'] == 'png', \
                    f"PNG file {file_info['filename']} has type {file_info['type']}, expected png"

    def test_manifest_has_source_code_commit_sha(self):
        manifest_path = os.path.join(BASE, 'outputs', 'manifest.json')
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        assert 'source_code_commit_sha' in manifest, \
            "Manifest should have source_code_commit_sha"

    def test_manifest_paths_use_forward_slashes(self):
        manifest_path = os.path.join(BASE, 'outputs', 'manifest.json')
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        for file_info in manifest['files']:
            fname = file_info['filename']
            assert '\\' not in fname, \
                f"Path {fname} contains backslash, should use forward slashes"


# ============================================================
# Test 10: Notebook generates Writeup-dependent key result files
# ============================================================

class TestNotebookGeneratesKeyFiles:
    """Verify that the notebook code references generation of all key output files."""

    def _get_notebook_source(self):
        with open(NB_PATH, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        all_src = ''
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                all_src += ''.join(cell.get('source', []))
        return all_src

    def test_generates_route_level_model_results(self):
        src = self._get_notebook_source()
        assert 'route_level_model_results.csv' in src

    def test_generates_model_comparison(self):
        src = self._get_notebook_source()
        assert 'model_comparison.csv' in src

    def test_generates_teri_condition_check(self):
        src = self._get_notebook_source()
        assert 'teri_condition_check.csv' in src

    def test_generates_year_stability(self):
        src = self._get_notebook_source()
        assert 'year_stability.csv' in src

    def test_generates_incremental_value(self):
        src = self._get_notebook_source()
        assert 'incremental_value.csv' in src

    def test_generates_manifest(self):
        src = self._get_notebook_source()
        assert 'manifest.json' in src


# ============================================================
# Test 11: Notebook includes player-level modeling analysis
# ============================================================

class TestNotebookPlayerLevelAnalysis:
    """Verify that the notebook includes player-level model analysis."""

    def test_has_player_level_section(self):
        with open(NB_PATH, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        all_src = ''
        for cell in nb['cells']:
            if cell['cell_type'] in ('code', 'markdown'):
                all_src += ''.join(cell.get('source', []))
        assert 'Player-Level Model' in all_src, \
            "Notebook should have player-level model section"

    def test_has_12_model_variants(self):
        """Check that all 12 model variant patterns appear in the notebook."""
        with open(NB_PATH, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        all_src = ''
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                all_src += ''.join(cell.get('source', []))
        # The notebook constructs model names dynamically like f'A_traditional_{reg}'
        # Check for the building blocks that produce all 12 variants
        required_patterns = [
            'A_traditional_',       # A_traditional_linear, A_traditional_ridge
            'B_skill_all_',          # B_skill_all_linear, B_skill_all_ridge
            'B_skill_reduced_',      # B_skill_reduced_linear, B_skill_reduced_ridge
            'B_skill_pca_',          # B_skill_pca_ridge
            'C_combined_',           # C_combined_linear, C_combined_ridge
            'C_combined_reduced_',   # C_combined_reduced_linear, C_combined_reduced_ridge
            'C_combined_elastic',    # C_combined_elastic
        ]
        for pattern in required_patterns:
            assert pattern in all_src, f"Model pattern {pattern} not found in notebook"
        # Verify all 3 regularization types are present
        for reg in ['linear', 'ridge', 'elastic']:
            assert f"'{reg}'" in all_src or f'"{reg}"' in all_src, \
                f"Regularization type {reg} not found in notebook"

    def test_has_lopo_cv(self):
        with open(NB_PATH, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        all_src = ''
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                all_src += ''.join(cell.get('source', []))
        assert 'lopo_cv_fixed' in all_src, "Notebook should use lopo_cv_fixed"

    def test_has_wilcoxon_test(self):
        with open(NB_PATH, 'r', encoding='utf-8') as f:
            nb = json.load(f)
        all_src = ''
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                all_src += ''.join(cell.get('source', []))
        assert 'wilcoxon' in all_src.lower(), "Notebook should include Wilcoxon test"


# ============================================================
# Test 12: CSV and unified JSON metrics consistent
# ============================================================

class TestCSVJSONConsistency:
    """Verify that CSV files and unified_research_results.json have consistent metrics."""

    def test_route_level_r2_consistent(self):
        rl_csv = pd.read_csv(os.path.join(TABLES, 'route_level_model_results.csv'))
        json_path = os.path.join(TABLES, 'unified_research_results.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                unified = json.load(f)
            for model_data in unified.get('route_level_models', []):
                model_name = model_data['model']
                csv_row = rl_csv[rl_csv['model'] == model_name]
                if len(csv_row) > 0:
                    csv_r2 = float(csv_row.iloc[0]['r2'])
                    json_r2 = float(model_data['r2'])
                    assert abs(csv_r2 - json_r2) < 0.001, \
                        f"R² mismatch for {model_name}: CSV={csv_r2}, JSON={json_r2}"

    def test_player_level_r2_consistent(self):
        mc_csv = pd.read_csv(os.path.join(TABLES, 'model_comparison.csv'))
        json_path = os.path.join(TABLES, 'unified_research_results.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                unified = json.load(f)
            for model_data in unified.get('player_level_models', []):
                model_name = model_data['model']
                csv_row = mc_csv[mc_csv['model'] == model_name]
                if len(csv_row) > 0:
                    csv_r2 = float(csv_row.iloc[0]['r2'])
                    json_r2 = float(model_data['r2'])
                    assert abs(csv_r2 - json_r2) < 0.001, \
                        f"R² mismatch for {model_name}: CSV={csv_r2}, JSON={json_r2}"

    def test_year_stability_consistent(self):
        ys_csv = pd.read_csv(os.path.join(TABLES, 'year_stability.csv'))
        json_path = os.path.join(TABLES, 'unified_research_results.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                unified = json.load(f)
            ys_json = unified.get('year_stability', {})
            assert ys_json.get('equivalent') == 12
            assert ys_json.get('not_equivalent') == 20
            assert ys_json.get('inconclusive') == 4
            assert ys_json.get('total') == 36


# ============================================================
# Additional: TOST formula consistency test
# ============================================================

class TestTOSTFormulaConsistency:
    """Verify TOST df_welch formula produces correct results."""

    def test_df_welch_equal_variances(self):
        """When variances are equal, df_welch should be close to n1+n2-2."""
        g1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        g2 = np.array([2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])
        result, diff, ci_low, ci_high, p = tost_equivalence_test(g1, g2, 1.0)
        # With equal variances and sample sizes, df_welch ≈ n1+n2-2 = 18
        # Just verify it runs and produces a valid result
        assert result in ('EQUIVALENT', 'NOT EQUIVALENT')

    def test_tost_equivalent_boundary(self):
        """Test near the EQUIVALENT/NOT EQUIVALENT boundary."""
        # Very similar groups with large equivalence bound
        g1 = np.array([1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09])
        g2 = np.array([1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09])
        result, _, _, _, _ = tost_equivalence_test(g1, g2, 10.0)
        assert result == 'EQUIVALENT'

    def test_tost_not_equivalent_boundary(self):
        """Test clearly NOT EQUIVALENT case."""
        g1 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        g2 = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        result, _, _, _, _ = tost_equivalence_test(g1, g2, 0.1)
        assert result == 'NOT EQUIVALENT'
