# Phase 2 Research Results Summary (Hotfix Updated)

## 目的

总结 NFL Big Data Bowl 2027 Phase 2 Hotfix 后的核心研究发现，所有数字均来自 Kaggle Notebook v4 输出文件。

---

## 1. Drill-to-Route Mapping

**数据来源**: `drill_route_mapping.csv`

6 个 drill 达到 Strong Match，均有配对 CI 支持：

| Combine Drill | NFL Route | Geo Sim | Move Sim | Paired Geo CI | Paired Move CI | Paired Players |
|---------------|-----------|---------|----------|---------------|----------------|----------------|
| CORNER_ROUTE | CORNER | 0.634 | 0.486 | [0.591, 0.654] | [0.462, 0.506] | 20 |
| HOOK_ROUTE_RIGHT | HITCH | 0.542 | 0.474 | [0.520, 0.590] | [0.462, 0.504] | 29 |
| WHEEL_ROUTE_LEFT | WHEEL | 0.859 | 0.697 | [0.527, 0.680] | [0.488, 0.600] | 11 |
| IN_ROUTE_LEFT | IN | 0.601 | 0.524 | [0.590, 0.671] | [0.509, 0.596] | 28 |
| FLAT_ROUTE_LEFT | FLAT | 0.852 | 0.695 | [0.607, 0.726] | [0.539, 0.613] | 28 |
| END_ZONE_FADE_RIGHT | GO | 0.664 | 0.637 | [0.672, 0.733] | [0.627, 0.672] | 18 |

3 个 drill（GAUNTLET_DRILL, BLOCK_EXPLOSION, OVER_SHOULDER_ADJUST）为 No Match，非路由特定。

**结论**: 6 个 route-specific drill 均与对应 NFL route 达到 Strong Match，配对 CI 下界均 > 0.4，验证了 drill-route 几何相似性。

---

## 2. ICC Feature Reliability (P1-01 修复后)

**数据来源**: `icc_reliability.csv`

**Hotfix 关键变化**: ICC CI 公式修复后，8 个 feature 的 ICC > 0.5 且 CI 不 crossing zero → c1_icc_reliability **MET**

| Drill | ICC > 0.5 的 Features | CI Cross Zero? |
|-------|------------------------|----------------|
| GAUNTLET_DRILL | init_accel(0.833), peak_speed(0.641), path_length(0.575), path_efficiency(0.556), duration(0.891) | 5 个不 cross zero ✅ |
| WHEEL_ROUTE_LEFT | init_accel(0.778), peak_speed(0.644), path_length(0.972), path_efficiency(0.717), duration(0.556) | 3 个不 cross zero ✅ |
| CORNER_ROUTE | init_accel(0.519) | 不 cross zero ✅ |
| END_ZONE_FADE_RIGHT | path_length(0.632) | 不 cross zero ✅ |

**修复前**: 所有 CI cross zero（公式错误，忽略 F_obs）→ c1 NOT MET  
**修复后**: 8 features ICC > 0.5 且 CI 不 cross zero → c1 **MET** ✅

---

## 3. Year Stability (P1-02 修复后)

**数据来源**: `year_stability.csv`

36 个 feature-drill 组合的 TOST 等效检验结果（先按球员汇总中位数再比较）：

| Status | Count |
|--------|-------|
| EQUIVALENT | 12 |
| NOT EQUIVALENT | 20 |
| INCONCLUSIVE | 4 |

按 feature 分：

| Feature | EQUIVALENT | NOT EQUIVALENT | INCONCLUSIVE |
|---------|------------|----------------|--------------|
| peak_speed | 5 | 3 | 1 |
| path_efficiency | 7 | 1 | 1 |
| max_dir_change | 0 | 8 | 1 |
| duration | 1 | 7 | 1 |

**结论**: path_efficiency 最稳定（7/9 EQUIVALENT），peak_speed 较稳定（5/9），max_dir_change 和 duration 不稳定。c3_year_stability 条件 NOT MET（需 ≥ 50% EQUIVALENT，实际 12/36 = 33.3%）。

---

## 4. Route-Level Model Performance (P0-01 修复后 — OOF, 无泄漏)

**数据来源**: `route_level_model_results.csv`

| Model | R² (OOF) | MAE | RMSE | N Features |
|-------|----------|-----|------|------------|
| M1_overall_mean (baseline) | 0.0 | 1.8387 | 2.357 | 0 |
| M2_route_mean | 0.1351 | 1.7123 | 2.1903 | 12 |
| M3_route_cushion | 0.1438 | 1.6973 | 2.1792 | 13 |
| M4_full_context (best) | 0.222 | 1.5793 | 2.0774 | 28 |
| M5_traditional | 0.2148 | 1.5904 | 2.0869 | 36 |
| M6_skill_drill | 0.1652 | 1.6088 | 2.1518 | 128 |
| M7_combined | 0.1648 | 1.61 | 2.1523 | 136 |
| M8_mixed_effects | N/A | N/A | N/A | formula |

N_plays=6527, N_players=32。

**Hotfix 关键变化**:
- M1/M2 现在使用 per-fold OOF 预测（无数据泄漏）
- M1 R²=0.0（baseline 定义值；m1_m2_lopo_cv 独立计算 OOF R²=-0.0016，接近 0）
- M2 OOF R²=0.1351（修复前 in-sample R²=0.1399；v3 中因 NumPy bug 为 NaN，v4 修复后正常）

**关键发现**:
- M4_full_context 表现最佳，R²=0.222
- M5_traditional R²=0.2148，ΔR² vs M4 = -0.0071，传统指标未增加价值
- M6_skill_drill R²=0.1652，ΔR² vs M4 = -0.0567，skill drill features 降低性能
- M7_combined R²=0.1648，ΔR² vs M4 = -0.0571

---

## 5. Player-Level Model Performance (P0-02 修复后)

**数据来源**: `model_comparison.csv`

**Hotfix 关键变化**: 空特征集不再传播，所有 12 个模型变体现在有 23 players 的有效输出（修复前 n_players=0）

| Model | R² | MAE | RMSE | N Players | N Features |
|-------|-----|-----|------|-----------|------------|
| A_traditional_linear | -0.272 | 0.2647 | 0.3469 | 23 | ? |
| A_traditional_ridge (best) | -0.1067 | 0.2496 | 0.3236 | 23 | ? |
| B_skill_all_linear | -1.5864 | 0.4134 | 0.4947 | 23 | 100 |
| B_skill_all_ridge | -1.5165 | 0.4063 | 0.488 | 23 | 100 |
| B_skill_reduced_linear | -0.5404 | 0.3141 | 0.3818 | 23 | 8 |
| B_skill_reduced_ridge | -0.3446 | 0.2815 | 0.3567 | 23 | 8 |
| B_skill_pca_ridge | -0.812 | 0.3062 | 0.4141 | 23 | PCA(8) |
| C_combined_linear | -1.5776 | 0.4219 | 0.4938 | 23 | 108 |
| C_combined_ridge | -1.5007 | 0.4136 | 0.4864 | 23 | 108 |
| C_combined_reduced_linear | -1.3256 | 0.3707 | 0.4691 | 23 | 16 |
| C_combined_reduced_ridge | -0.1935 | 0.2717 | 0.336 | 23 | 16 |
| C_combined_elastic | -0.3354 | 0.2991 | 0.3555 | 23 | 108 |

**结论**: 所有 player-level R² 均为负值。A_traditional_ridge 表现最好（R²=-0.1067），但仍低于均值基线。Player-level 预测不可行——NOT SUPPORTED by current data。

**负 R² 原因**: 23 名球员样本量小，高维特征（100-108 features）导致严重过拟合，OOF 性能低于均值基线。

---

## 6. Incremental Value

**数据来源**: `incremental_value.csv`

| Comparison | Level | ΔR² | Interpretation |
|------------|-------|------|----------------|
| C_vs_A | player | -1.3055 | Combined WORSE than traditional |
| C_reduced_vs_A | player | -0.0868 | Combined reduced slightly worse |
| M5_vs_M4 | route | -0.0071 | Traditional features do NOT add value |
| M6_vs_M4 | route | -0.0567 | Skill drill features do NOT add value |
| M7_vs_M4 | route | -0.0571 | Combined features do NOT add value |

**结论**: combine-derived features（传统指标和 skill drill sensor 数据）均不增加预测价值。c5_incremental_value 条件 NOT MET。

---

## 7. TERI Assessment (Hotfix 后)

**数据来源**: `teri_condition_check.csv`

| Condition | 修复前 | 修复后 | 变化原因 |
|-----------|--------|--------|----------|
| c1_icc_reliability | NOT MET | **MET** ✅ | P1-01: ICC CI 公式修复 → 8 features ICC > 0.5 且 CI 不 cross zero |
| c2_drill_route_mapping | MET | **MET** ✅ | 无变化 |
| c3_year_stability | NOT MET | NOT MET ❌ | 12/36 EQUIVALENT (需 ≥ 50%) |
| c4_model_performance | NOT MET | **MET** ✅ | P1-03: c4 定义修复 + route-level M4 R²=0.222 > 0 |
| c5_incremental_value | NOT MET | NOT MET ❌ | ΔR² < 0.02, 无统计显著性 |
| c6_sample_size | MET | **MET** ✅ | 24 players, 6983 observations |

**TERI: NOT CONSTRUCTED**（4/6 MET，需 6/6）

**Hotfix 前后 TERI 变化**: 2/6 MET → 4/6 MET（c1 和 c4 因 hotfix 修复转为 MET）

---

## 总体结论

1. **Drill-route mapping 成功验证**: 6 个 route-specific drill 均达到 Strong Match，配对 CI 支持
2. **ICC 可靠性达标** (Hotfix 改善): 8 个 feature ICC > 0.5 且 CI 不 cross zero → c1 MET
3. **Year stability 不充分**: 仅 33.3% feature-drill 组合 EQUIVALENT
4. **Route-level 预测有效但 combine features 无增量价值**: M4 R²=0.222 为最佳，添加任何 combine features 均降低性能
5. **Player-level 预测不可行** (Hotfix 改善): 23 players 有实际输出，但全部 R² < 0（数据限制，非代码 bug）
6. **TERI 无法构建**: 4/6 MET（c1, c2, c4, c6），c3 和 c5 不满足
