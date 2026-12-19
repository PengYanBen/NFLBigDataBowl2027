# Phase 2 Research Results Summary

## 目的

总结 NFL Big Data Bowl 2027 Phase 2 第二轮整改后的核心研究发现，所有数字均来自本轮 CSV 输出文件。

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

## 2. ICC Feature Reliability

**数据来源**: `icc_reliability.csv`

仅 4 个 drill 有多次尝试数据（n_players_multi > 0）：

| Drill | N Players Multi | Repeats | ICC > 0.5 的 Features | CI Cross Zero |
|-------|----------------|---------|------------------------|---------------|
| GAUNTLET_DRILL | 39 | 2 (median) | init_accel(0.833), peak_speed(0.641), path_length(0.575), path_efficiency(0.556), duration(0.891) | ALL cross zero |
| WHEEL_ROUTE_LEFT | 5 | 2 (median) | init_accel(0.778), peak_speed(0.644), path_length(0.972), path_efficiency(0.717), duration(0.556) | ALL cross zero |
| CORNER_ROUTE | 28 | 2-4 | init_accel(0.519) | ALL cross zero |
| END_ZONE_FADE_RIGHT | 7 | 2 (median) | path_length(0.632) | ALL cross zero |

其余 6 个 drill 的 n_players_multi = 0，无法计算 ICC。

**关键发现**: 虽然多个 feature 的 ICC 点估计 > 0.5，但**所有** CI 均 cross zero，原因是每个球员仅有 2 次重复（repeats_median=2），样本量不足以产生窄 CI。因此 c1_icc_reliability 条件 NOT MET。

---

## 3. Year Stability

**数据来源**: `year_stability.csv`

36 个 feature-drill 组合的 TOST 等效检验结果：

| Status | Count |
|--------|-------|
| EQUIVALENT | 12 |
| NOT EQUIVALENT | 20 |
| INCONCLUSIVE | 4 |

按 feature 分：

| Feature | EQUIVALENT | NOT EQUIVALENT | INCONCLUSIVE |
|---------|------------|----------------|--------------|
| peak_speed | 5 | 3 | 1 (CORNER_ROUTE, n_2023=1) |
| path_efficiency | 7 | 1 | 1 (CORNER_ROUTE, n_2023=1) |
| max_dir_change | 0 | 8 | 1 (CORNER_ROUTE, n_2023=1) |
| duration | 1 | 7 | 1 (CORNER_ROUTE, n_2023=1) |

**结论**: path_efficiency 最稳定（7/9 EQUIVALENT），peak_speed 较稳定（5/9），max_dir_change 和 duration 不稳定。c3_year_stability 条件 NOT MET（需 ≥ 50% EQUIVALENT，实际 12/36 = 33.3%）。

---

## 4. Route-Level Model Performance

**数据来源**: `route_level_model_results.csv`

| Model | R² | MAE | RMSE | N Features |
|-------|-----|-----|------|------------|
| M1_overall_mean (baseline) | 0.0 | 1.8381 | 2.3551 | 0 |
| M2_route_mean | 0.1399 | 1.7083 | 2.1842 | 12 |
| M3_route_cushion | 0.1438 | 1.6973 | 2.1792 | 13 |
| M4_full_context (best) | 0.222 | 1.5793 | 2.0774 | 28 |
| M5_traditional | 0.2148 | 1.5904 | 2.0869 | 36 |
| M6_skill_drill | 0.1652 | 1.6088 | 2.1518 | 128 |
| M7_combined | 0.1648 | 1.61 | 2.1523 | 136 |
| M8_mixed_effects | N/A | N/A | N/A | formula |

N_plays=6527, N_players=32。

**关键发现**:
- M4_full_context（route type + cushion + coverage + season）表现最佳，R²=0.222
- M5_traditional（M4 + 传统 combine 指标）R²=0.2148，ΔR² vs M4 = -0.0071，传统指标未增加价值
- M6_skill_drill（M4 + skill drill features）R²=0.1652，ΔR² vs M4 = -0.0567，skill drill features 显著降低性能
- M7_combined R²=0.1648，ΔR² vs M4 = -0.0571，组合特征同样降低性能

---

## 5. Player-Level Model Performance

**数据来源**: `model_comparison.csv`

所有 12 个 player-level 模型变体均显示 N/A（R², MAE, RMSE 全部 N/A），n_players=0。

原因：player-level separation 数据中无足够球员满足 LOPO-CV 阈值（≥30 routes），导致无法构建有效模型。

**结论**: Player-level 预测完全不可行——NOT SUPPORTED by current data。

---

## 6. Incremental Value

**数据来源**: `incremental_value.csv`

| Comparison | Level | ΔR² | Interpretation |
|------------|-------|------|----------------|
| C_vs_A | player | N/A | Player-level models failed |
| C_reduced_vs_A | player | N/A | Player-level models failed |
| M5_vs_M4 | route | -0.0071 | Traditional features do NOT add value |
| M6_vs_M4 | route | -0.0567 | Skill drill features do NOT add value |
| M7_vs_M4 | route | -0.0571 | Combined features do NOT add value |
| M7_vs_M5 | route | -0.05 | Combined do NOT add value over traditional |

**结论**: 在 route level，combine-derived features（无论是传统指标还是 skill drill sensor 数据）均不增加预测价值。c5_incremental_value 条件 NOT MET。

---

## 7. TERI Assessment

**数据来源**: `teri_condition_check.csv`

| Condition | Status | Evidence |
|-----------|--------|----------|
| c1_icc_reliability | NOT MET | 0 features with ICC > 0.5 AND CI not crossing 0 |
| c2_drill_route_mapping | MET | 6 Strong Matches with paired CI support |
| c3_year_stability | NOT MET | 12/36 EQUIVALENT (需 ≥ 50%) |
| c4_model_performance | NOT MET | Best player-level OOF R² = nan; Best route-level OOF R² = 0.222 |
| c5_incremental_value | NOT MET | Best ΔR² = nan; No statistical significance |
| c6_sample_size | MET | 24 players with ≥30 routes; 6983 total observations |

**TERI: NOT CONSTRUCTED**（仅 2/6 条件满足）

---

## 总体结论

1. **Drill-route mapping 成功验证**: 6 个 route-specific drill 均达到 Strong Match，配对 CI 支持
2. **ICC 可靠性不足**: 虽有点估计 > 0.5 的 feature，但所有 CI cross zero（repeats=2 太少）
3. **Year stability 不充分**: 仅 33.3% feature-drill 组合 EQUIVALENT
4. **Route-level 预测有效但 combine features 无增量价值**: M4 R²=0.222 为最佳，添加任何 combine features 均降低性能
5. **Player-level 预测完全失败**: 无足够数据构建有效模型
6. **TERI 无法构建**: 4/6 条件 NOT MET
