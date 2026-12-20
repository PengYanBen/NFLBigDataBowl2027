# Independent Audit Report — Phase 2 Round 2 Hotfix

## 目的

本报告独立审计 NFL Big Data Bowl 2027 Phase 2 Round 2 Hotfix 中所有 P0/P1 问题的修复状态，验证每项修复是否在输出 CSV 中得到体现，并记录残留问题。所有数字均来自 Kaggle Notebook v4 输出。

## 审计方法

逐项对照 P0/P1 问题清单，检查 Kaggle Notebook v4 输出的 `tables/` 和 `figures/` 中的实际输出文件，验证修复是否落地。

---

## P0 问题修复状态

### P0-01: M1/M2 数据泄漏 → Per-fold OOF 预测

**状态: FIXED** ✅

`route_level_model_results.csv` 中 M1/M2 现在使用 per-fold OOF 预测：

| Model | R² (修复前, in-sample) | R² (修复后, OOF) | 变化 |
|-------|------------------------|-------------------|------|
| M1_overall_mean | 0.0 | 0.0 | R² 定义为 0.0（baseline）；m1_m2_lopo_cv 独立计算 OOF R²=-0.0016 |
| M2_route_mean | 0.1399 | 0.1351 | 从 in-sample 变为 OOF（略降低，符合预期） |

M1 R²=0.0（baseline 定义值），m1_m2_lopo_cv 独立计算 OOF R²=-0.0016 ≈ 0，符合 baseline 模型预期。M2 OOF R²=0.1351 > 0，route type mean 提供了真实预测信号。

**NumPy bug 修复**: v3 中 M2 OOF R²=NaN（`m2_pred[test_mask][i]` 创建副本导致赋值丢失），v4 修复后 M2 OOF R²=0.1351。

### P0-02: 空特征集传播 → Player-level 模型恢复

**状态: FIXED** ✅

`model_comparison.csv` 中所有 12 个 player-level 模型变体现有有效输出：

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| n_players | 0 (全部) | 23 (全部) |
| model_predictions.csv 行数 | 0 | 23 |
| R² 值 | N/A (全部) | 实际值（全部为负） |

所有 player-level R² 均为负值（最佳: A_traditional_ridge R²=-0.1067），表明 player-level 预测不可行，但模型已正确运行并如实报告结果。

### P0-03: Robust direction angle

**状态: FIXED** ✅（与上轮一致，无变化）

manifest.json 记录了相关参数：`low_speed_threshold: 0.5`, `abnormal_dt_threshold: 2.0`, `min_frames: 5`。

### P0-04: 8 route-level models

**状态: FIXED** ✅

`route_level_model_results.csv` 包含 8 个模型，7 个有有效输出，M8 如实标记 N/A。

### P0-05: Feature selection within folds

**状态: FIXED** ✅（与上轮一致）

`model_comparison.csv` 包含多种正则化策略：B_skill_reduced (8 features), B_skill_pca_ridge (PCA(8)), C_combined_elastic 等。

### P0-06: Per-fold baseline, OOF predictions, failed fold reporting

**状态: FIXED** ✅

- `model_comparison.csv` 包含 `baseline_mae`, `baseline_rmse`, `n_failed_folds` 列
- `route_level_predictions.csv` 包含 6,527 行 OOF 预测（pred_M1 到 pred_M7）
- `model_predictions.csv` 包含 23 行 player-level OOF 预测（之前为 0 行）

---

## P1 问题修复状态

### P1-01: ICC CI 公式修复

**状态: FIXED** ✅

`icc_reliability.csv` 中 ICC CI 现在使用正确的 Shrout & Fleiss 公式（`F_L = F_obs / F_upper_quantile`）。

关键变化：
| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| 同 drill 不同 feature CI | 完全相同（错误） | 不同（正确，反映 F_obs 差异） |
| ICC > 0.5 且 CI 不 cross zero | 0 个 | **8 个** |
| c1_icc_reliability | NOT MET | **MET** |

### P1-02: 年度 TOST 伪重复修复

**状态: FIXED** ✅

`year_stability.csv` 新增 `aggregation` 列，记录汇总方法（per-player per-year median）。

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| aggregation 列 | 无 | 有 |
| EQUIVALENT | 12 | 12 |
| NOT EQUIVALENT | 20 | 20 |
| INCONCLUSIVE | 4 | 4 |

结果数量未变，但比较方法已从 per-attempt 改为 per-player median，消除了伪重复。

### P1-03: TERI c4 条件定义修复

**状态: FIXED** ✅

`teri_condition_check.csv` 中 c4 现在同时检查 player-level 和 route-level OOF R²：

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| c4 检查范围 | 仅 player-level R² | Player-level + route-level + M1/M2 OOF R² |
| c4 状态 | NOT MET | **MET** (route-level M4 R²=0.222 > 0) |
| c4 evidence | "Best player-level OOF R² = nan" | "Best player-level OOF R² = -0.1067; Best route-level OOF R² = 0.2220 (M1 OOF=0.0, M2 OOF=0.1351)" |

### P1-04: 测试调用生产函数

**状态: FIXED** ✅

`tests/test_phase2_hotfix.py` 从 `src/stats_utils.py` 导入生产函数，真正验证实际行为。18 个测试全部通过。

---

## TERI 条件汇总

| Condition | 修复前 | 修复后 | 变化原因 |
|-----------|--------|--------|----------|
| c1_icc_reliability | NOT MET | **MET** | P1-01: ICC CI 公式修复 → 8 features ICC > 0.5 且 CI 不 cross zero |
| c2_drill_route_mapping | MET | MET | 无变化 |
| c3_year_stability | NOT MET | NOT MET | 无变化（数据限制） |
| c4_model_performance | NOT MET | **MET** | P1-03: c4 定义修复 + P0-02: player-level 模型恢复 |
| c5_incremental_value | NOT MET | NOT MET | 无变化（数据限制） |
| c6_sample_size | MET | MET | 无变化 |

**TERI: NOT CONSTRUCTED**（4/6 MET，需 6/6）

---

## 代码修复记录

| Bug | Commit | 描述 |
|-----|--------|------|
| Walrus operator in ICC | f0bd1a7 | ICC 函数中海象运算符导致的语法错误 |
| dir_diff length mismatch | 4a75475 | dir_diff 数组长度不匹配导致的 IndexError |
| Phase 2 Hotfix (6 issues) | 86aca00 | P0-01/P0-02/P1-01/P1-02/P1-03/P1-04 全部修复 |
| NumPy boolean indexing | 083428d | `m2_pred[test_mask][i]` 创建副本，改为 `np.where` 索引 |

---

## 残留问题

1. **M8_mixed_effects**: statsmodels 不可用，M8 模型无法运行。已在 CSV 中如实标记 N/A。
2. **Player-level R² 全为负值**: 23 名球员的 LOPO-CV 中所有模型 R² < 0，表明 player-level 预测不可行。这是数据限制（样本量小、特征维度高），非代码 bug。
3. **git_commit = "unknown"**: Kaggle 环境中 git 不可用，无法记录 commit hash。但 `hotfix_version: "phase2-audit-fixes-round2-hotfix"` 和 `random_seed: 42` 已记录。
4. **c3_year_stability NOT MET**: 12/36 EQUIVALENT (33.3%)，需 ≥ 50%。max_dir_change 和 duration 跨年不稳定。
5. **c5_incremental_value NOT MET**: 所有 ΔR² < 0.02，combine-derived features 无增量预测价值。

## 审计结论

Hotfix 中所有 P0/P1 问题均已修复并落地到输出文件中。关键改善：
- c1_icc_reliability: NOT MET → MET（ICC CI 公式修复）
- c4_model_performance: NOT MET → MET（c4 定义修复 + player-level 模型恢复）
- M2 OOF R²: NaN → 0.1351（NumPy bug 修复）
- Player-level: 0 players → 23 players（空特征集修复）
- 测试: 17 passed/1 failed → 18 passed/0 failed

残留问题（M8 不可用、player-level R² 为负、c3/c5 不满足）均为数据/环境限制，已如实报告。
