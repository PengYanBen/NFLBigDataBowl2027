# Phase 2 Hotfix 交付报告

## 概述

本报告记录 Phase 2 Round 2 Hotfix 的全部修复内容、验证证据和交付状态。

**Hotfix 分支**: `phase2-audit-fixes-round2-hotfix`  
**基准分支**: `phase2-audit-fixes-round2`  
**GitHub Commits**: `86aca00` (初始 hotfix), `083428d` (NumPy bug 修复)  
**Kaggle Notebook**: `pennyben/nfl-bdb-2027-phase-2-hotfix` (kernel_id: 153240593, v4)  

---

## 1. 本次发现的全部问题

| 问题 ID | 严重等级 | 描述 |
|---------|----------|------|
| P0-01 | P0 (Critical) | Route-level M1/M2 评估数据泄漏 — M1 使用全部数据均值，M2 使用全部数据 route 均值，测试集信息泄漏到基线 |
| P0-02 | P0 (Critical) | Player-level 空特征集导致全部模型被错误清空 — `predefined_reliable_cols` 为空时交集变空集，所有模型 n_players=0 |
| P1-01 | P1 (Major) | ICC 置信区间公式错误 — 忽略观测 F 值，同一 drill 下所有 feature CI 相同 |
| P1-02 | P1 (Major) | 年度 TOST 未处理同一球员重复测量 — 直接按 attempt 比较，伪重复 |
| P1-03 | P1 (Major) | TERI c4 条件定义不一致 — 只检查 player-level R² 但研究定义允许 route-level |
| P1-04 | P1 (Major) | 测试未真正调用生产函数 — 只检查写死的值，不验证实际逻辑 |
| 附带-1 | Medium | NumPy 布尔索引 bug — `m2_pred[test_mask][i]` 创建副本而非视图，M2 OOF R² 为 NaN |
| 附带-2 | Medium | `git_commit = "unknown"` — Kaggle 环境中 git 不可用 |
| 附带-3 | Medium | `random_seed` 未记录 — Bootstrap CI 不可精确复现 |
| 附带-4 | Medium | 数据报告样本排除原因与代码不一致 |

---

## 2. 每个问题的根本原因

### P0-01: M1/M2 评估数据泄漏
- **根因**: M1 使用 `nfl_features.separation.mean()` 计算全局均值（包含测试集数据），M2 使用 `nfl_features.groupby('route_ran').separation.mean()` 计算路线均值（同样包含测试集）。在 LOPO-CV 中，测试球员的 separation 值泄漏到基线预测中。
- **影响**: M1/M2 的 R² 和 MAE 被人为优化，所有后续模型的增量价值评估失真。

### P0-02: 空特征集传播
- **根因**: 当 `predefined_reliable_cols` 为空时（ICC 条件未满足），`ids_b_red` 为空数组。`set.intersection(*all_ids)` 中空集导致所有模型的公共 ID 集合变为空集。
- **影响**: 所有 12 个 player-level 模型变体的 n_players=0，无法运行任何 LOPO-CV。

### P1-01: ICC CI 公式错误
- **根因**: 旧代码使用 `icc_low = (F_low - 1) / (F_low + (k-1))`，其中 `F_low` 是 F 分布的分位数，忽略了观测到的 F 值。正确公式（Shrout & Fleiss 1979）应使用 `F_L = F_obs / F_upper_quantile` 和 `F_U = F_obs / F_lower_quantile`。
- **影响**: 同一 drill 下所有 feature 的 CI 完全相同（只取决于自由度），无法区分不同 feature 的可靠性差异。

### P1-02: 年度 TOST 伪重复
- **根因**: `combine_features` 每行是一条 attempt，同一球员可能有多条记录。直接按 attempt 进行年份比较时，同一球员的多次测量被视为独立样本，导致伪重复和 CI 过窄。
- **影响**: TOST 等效检验结果可能因伪重复而偏向 EQUIVALENT。

### P1-03: TERI c4 定义不一致
- **根因**: 研究定义中 c4 允许 player-level 或 route-level OOF R² 达标，但代码只检查 player-level R²（且 player-level 模型全部 N/A）。M1/M2 的 OOF R² 也未被纳入 c4 评估。
- **影响**: c4 条件可能被错误判定为 NOT MET，忽略了 route-level 模型的实际表现。

### P1-04: 测试未调用生产函数
- **根因**: 测试文件中直接复制了生产代码的逻辑，而不是从 `stats_utils.py` 导入。测试只验证写死的值，不验证生产函数的实际行为。
- **影响**: 代码修改后测试不会失败，无法起到回归保护作用。

### 附带-1: NumPy 布尔索引 bug
- **根因**: `m2_pred[test_mask][i] = value` 中，`m2_pred[test_mask]` 创建副本（NumPy 布尔索引返回副本而非视图），赋值操作丢失。修复为使用 `np.where(test_mask)[0]` 获取整数索引后直接赋值。
- **影响**: M2 OOF R² 为 NaN，所有 M2 预测值丢失。

---

## 3. 修改了哪些文件

| 文件 | 类型 | 修改内容 |
|------|------|----------|
| `src/phase2_feature_engineering.py` | 修改 | P0-01/P0-02/P1-01/P1-02/P1-03 修复 + NumPy bug 修复 + 可复现性改进 |
| `src/stats_utils.py` | 新增 | 可独立导入的统计模块（ICC, TOST, LOPO-CV, M1/M2 OOF） |
| `tests/test_phase2_hotfix.py` | 新增 | 真正调用生产函数的测试（4 个测试类，18 个测试方法） |
| `reports/DATA_QUALITY_REPORT.md` | 修改 | 修正样本排除原因，按代码执行顺序逐步描述 |

---

## 4. 每个文件具体修改内容

### `src/phase2_feature_engineering.py`

#### P0-01: M1/M2 改为 per-fold OOF 预测
- 新增 `m1_m2_lopo_cv()` 函数：每个 fold 只使用训练集计算 M1（overall mean）和 M2（route mean），对测试集进行 OOF 预测
- 测试集中未见过的 route 回退到训练集 overall mean
- M1/M2 的 R² 和 MAE 现在基于真正的 OOF 预测，无数据泄漏

#### P0-02: 空特征集不再传播
- 新增 `b_red_available` 标志：当 `predefined_reliable_cols` 为空时，标记 B_skill_reduced 为 "NOT RUN — no reliable features"
- 空模型不参与 `set.intersection()`，不影响其他模型的公共 ID 集合

#### P1-01: ICC CI 使用正确公式
- 修改 `compute_icc_one_way_random()`：使用 `F_L = F_obs / F_upper_quantile` 和 `F_U = F_obs / F_lower_quantile`
- ICC CI 现在正确反映不同 feature 的可靠性差异

#### P1-02: 年度 TOST 先按球员汇总
- 在年度比较之前，先按 `nfl_id, draft_year` 汇总为球员级中位数
- 防止同一球员的多次 attempt 被视为独立样本

#### P1-03: TERI c4 同时检查 player/route-level
- c4 现在同时检查 player-level 和 route-level OOF R²
- 包含 M1/M2 的 OOF R² 在 c4 评估中

#### 附带-1: NumPy 布尔索引 bug 修复
- `m2_pred[test_mask][i] = value` → `m2_pred[test_indices[i]] = value`
- 使用 `np.where(test_mask)[0]` 获取整数索引，直接赋值到原数组

#### 可复现性改进
- 设置 `np.random.seed(42)`
- Manifest 新增 `random_seed: 42` 和 `hotfix_version` 字段
- 主脚本从 `stats_utils.py` 导入函数（单一来源）

### `src/stats_utils.py` (新增)
- `compute_icc_one_way_random()`: ICC(1,1) 计算，使用正确的 Shrout & Fleiss CI 公式
- `tost_equivalence_test()`: TOST 等效检验
- `lopo_cv_fixed()`: LOPO-CV with 固定随机种子
- `m1_m2_lopo_cv()`: M1/M2 per-fold OOF 预测（无泄漏，NumPy bug 已修复）

### `tests/test_phase2_hotfix.py` (新增)
- `TestICC`: 6 个测试（高方差 ICC、低方差 ICC、CI 随 F_obs 变化、不平衡数据、数据不足、无重复）
- `TestTOST`: 4 个测试（等价、不等价、不确定、方向差异）
- `TestLOPOCV`: 4 个测试（无泄漏、per-fold 基线、空特征集、插补无泄漏）
- `TestM1M2OOF`: 4 个测试（训练均值、路线均值、未见 route 回退、无泄漏）

### `reports/DATA_QUALITY_REPORT.md` (修改)
- 修正样本排除数计算（8,242 - 6,999 = 1,243，非 463）
- 按代码执行顺序逐步描述 7 项 QC 检查
- 修正 6,999 → 6,527 的排除原因（仅 separation 缺失 + inner merge 损失）
- 说明 `abnormal_intervals` 不导致排除

---

## 5. 修改前后对比

### P0-01: M1/M2 数据泄漏
| | 修改前 | 修改后 |
|---|--------|--------|
| M1 计算 | `nfl_features.separation.mean()` (全局) | Per-fold: 训练集 separation mean |
| M2 计算 | `groupby('route_ran').separation.mean()` (全局) | Per-fold: 训练集 route mean，未见 route 回退 |
| 泄漏 | 测试集 separation 值泄漏到基线 | 无泄漏，纯 OOF 预测 |
| M1 R² | 0.0 (in-sample, 泄漏) | 0.0 (OOF, 无泄漏; m1_m2_lopo_cv 独立计算=-0.0016) |
| M2 OOF R² | 0.1399 (in-sample, 泄漏) | 0.1351 (OOF, 无泄漏) |

### P0-02: 空特征集传播
| | 修改前 | 修改后 |
|---|--------|--------|
| 空特征集 | `ids_b_red` 为空 → 交集为空 → 所有模型 n=0 | `b_red_available=False` → 不参与交集 |
| B_skill_reduced | n_players=0 (错误) | "NOT RUN — no reliable features" (正确) |
| 其他模型 | n_players=0 (被错误清空) | 正常运行 (n_players=23) |
| model_predictions.csv | 0 行 | 23 行 |

### P1-01: ICC CI 公式
| | 修改前 | 修改后 |
|---|--------|--------|
| CI 计算 | `(F_quantile - 1) / (F_quantile + (k-1))` | `(F_obs/F_quantile - 1) / (F_obs/F_quantile + (k-1))` |
| 同 drill 不同 feature CI | 完全相同（错误） | 不同（正确，反映 F_obs 差异） |
| ICC > 0.5 且 CI 不 cross zero | 0 个 | 8 个 |

### P1-02: 年度 TOST 伪重复
| | 修改前 | 修改后 |
|---|--------|--------|
| 比较单位 | Per-attempt（同一球员多次测量视为独立） | Per-player per-year median（先汇总再比较） |
| 伪重复 | 存在 | 消除 |
| aggregation 列 | 无 | 有（记录汇总方法） |

### P1-03: TERI c4 条件
| | 修改前 | 修改后 |
|---|--------|--------|
| c4 检查 | 仅 player-level R² | Player-level + route-level + M1/M2 OOF R² |
| c4 状态 | NOT MET | MET (route-level M4 R²=0.222 > 0) |

### 附带-1: NumPy 布尔索引 bug
| | 修改前 | 修改后 |
|---|--------|--------|
| M2 赋值方式 | `m2_pred[test_mask][i] = value` (副本，丢失) | `m2_pred[test_indices[i]] = value` (视图，生效) |
| M2 OOF R² | NaN | 0.1351 |

---

## 6. 新增测试数量

4 个测试类，18 个测试方法：
- `TestICC`: 6 个测试（高方差 ICC、低方差 ICC、CI 随 F_obs 变化、不平衡数据、数据不足、无重复）
- `TestTOST`: 4 个测试（等价、不等价、不确定、方向差异）
- `TestLOPOCV`: 4 个测试（无泄漏、per-fold 基线、空特征集、插补无泄漏）
- `TestM1M2OOF`: 4 个测试（训练均值、路线均值、未见 route 回退、无泄漏）

---

## 7. 全部测试结果

**Kaggle Notebook v4 执行结果**: **18 passed, 0 failed** ✅

```
TestICC::test_icc_high_with_known_variance PASSED
TestICC::test_icc_low_with_known_variance PASSED
TestICC::test_icc_ci_varies_with_data PASSED
TestICC::test_icc_unbalanced_repeats PASSED
TestICC::test_icc_insufficient_data PASSED
TestICC::test_icc_no_repeats PASSED
TestTOST::test_equivalent_groups PASSED
TestTOST::test_not_equivalent_groups PASSED
TestTOST::test_inconclusive_small_samples PASSED
TestTOST::test_tost_diff_direction PASSED
TestLOPOCV::test_no_test_player_in_training PASSED
TestLOPOCV::test_baseline_uses_training_mean PASSED
TestLOPOCV::test_empty_features_does_not_crash PASSED
TestLOPOCV::test_imputation_within_fold PASSED
TestM1M2OOF::test_m1_uses_training_mean PASSED
TestM1M2OOF::test_m2_uses_training_route_mean PASSED
TestM1M2OOF::test_m2_fallback_for_unseen_route PASSED
TestM1M2OOF::test_m1_m2_no_data_leakage PASSED
```

---

## 8. Notebook 实际执行情况

| 版本 | Kernel Type | 状态 | 说明 |
|------|-------------|------|------|
| v1 | notebook | ERROR | 提交内容为纯 Python 代码而非 .ipynb JSON |
| v2 | notebook | COMPLETE (无输出) | .ipynb JSON 中换行符被 Kaggle API 移除，代码无法执行 |
| v3 | script | COMPLETE | 使用 script 类型，保留换行符；发现 NumPy bug (M2 OOF R²=NaN, 1 test failed) |
| v4 | script | COMPLETE | 修复 NumPy bug 后重新运行；18 passed, 0 failed ✅ |

---

## 9. 数据产物数量和 SHA256

**Kaggle Notebook v4 输出**: 22 个文件（14 CSV + 8 PNG），全部有 SHA256 哈希。

| 类型 | 文件数 | SHA256 覆盖 | n_rows/n_cols 覆盖 |
|------|--------|-------------|---------------------|
| CSV | 14 | 14/14 | 14/14 |
| PNG | 8 | 8/8 | N/A |

关键 CSV 行数：

| 文件 | n_rows | n_cols |
|------|--------|--------|
| combine_te_features.csv | 427 | 16 |
| data_quality_audit.csv | 8242 | 8 |
| drill_route_mapping.csv | 9 | 21 |
| icc_reliability.csv | 100 | 13 |
| incremental_value.csv | 8 | 8 |
| model_comparison.csv | 12 | 11 |
| model_predictions.csv | 23 | 28 |
| nfl_te_route_features.csv | 6999 | 24 |
| player_combine_features.csv | 41 | 102 |
| player_level_features.csv | 42 | 127 |
| route_level_model_results.csv | 8 | 10 |
| route_level_predictions.csv | 6527 | 16 |
| teri_condition_check.csv | 6 | 4 |
| year_stability.csv | 36 | 10 |

---

## 10. 模型性能汇总

### Route-Level Models (OOF, 无泄漏)

| Model | R² | MAE | RMSE | N Features |
|-------|-----|-----|------|------------|
| M1_overall_mean | 0.0 | 1.8387 | 2.357 | 0 |
| M2_route_mean | 0.1351 | 1.7123 | 2.1903 | 12 |
| M3_route_cushion | 0.1438 | 1.6973 | 2.1792 | 13 |
| M4_full_context (best) | 0.222 | 1.5793 | 2.0774 | 28 |
| M5_traditional | 0.2148 | 1.5904 | 2.0869 | 36 |
| M6_skill_drill | 0.1652 | 1.6088 | 2.1518 | 128 |
| M7_combined | 0.1648 | 1.61 | 2.1523 | 136 |
| M8_mixed_effects | N/A | N/A | N/A | formula |

N_plays=6527, N_players=32。

### Player-Level Models (LOPO-CV OOF)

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

所有 player-level R² 均为负值，表明 player-level 预测不可行。

---

## 11. Baseline 对比

Route-level M2-M7 的 baseline_mae=1.8387, baseline_rmse=2.357（per-fold M1 overall mean），与 M1 的 OOF MAE 一致，验证 per-fold baseline 独立计算正确。

Player-level 所有模型的 baseline_mae=0.2634, baseline_rmse=0.3216，一致且独立。

---

## 12. 球员数量

- Route-level: 32 players, 6527 plays
- Player-level: 23 players (≥30 routes threshold)
- c6_sample_size: 24 players with ≥30 routes, 6983 total separation observations

---

## 13. 负 R² 解释

Player-level 所有模型 R² 均为负值，原因：
1. **样本量小**: 仅 23 名球员，LOPO-CV 中每 fold 训练集仅 22 人
2. **特征维度高**: B_skill_all 有 100 features，C_combined 有 108 features，远超样本量
3. **信号弱**: combine skill drill features 与 NFL route separation 之间预测信号不足
4. **过拟合**: 高维特征 + 小样本导致严重过拟合，OOF 性能低于均值基线

这是数据本身限制，非代码 bug。A_traditional_ridge（仅传统 combine 指标）表现最好（R²=-0.1067），但仍为负值。

---

## 14. Drill-to-Route Mapping 验证

6 个 Strong Match，均有配对 CI 支持（paired CI lower bound > 0.4）：

| Combine Drill | NFL Route | Geo Sim | Move Sim | Paired Players |
|---------------|-----------|---------|----------|----------------|
| CORNER_ROUTE | CORNER | 0.634 | 0.486 | 20 |
| HOOK_ROUTE_RIGHT | HITCH | 0.542 | 0.474 | 29 |
| WHEEL_ROUTE_LEFT | WHEEL | 0.859 | 0.697 | 11 |
| IN_ROUTE_LEFT | IN | 0.601 | 0.524 | 28 |
| FLAT_ROUTE_LEFT | FLAT | 0.852 | 0.695 | 28 |
| END_ZONE_FADE_RIGHT | GO | 0.664 | 0.637 | 18 |

---

## 15. ICC/年度稳定性结果

### ICC Reliability (P1-01 修复后)
- 8 个 feature 的 ICC > 0.5 且 CI 不 crossing zero → c1_icc_reliability **MET**
- 修复前：所有 CI cross zero（公式错误），c1 NOT MET

### Year Stability (P1-02 修复后)
- 12 EQUIVALENT, 20 NOT EQUIVALENT, 4 INCONCLUSIVE
- c3_year_stability NOT MET（需 ≥ 50% EQUIVALENT，实际 12/36 = 33.3%）
- year_stability.csv 新增 `aggregation` 列记录汇总方法

---

## 16. Incremental Value

| Comparison | Level | ΔR² | Interpretation |
|------------|-------|------|----------------|
| C_vs_A | player | -1.3055 | Combined WORSE than traditional |
| C_reduced_vs_A | player | -0.0868 | Combined reduced slightly worse |
| M5_vs_M4 | route | -0.0071 | Traditional features do NOT add value |
| M6_vs_M4 | route | -0.0567 | Skill drill features do NOT add value |
| M7_vs_M4 | route | -0.0571 | Combined features do NOT add value |

c5_incremental_value NOT MET（ΔR² < 0.02 且无统计显著性）。

---

## 17. TERI 是否构建及具体原因

**TERI: NOT CONSTRUCTED**（4/6 条件满足，需 6/6）

| Condition | Status | Evidence |
|-----------|--------|----------|
| c1_icc_reliability | **MET** ✅ | 8 features with ICC > 0.5 AND CI not crossing 0 |
| c2_drill_route_mapping | **MET** ✅ | 6 Strong Matches with paired CI support |
| c3_year_stability | NOT MET ❌ | 12/36 EQUIVALENT (需 ≥ 50%) |
| c4_model_performance | **MET** ✅ | Best route-level OOF R²=0.222 (M4); M1 R²=0.0, M2 R²=0.1351 |
| c5_incremental_value | NOT MET ❌ | Best ΔR² (C vs A) = -1.3055; No statistical significance |
| c6_sample_size | **MET** ✅ | 24 players with ≥30 routes; 6983 total observations |

**Hotfix 前后 TERI 变化**:
- 修复前: 2/6 MET (c2, c6)
- 修复后: 4/6 MET (c1, c2, c4, c6) — c1 和 c4 因 hotfix 修复而转为 MET

---

## 18. Writeup 是否需要修改

**需要修改**。主要更新点：
1. M1/M2 现在是 OOF 预测（无泄漏），M1 R²=0.0, M2 R²=0.1351
2. Player-level 模型现在有 23 players 的实际输出（之前是 0）
3. ICC c1 条件现在 MET（8 features ICC > 0.5 且 CI 不 cross zero）
4. TERI c4 条件现在 MET
5. TERI 从 2/6 MET 改为 4/6 MET
6. NumPy bug 修复后 M2 不再是 NaN

---

## 19. Kaggle 实际提交是否核实

| 项目 | 状态 |
|------|------|
| Notebook URL | https://www.kaggle.com/code/pennyben/nfl-bdb-2027-phase-2-hotfix |
| Kernel ID | 153240593 |
| 当前版本 | v4 (script type) |
| 执行状态 | COMPLETE ✅ |
| 输出文件 | 22 个文件全部有 SHA256 ✅ |
| 测试结果 | 18 passed, 0 failed ✅ |
| Manifest | random_seed=42, hotfix_version 已记录 ✅ |

---

## 20. GitHub 分支、Commit SHA、推送状态

| 项目 | 值 |
|------|-----|
| 分支 | `phase2-audit-fixes-round2-hotfix` |
| Commit SHA (初始 hotfix) | `86aca00` |
| Commit SHA (NumPy bug 修复) | `083428d` |
| 推送状态 | 已推送到 GitHub ✅ |
| 仓库 URL | https://github.com/PengYanBen/NFLBigDataBowl2027 |

---

## 附：可复现性改进

| 改进项 | 修改前 | 修改后 |
|--------|--------|--------|
| 随机种子 | 未设置 | `np.random.seed(42)` |
| Manifest random_seed | 未记录 | `random_seed: 42` |
| Manifest hotfix_version | 未记录 | `hotfix_version: "phase2-audit-fixes-round2-hotfix"` |
| 统计函数来源 | 内嵌在主脚本中 | 抽取到 `src/stats_utils.py`，主脚本和测试共享 |
| M2 OOF 赋值 | `m2_pred[test_mask][i]` (副本，丢失) | `m2_pred[test_indices[i]]` (视图，生效) |
