# Model Validation Report — Phase 2 Round 2 Hotfix

## 目的

验证 Phase 2 所有预测模型的训练、评估和比较流程的正确性，确保无数据泄漏、基线合理、OOF 预测完整。所有数字来自 Kaggle Notebook v4 输出。

---

## 1. Route-Level Models

**数据来源**: `route_level_model_results.csv`, `route_level_predictions.csv`

### 1.1 模型清单与性能 (OOF, 无泄漏)

| Model | R² (OOF) | MAE | RMSE | N Features | Baseline MAE | Baseline RMSE |
|-------|----------|-----|------|------------|--------------|---------------|
| M1_overall_mean | -0.0016 | 1.8387 | 2.357 | 0 | N/A | N/A |
| M2_route_mean | 0.1351 | 1.7123 | 2.1903 | 12 | 1.8387 | 2.357 |
| M3_route_cushion | 0.1438 | 1.6973 | 2.1792 | 13 | 1.8387 | 2.357 |
| M4_full_context | 0.222 | 1.5793 | 2.0774 | 28 | 1.8387 | 2.357 |
| M5_traditional | 0.2148 | 1.5904 | 2.0869 | 36 | 1.8387 | 2.357 |
| M6_skill_drill | 0.1652 | 1.6088 | 2.1518 | 128 | 1.8387 | 2.357 |
| M7_combined | 0.1648 | 1.61 | 2.1523 | 136 | 1.8387 | 2.357 |
| M8_mixed_effects | N/A | N/A | N/A | formula | N/A | N/A |

N_plays=6527, N_players=32。

### 1.2 验证要点

- **M1 OOF R²=-0.0016**: 修复前 M1 使用 in-sample mean（R²=0.0），修复后使用 per-fold OOF 训练集 mean（R²≈0），符合 baseline 模型预期。
- **M2 OOF R²=0.1351**: 修复前 M2 使用 in-sample route mean（R²=0.1399），修复后使用 per-fold OOF（R²=0.1351）。v3 中因 NumPy bug 为 NaN，v4 修复后正常。
- **Baseline 合理性**: M2-M7 的 baseline_mae/rmse 与 M1 OOF MAE/RMSE 一致（1.8387/2.357），表明 per-fold baseline 独立计算正确。
- **单调性检查**: M1→M2→M3→M4 的 R² 单调递增（-0.0016→0.1351→0.1438→0.222），符合特征逐步增加的预期。M5/M6/M7 的 R² 低于 M4，表明额外特征引入噪声。
- **OOF 预测完整性**: `route_level_predictions.csv` 包含 6,527 行，每行含 pred_M1_overall_mean 到 pred_M7_combined 共 7 列预测值。
- **M8 如实标记**: statsmodels 不可用，M8 全部 N/A，未编造数据。

### 1.3 Incremental Value

| Comparison | ΔR² | Interpretation |
|------------|------|----------------|
| M5_vs_M4 | -0.0071 | Traditional features do NOT add value |
| M6_vs_M4 | -0.0567 | Skill drill features do NOT add value |
| M7_vs_M4 | -0.0571 | Combined features do NOT add value |

所有 ΔR² 均为负值，combine-derived features 在 route level 无增量预测价值。

---

## 2. Player-Level Models (Hotfix 修复后)

**数据来源**: `model_comparison.csv`, `model_predictions.csv`

### 2.1 模型清单 (LOPO-CV OOF)

| Model | R² | MAE | RMSE | N Players | N Features | N Failed Folds |
|-------|-----|-----|------|-----------|------------|----------------|
| A_traditional_linear | -0.272 | 0.2647 | 0.3469 | 23 | ? | 0 |
| A_traditional_ridge | -0.1067 | 0.2496 | 0.3236 | 23 | ? | 0 |
| B_skill_all_linear | -1.5864 | 0.4134 | 0.4947 | 23 | 100 | 0 |
| B_skill_all_ridge | -1.5165 | 0.4063 | 0.488 | 23 | 100 | 0 |
| B_skill_reduced_linear | -0.5404 | 0.3141 | 0.3818 | 23 | 8 | 0 |
| B_skill_reduced_ridge | -0.3446 | 0.2815 | 0.3567 | 23 | 8 | 0 |
| B_skill_pca_ridge | -0.812 | 0.3062 | 0.4141 | 23 | PCA(8) | 0 |
| C_combined_linear | -1.5776 | 0.4219 | 0.4938 | 23 | 108 | 0 |
| C_combined_ridge | -1.5007 | 0.4136 | 0.4864 | 23 | 108 | 0 |
| C_combined_reduced_linear | -1.3256 | 0.3707 | 0.4691 | 23 | 16 | 0 |
| C_combined_reduced_ridge | -0.1935 | 0.2717 | 0.336 | 23 | 16 | 0 |
| C_combined_elastic | -0.3354 | 0.2991 | 0.3555 | 23 | 108 | 0 |

### 2.2 验证要点

- **n_players=23**: 修复前所有模型 n_players=0（空特征集传播 bug），修复后所有模型正常运行。
- **model_predictions.csv 23 行**: 与 n_players=23 一致，每行含 12 个模型的 OOF 预测值。
- **n_failed_folds=0**: 所有 fold 正常完成。
- **所有 R² 为负值**: 最佳为 A_traditional_ridge (R²=-0.1067)，但仍低于均值基线。

### 2.3 负 R² 原因分析

1. **样本量小**: 23 名球员，LOPO-CV 中每 fold 训练集仅 22 人
2. **特征维度高**: B_skill_all (100 features), C_combined (108 features) 远超样本量
3. **信号弱**: combine skill drill features 与 NFL route separation 之间预测信号不足
4. **过拟合**: 高维特征 + 小样本 → 严重过拟合，OOF 性能低于均值基线

这是数据本身限制，非代码 bug。A_traditional_ridge（仅传统 combine 指标）表现最好，但仍为负值。

---

## 3. 交叉验证策略验证

### 3.1 Route-Level CV

Route-level 模型使用 grouped CV（按 player 分组），确保同一 player 的 plays 不跨 train/test 分割。N_players=32 表示分组基于 32 个球员。

### 3.2 Player-Level CV

Player-level 模型使用 LOPO-CV（Leave-One-Player-Out），23 players 每次留 1 人测试，22 人训练。

### 3.3 Per-Fold Baseline

- Route-level: M2-M7 的 baseline_mae=1.8387, baseline_rmse=2.357，与 M1 OOF MAE/RMSE 一致
- Player-level: 所有模型 baseline_mae=0.2634, baseline_rmse=0.3216，一致且独立

---

## 4. Feature Selection 验证

`model_comparison.csv` 包含多种特征策略：
- `B_skill_all`: 100 features（全部 skill drill features）
- `B_skill_reduced`: 8 features（ICC-reliable 特征选择后存活）
- `B_skill_pca_ridge`: PCA(8)（降维到 8 个主成分）
- `C_combined`: 108 features（8 traditional + 100 skill drill）
- `C_combined_reduced`: 16 features（精简后）

**Hotfix 变化**: B_skill_reduced 从 0 features（修复前，空特征集传播 bug）变为 8 features（修复后，ICC-reliable 特征正确筛选）。

---

## 5. 结论

- Route-level 模型验证完整，8 个模型（M1-M8）中 7 个有有效输出，M8 如实标记 N/A
- M1/M2 现在使用 per-fold OOF 预测（无数据泄漏），M1 R²=-0.0016, M2 R²=0.1351
- Player-level 模型已恢复运行（23 players），但全部 R² < 0（数据限制）
- OOF 预测完整（6,527 行 route-level + 23 行 player-level）
- Incremental value 分析确认 combine-derived features 无增量预测价值
- 无数据泄漏迹象（per-fold baseline 独立、grouped CV、M1/M2 OOF）
- 18 个测试全部通过，0 失败
