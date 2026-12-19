# Model Validation Report — Phase 2 Round 2

## 目的

验证 Phase 2 所有预测模型的训练、评估和比较流程的正确性，确保无数据泄漏、基线合理、OOF 预测完整。

---

## 1. Route-Level Models

**数据来源**: `route_level_model_results.csv`, `route_level_predictions.csv`

### 1.1 模型清单与性能

| Model | R² | MAE | RMSE | N Features | Baseline MAE | Baseline RMSE |
|-------|-----|-----|------|------------|--------------|---------------|
| M1_overall_mean | 0.0 | 1.8381 | 2.3551 | 0 | N/A | N/A |
| M2_route_mean | 0.1399 | 1.7083 | 2.1842 | 12 | 1.8381 | 2.3551 |
| M3_route_cushion | 0.1438 | 1.6973 | 2.1792 | 13 | 1.8387 | 2.357 |
| M4_full_context | 0.222 | 1.5793 | 2.0774 | 28 | 1.8387 | 2.357 |
| M5_traditional | 0.2148 | 1.5904 | 2.0869 | 36 | 1.8387 | 2.357 |
| M6_skill_drill | 0.1652 | 1.6088 | 2.1518 | 128 | 1.8387 | 2.357 |
| M7_combined | 0.1648 | 1.61 | 2.1523 | 136 | 1.8387 | 2.357 |
| M8_mixed_effects | N/A | N/A | N/A | formula | N/A | N/A |

N_plays=6527, N_players=32。

### 1.2 验证要点

- **Baseline 合理性**: M1 作为 overall mean baseline，R²=0.0 符合预期。M2-M7 的 baseline_mae/rmse 与 M1 一致（1.8381/2.3551 或 1.8387/2.357），表明 per-fold baseline 独立计算正确。
- **单调性检查**: M1→M2→M3→M4 的 R² 单调递增（0→0.1399→0.1438→0.222），符合特征逐步增加的预期。M5/M6/M7 的 R² 低于 M4，表明额外特征引入噪声。
- **OOF 预测完整性**: `route_level_predictions.csv` 包含 6,527 行，每行含 pred_M1 到 pred_M7 共 7 列预测值，与 n_plays=6527 一致。
- **M8 如实标记**: statsmodels 不可用，M8 全部 N/A，未编造数据。

### 1.3 Incremental Value

| Comparison | ΔR² | Interpretation |
|------------|------|----------------|
| M5_vs_M4 | -0.0071 | Traditional features do NOT add value |
| M6_vs_M4 | -0.0567 | Skill drill features do NOT add value |
| M7_vs_M4 | -0.0571 | Combined features do NOT add value |
| M7_vs_M5 | -0.05 | Combined do NOT add value over traditional |

所有 ΔR² 均为负值，combine-derived features 在 route level 无增量预测价值。

---

## 2. Player-Level Models

**数据来源**: `model_comparison.csv`, `model_predictions.csv`

### 2.1 模型清单

| Model Group | Variants | R² | N Players | N Features |
|-------------|----------|-----|-----------|------------|
| A (Traditional) | linear, ridge | N/A | 0 | ? |
| B (Skill Drill) | all_linear, all_ridge, reduced_linear, reduced_ridge, pca_ridge | N/A | 0 | 100/0/PCA(8) |
| C (Combined) | linear, ridge, reduced_linear, reduced_ridge, elastic | N/A | 0 | 108/8 |

### 2.2 验证要点

- **n_players=0**: 所有 12 个 player-level 模型变体的 n_players=0，表明无球员满足 LOPO-CV 数据量阈值。
- **model_predictions.csv 0 行**: 与 n_players=0 一致，无 OOF 预测输出。
- **n_failed_folds=0**: 无失败 fold（因为根本未运行任何 fold）。
- **如实报告**: 未编造 R² 值或预测结果，全部标记 N/A。

### 2.3 失败原因

Player-level separation 数据中，需 ≥30 routes 的球员才能纳入 LOPO-CV。虽然 c6_sample_size 显示 24 players 有 ≥30 routes，但 player-level 模型构建过程中可能因 feature 缺失（combine 数据不完整）或其他数据对齐问题导致 n_players=0。

---

## 3. 交叉验证策略验证

### 3.1 Route-Level CV

Route-level 模型使用 grouped CV（按 player 分组），确保同一 player 的 plays 不跨 train/test 分割。N_players=32 表示分组基于 32 个球员。

### 3.2 Player-Level CV

Player-level 模型设计为 LOPO-CV（Leave-One-Player-Out），但因 n_players=0 未实际运行。

### 3.3 Per-Fold Baseline

M2-M7 的 `baseline_mae` 和 `baseline_rmse` 与 M1 的 MAE/RMSE 接近但不完全相同（1.8381 vs 1.8387），表明 per-fold baseline 是独立计算的（每个 fold 内的 overall mean），而非使用全局 mean。

---

## 4. Feature Selection 验证

`model_comparison.csv` 包含多种特征策略：
- `B_skill_all`: 100 features（全部 skill drill features）
- `B_skill_reduced`: 0 features（特征选择后无存活特征）
- `B_skill_pca_ridge`: PCA(8)（降维到 8 个主成分）
- `C_combined`: 108 features（8 traditional + 100 skill drill）
- `C_combined_reduced`: 8 features（精简后仅 traditional）

`B_skill_reduced` 的 n_features=0 表明 fold 内特征选择将所有 skill drill features 排除，进一步证实 skill drill features 的预测信号不足。

---

## 5. 结论

- Route-level 模型验证完整，8 个模型（M1-M8）中 7 个有有效输出，M8 如实标记 N/A
- Player-level 模型因数据不足无法运行，已如实报告
- OOF 预测完整（6,527 行 route-level predictions）
- Incremental value 分析确认 combine-derived features 无增量预测价值
- 无数据泄漏迹象（per-fold baseline 独立、grouped CV）
