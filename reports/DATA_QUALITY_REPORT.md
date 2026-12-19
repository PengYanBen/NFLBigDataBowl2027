# Data Quality Report — Phase 2 Hotfix

## 目的

评估 NFL Big Data Bowl 2027 Phase 2 数据管线的数据质量，涵盖原始数据规模、QC 过滤、特征工程输出和完整性审计。所有数字来自 Kaggle Notebook v4 输出文件。

---

## 1. 原始数据规模

| 数据集 | 规模 |
|--------|------|
| game_tracking 总行数 | 22,654,290 |
| TE players | 42 |
| TE REG plays with route_ran | 8,242 |
| NFL route features (通过 QC) | 6,999 |
| Route-level model 使用 | 6,527 |

### 1.1 样本排除流程（按代码执行顺序）

**阶段 1：初始筛选** — 从 `player_play` 表筛选 TE 球员的 REG 比赛且有 `route_ran` 记录的 play，得到 8,242 plays。

**阶段 2：逐 play 质量审计** — 对 8,242 plays 依次执行以下 7 项检查，未通过的 play 被排除并记录 `exclusion_reason`：

| 检查顺序 | exclusion_reason | 说明 |
|----------|------------------|------|
| Check 1 | `no_ball@ball_snap` | play 缺少 `ball_snap` 事件 |
| Check 2 | `no_pass_forward` | play 缺少 `pass_forward` 事件 |
| Check 3 | `pass_forward_before_snap` | `pass_forward` 时间 ≤ `ball_snap` 时间（逻辑异常） |
| Check 4 | `event_time_outside_tracking` | `ball_snap` 或 `pass_forward` 时间超出 tracking 数据时间范围 |
| Check 5 | `min_frames_not_met` | tracking 总帧数 < 5，或裁剪到 `[ball_snap, pass_forward]` 窗口后帧数 < 5 |
| Check 6 | `duplicate_timestamps` | 去重后帧数 < 5（去重保留首条记录） |
| Check 7 | `feature_extraction_failed` | `compute_kinematic_features()` 返回 None（如全零位移） |

> **注意**：`abnormal_intervals`（帧间隔 > 2.0s 或 ≤ 0）**不导致排除**，仅在审计记录中标记为 `n_abnormal_intervals`，由特征提取函数内部处理。

通过全部 7 项检查的 play：6,999（排除 1,243 plays）。

**阶段 3：Route-level 模型数据构建** — 从 6,999 NFL route features 中：
1. 筛选 `separation.notna()`：排除缺少 separation 值的 play
2. 与 `player_combine_pivot` 做 inner merge：排除没有 combine drill 数据的球员的 play

最终得到 6,527 route-level observations。`cushion` 缺失值用中位数填充，`coverage`/`coverage_type` 缺失值用 `'unknown'` 填充——这些**不导致排除**。

---

## 2. QC 检查项

### 2.1 Event Validation（Check 1-3）

- **Check 1**：play 必须包含 `ball_snap` 事件，否则排除（`no_ball_snap`）
- **Check 2**：play 必须包含 `pass_forward` 事件，否则排除（`no_pass_forward`）
- **Check 3**：`pass_forward` 时间必须 > `ball_snap` 时间，否则排除（`pass_forward_before_snap`）

这三项确保 tracking 窗口严格为 `[ball_snap, pass_forward]`，避免使用 post-pass 信息。

### 2.2 Event Time Within Tracking（Check 4）

`ball_snap` 和 `pass_forward` 时间必须在 tracking 数据的时间范围内。超出范围的 play 被排除（`event_time_outside_tracking`）。

### 2.3 Min Frames（Check 5）

`MIN_FRAMES=5`。此检查在两个位置执行：
1. 裁剪窗口前：tracking 总帧数 < 5 → 排除
2. 裁剪到 `[ball_snap, pass_forward]` 窗口后：route 帧数 < 5 → 排除

### 2.4 Duplicate Timestamps（Check 6）

检测 route 窗口内的重复时间戳。去重（保留首条）后若帧数 < 5 → 排除（`duplicate_timestamps`）。PASSED plays 中 `n_duplicate_timestamps` 一般为 0。

### 2.5 Abnormal Intervals（不排除，仅标记）

`n_abnormal_intervals` 检测帧间隔异常（`ABNORMAL_DT_THRESHOLD=2.0`，即 dt > 2.0s 或 dt ≤ 0）。**此项不导致排除**，仅在审计记录中标记，由特征提取函数内部处理（Savitzky-Golay 滤波等）。

### 2.6 Feature Extraction（Check 7）

`compute_kinematic_features()` 对 route 窗口计算 10 个运动学特征。若返回 None（如全零位移等异常情况）→ 排除（`feature_extraction_failed`）。

### 2.7 Audit Trail

`data_quality_audit.csv` 包含 8,242 行，每行对应一个 TE REG play，记录 `exclusion_reason`（PASSED 或具体原因），确保所有 play 可追溯。

---

## 3. 特征工程输出

### 3.1 Combine TE Features

`combine_te_features.csv`: 427 行 × 16 列
- 10 个 kinematic features + drill_name, event_id, attempt, n_frames, nfl_id, draft_year
- 42 个 TE players 的 combine drill 数据

### 3.2 NFL TE Route Features

`nfl_te_route_features.csv`: 6,999 行 × 24 列
- 10 个 kinematic features + separation, cushion, coverage, route_ran, season 等
- 通过全部 QC 检查的 NFL route 数据

### 3.3 Player Combine Features

`player_combine_features.csv`: 41 行 × 102 列
- 10 features × 10 drills = 100 feature 列 + nfl_id + draft_year
- 41 个有 combine 数据的 TE players

### 3.4 Player Level Features

`player_level_features.csv`: 42 行 × 127 列
- 8 traditional combine metrics + 100 skill drill features + 10 NFL route features + separation stats
- 42 个 TE players

---

## 4. Manifest 完整性

`manifest.json` 记录了 22 个文件的元数据：

| 类型 | 数量 | SHA256 覆盖 |
|------|------|-------------|
| CSV | 14 | 全部覆盖 |
| PNG | 8 | 全部覆盖 |

每个 CSV 文件均记录 `n_rows`, `n_cols`, `columns` 数组。

Manifest 关键字段：
- `random_seed`: 42
- `hotfix_version`: phase2-audit-fixes-round2-hotfix
- `git_commit`: unknown（Kaggle 环境中 git 不可用）
- `generated_at`: 2026-12-19T06:48:31.032963

---

## 5. 数据质量问题

### 5.1 ICC Repeats 不足

10 个 drill 中仅 4 个有多次尝试数据（n_players_multi > 0）。其余 6 个 drill 的 n_players_multi = 0，无法计算 ICC。即使有数据的 4 个 drill，repeats_median 也仅为 2。

**Hotfix 后变化**：ICC CI 公式修复后（使用 Shrout & Fleiss 正确公式），8 个 feature 的 ICC > 0.5 且 CI 不 crossing zero，c1_icc_reliability 条件 MET。修复前所有 CI cross zero（公式错误）。

### 5.2 CORNER_ROUTE 2023 年样本不足

`year_stability.csv` 中 CORNER_ROUTE 的 n_2023=1，导致 2023 vs 2024 和 2023 vs 2025 的 TOST 结果为 INCONCLUSIVE（无法计算 CI）。

### 5.3 END_ZONE_FADE_RIGHT 和 OVER_SHOULDER_ADJUST 2023 年无数据

这两个 drill 的 n_2023=0，仅能比较 2024 vs 2025。

### 5.4 Player-level 模型 R² 全为负值

**Hotfix 后变化**：空特征集传播 bug 修复后，所有 12 个 player-level 模型变体现有 23 players 的有效输出（之前 n_players=0）。但所有 R² 均为负值（最佳: A_traditional_ridge R²=-0.1067），表明 player-level 预测不可行——这是数据限制（23 名球员样本量小、特征维度高），非代码 bug。

### 5.5 M8 Mixed Effects 不可用

`route_level_model_results.csv` 中 M8_mixed_effects 全部 N/A，statsmodels 库不可用或模型拟合失败。

### 5.6 Year Stability 不充分

36 个 feature-drill 组合中仅 12 个 EQUIVALENT（33.3%），需 ≥ 50% 才能满足 c3 条件。max_dir_change 和 duration 跨年不稳定。

---

## 6. 结论

数据管线在 QC 层面完整可靠：8,242 plays 全部有审计记录，6,999 plays 通过 QC，manifest 覆盖所有输出文件。

**Hotfix 后关键改善**：
- ICC CI 公式修复 → 8 features ICC > 0.5 且 CI 不 cross zero → c1 MET
- 空特征集修复 → player-level 模型恢复运行（23 players）
- M1/M2 OOF 预测 → 无数据泄漏（M1 R²=0.0, M2 R²=0.1351）
- TERI: 2/6 MET → 4/6 MET

主要数据质量限制在于 combine drill 的重复测量不足（repeats=2）和部分 drill 在特定年份的样本缺失，这些是原始数据本身的限制而非管线 bug。
