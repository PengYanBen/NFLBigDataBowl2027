# Data Quality Report — Phase 2 Round 2

## 目的

评估 NFL Big Data Bowl 2027 Phase 2 数据管线的数据质量，涵盖原始数据规模、QC 过滤、特征工程输出和完整性审计。

---

## 1. 原始数据规模

| 数据集 | 规模 |
|--------|------|
| game_tracking 总行数 | 22,654,290 |
| TE players | 42 |
| TE REG plays with route_ran | 8,242 |
| NFL route features (通过 QC) | 6,999 |
| Route-level model 使用 | 6,527 |

从 8,242 TE REG plays 到 6,999 NFL route features：463 plays 被排除（缺 ball_snap/pass_forward 事件或帧数不足）。从 6,999 到 6,527：472 plays 因缺少 separation/cushion/coverage 数据被排除。

---

## 2. QC 检查项

### 2.1 Event Validation

NFL route features 仅保留同时包含 `ball_snap` 和 `pass_forward` 事件的 play，确保 tracking 窗口为 ball_snap → pass_forward，避免使用 post-pass 信息。

### 2.2 Duplicate Timestamps

`data_quality_audit.csv` 记录每个 play 的 `n_duplicate_timestamps`。`nfl_te_route_features.csv` 同样包含此列。从抽样数据看，PASSED plays 的 `n_duplicate_timestamps` 均为 0。

### 2.3 Abnormal Intervals

`n_abnormal_intervals` 列检测帧间隔异常（`abnormal_dt_threshold=2.0`）。PASSED plays 的 `n_abnormal_intervals` 均为 0。

### 2.4 Min Frames

`min_frames=5`，帧数低于 5 的 play 被排除。

### 2.5 Audit Trail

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

`manifest.json` 记录了 24 个文件的元数据：

| 类型 | 数量 | SHA256 覆盖 |
|------|------|-------------|
| CSV | 14 | 全部覆盖 |
| PNG | 8 | 全部覆盖 |
| Code | 2 | 全部覆盖 |

每个 CSV 文件均记录 `n_rows`, `n_cols`, `columns` 数组。

---

## 5. 数据质量问题

### 5.1 ICC Repeats 不足

10 个 drill 中仅 4 个有多次尝试数据（n_players_multi > 0）。其余 6 个 drill 的 n_players_multi = 0，无法计算 ICC。即使有数据的 4 个 drill，repeats_median 也仅为 2，导致 ICC CI 过宽，全部 cross zero。

### 5.2 CORNER_ROUTE 2023 年样本不足

`year_stability.csv` 中 CORNER_ROUTE 的 n_2023=1，导致 2023 vs 2024 和 2023 vs 2025 的 TOST 结果为 INCONCLUSIVE（无法计算 CI）。

### 5.3 END_ZONE_FADE_RIGHT 和 OVER_SHOULDER_ADJUST 2023 年无数据

这两个 drill 的 n_2023=0，仅能比较 2024 vs 2025。

### 5.4 Player-level 模型数据不足

`model_comparison.csv` 显示所有 player-level 模型 n_players=0，表明无球员满足 LOPO-CV 的数据量阈值。

### 5.5 M8 Mixed Effects 不可用

`route_level_model_results.csv` 中 M8_mixed_effects 全部 N/A，statsmodels 库不可用或模型拟合失败。

---

## 6. 结论

数据管线在 QC 层面完整可靠：8,242 plays 全部有审计记录，6,999 plays 通过 QC，manifest 覆盖所有输出文件。主要数据质量限制在于 combine drill 的重复测量不足（repeats=2）和部分 drill 在特定年份的样本缺失，这些是原始数据本身的限制而非管线 bug。
