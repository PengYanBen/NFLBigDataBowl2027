# Reproducibility Report — Phase 2 Round 2

## 目的

评估 Phase 2 第二轮整改输出的可复现性，涵盖 manifest 完整性、参数记录、代码版本和随机性控制。

---

## 1. Manifest 完整性

**数据来源**: `outputs/manifest.json`

### 1.1 文件覆盖

| 类型 | 文件数 | SHA256 覆盖 | n_rows/n_cols 覆盖 |
|------|--------|-------------|---------------------|
| CSV | 14 | 14/14 | 14/14 |
| PNG | 8 | 8/8 | N/A |
| Code | 2 | 2/2 | N/A |

所有 24 个输出文件均有 SHA256 哈希，14 个 CSV 文件均记录行数和列数。

### 1.2 关键 CSV 行数验证

| 文件 | manifest n_rows | 实际验证 |
|------|----------------|----------|
| combine_te_features.csv | 427 | ✓ |
| data_quality_audit.csv | 8242 | ✓ |
| drill_route_mapping.csv | 9 | ✓ |
| icc_reliability.csv | 100 | ✓ |
| incremental_value.csv | 8 | ✓ |
| model_comparison.csv | 12 | ✓ |
| model_predictions.csv | 0 | ✓ |
| nfl_te_route_features.csv | 6999 | ✓ |
| player_combine_features.csv | 41 | ✓ |
| player_level_features.csv | 42 | ✓ |
| route_level_model_results.csv | 8 | ✓ |
| route_level_predictions.csv | 6527 | ✓ |
| teri_condition_check.csv | 6 | ✓ |
| year_stability.csv | 36 | ✓ |

---

## 2. 参数记录

manifest.json 记录了关键分析参数：

| 参数 | 值 | 用途 |
|------|-----|------|
| min_frames | 5 | 最小帧数阈值 |
| min_route_threshold | 30 | 球员纳入 LOPO-CV 的最小 route 数 |
| low_speed_threshold | 0.5 | 方向角计算的低速过滤阈值 |
| abnormal_dt_threshold | 2.0 | 异常帧间隔阈值 |
| n_bootstrap | 1000 | Bootstrap CI 的迭代次数 |
| equivalence_bound_pct | 0.1 | TOST 等效检验边界（10%） |

---

## 3. 代码版本

| 字段 | 值 |
|------|-----|
| script_version | phase2-audit-fixes-round2 |
| git_commit | unknown |
| generated_at | 2026-12-18T20:40:23.584010 |
| data_source | /kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/ |

**残留问题**: `git_commit` 为 "unknown"，无法精确追溯代码版本。但 `script_version` 标明了整改轮次。

### 3.1 代码文件 SHA256

| 文件 | SHA256 |
|------|--------|
| __notebook__.ipynb | 718d1b7edb9f9f6fe1bb94c2a124b71b3684440e0d20c710fdc28ae7449e8ba1 |
| phase2_feature_engineering.py | f33bdfbdf2a7bd6453f2a42f24ee16f99b54aea5353128c25f5e8a91b9a416d3 |

---

## 4. 随机性控制

- **Bootstrap**: n_bootstrap=1000，manifest 记录了迭代次数。Bootstrap CI 的可复现性取决于随机种子是否固定——manifest 未记录 random_seed，这是一个可复现性风险。
- **CV 分割**: Route-level grouped CV 按 player 分组，分割策略确定性强。但 fold 内特征选择（B_skill_reduced）可能涉及随机性。
- **TOST 等效检验**: 基于 CI 的确定性检验，无随机性。

---

## 5. 数据源可追溯性

- `data_source`: `/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/` — Kaggle 竞赛数据路径
- 输入数据为 Kaggle Notebook v4 的输出文件，已下载到本地

---

## 6. 复现步骤

1. 获取 NFL Big Data Bowl 2027 竞赛数据（Kaggle）
2. 运行 `phase2_feature_engineering.py`（SHA256: f33bdf...），使用 manifest 中记录的参数
3. 输出文件应与 `outputs/` 目录中的文件 SHA256 一致
4. 关键验证点：
   - `nfl_te_route_features.csv` 应有 6,999 行
   - `route_level_model_results.csv` 中 M4 R² 应为 0.222
   - `teri_condition_check.csv` 应显示 2/6 MET
   - `data_quality_audit.csv` 应有 8,242 行

---

## 7. 可复现性风险

| 风险 | 影响 | 严重程度 |
|------|------|----------|
| git_commit = "unknown" | 无法精确追溯代码版本 | 中 |
| random_seed 未记录 | Bootstrap CI 可能不可精确复现 | 中 |
| statsmodels 不可用 | M8_mixed_effects 无法复现 | 低（已标记 N/A） |
| Kaggle 环境差异 | 库版本差异可能影响结果 | 低 |

---

## 8. 结论

输出文件的可复现性基本良好：manifest 覆盖完整，参数记录充分，SHA256 哈希可验证文件完整性。主要风险在于 git_commit 缺失和 random_seed 未记录，建议在最终提交时补充。
