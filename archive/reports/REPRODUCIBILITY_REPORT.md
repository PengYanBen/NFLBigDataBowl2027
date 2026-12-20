# Reproducibility Report — Phase 2 Round 2 Hotfix

## 目的

评估 Phase 2 Hotfix 输出的可复现性，涵盖 manifest 完整性、参数记录、代码版本和随机性控制。

---

## 1. Manifest 完整性

**数据来源**: Kaggle Notebook v4 `manifest.json`

### 1.1 文件覆盖

| 类型 | 文件数 | SHA256 覆盖 | n_rows/n_cols 覆盖 |
|------|--------|-------------|---------------------|
| CSV | 14 | 14/14 | 14/14 |
| PNG | 8 | 8/8 | N/A |

所有 22 个输出文件均有 SHA256 哈希，14 个 CSV 文件均记录行数和列数。

### 1.2 关键 CSV 行数验证

| 文件 | manifest n_rows | 实际验证 |
|------|----------------|----------|
| combine_te_features.csv | 427 | ✓ |
| data_quality_audit.csv | 8242 | ✓ |
| drill_route_mapping.csv | 9 | ✓ |
| icc_reliability.csv | 100 | ✓ |
| incremental_value.csv | 8 | ✓ |
| model_comparison.csv | 12 | ✓ |
| model_predictions.csv | 23 | ✓ (修复前为 0) |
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
| **random_seed** | **42** | **随机种子（新增）** |
| **hotfix_version** | **phase2-audit-fixes-round2-hotfix** | **Hotfix 版本标识（新增）** |

---

## 3. 代码版本

| 字段 | 值 |
|------|-----|
| script_version | phase2-audit-fixes-round2 |
| git_commit | unknown (Kaggle 环境限制) |
| hotfix_version | phase2-audit-fixes-round2-hotfix |
| random_seed | 42 |
| generated_at | 2026-12-19T06:48:31.032963 |
| data_source | /kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/ |

**残留问题**: `git_commit` 为 "unknown"，因为 Kaggle 环境中 git 不可用。但 `hotfix_version` 标明了整改分支，`random_seed` 确保可复现。

### 3.1 GitHub 版本追溯

| Commit | SHA | 内容 |
|--------|-----|------|
| 初始 hotfix | 86aca00 | P0-01/P0-02/P1-01/P1-02/P1-03/P1-04 全部修复 |
| NumPy bug 修复 | 083428d | m1_m2_lopo_cv 中布尔索引 bug 修复 |

---

## 4. 随机性控制

- **随机种子**: `np.random.seed(42)` 已设置，manifest 记录 `random_seed: 42`
- **Bootstrap**: n_bootstrap=1000，随机种子固定，CI 可精确复现
- **CV 分割**: Route-level grouped CV 按 player 分组，分割策略确定性强
- **TOST 等效检验**: 基于 CI 的确定性检验，无随机性

---

## 5. 数据源可追溯性

- `data_source`: `/kaggle/input/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/` — Kaggle 竞赛数据路径
- 代码从 GitHub `phase2-audit-fixes-round2-hotfix` 分支拉取

---

## 6. 复现步骤

1. 获取 NFL Big Data Bowl 2027 竞赛数据（Kaggle）
2. Clone `phase2-audit-fixes-round2-hotfix` 分支：`git clone --branch phase2-audit-fixes-round2-hotfix https://github.com/PengYanBen/NFLBigDataBowl2027.git`
3. 运行 `src/phase2_feature_engineering.py`，使用 manifest 中记录的参数（random_seed=42）
4. 输出文件应与 Kaggle Notebook v4 输出的 SHA256 一致
5. 关键验证点：
   - `nfl_te_route_features.csv` 应有 6,999 行
   - `route_level_model_results.csv` 中 M2 R² 应为 0.1351（不再是 NaN）
   - `model_predictions.csv` 应有 23 行（不再是 0 行）
   - `teri_condition_check.csv` 应显示 4/6 MET（c1, c2, c4, c6）
   - `data_quality_audit.csv` 应有 8,242 行
   - ICC: 8 features with ICC > 0.5 AND CI not crossing 0

---

## 7. 可复现性风险

| 风险 | 影响 | 严重程度 |
|------|------|----------|
| git_commit = "unknown" | 无法在 manifest 中精确追溯 commit hash | 低（hotfix_version 已记录，GitHub 分支可追溯） |
| Kaggle 环境差异 | 库版本差异可能影响结果 | 低 |
| statsmodels 不可用 | M8_mixed_effects 无法复现 | 低（已标记 N/A） |

**注意**: `random_seed = 42` 已解决上轮的可复现性风险，Bootstrap CI 现在可精确复现。

---

## 8. 结论

输出文件的可复现性良好：
- Manifest 覆盖完整（22/22 文件有 SHA256）
- 参数记录充分（含 random_seed=42）
- 代码版本可通过 GitHub 分支 + hotfix_version 追溯
- 随机种子固定，Bootstrap CI 可精确复现
- 关键验证点明确（M2 R²=0.1351, 23 player predictions, 4/6 TERI MET）
