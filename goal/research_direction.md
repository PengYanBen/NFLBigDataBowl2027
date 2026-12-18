# NFL Big Data Bowl 2027 — Phase 2 独立验收整改任务

## 一、项目背景与最终目标

GitHub 仓库：

https://github.com/PengYanBen/NFLBigDataBowl2027

当前整改基准分支：

`phase2`

当前基准 Commit：

`e23757fdc96775dc191e45068fe2afe8e468b8a9`

研究主题：

**Beyond the 40-Yard Dash: Movement Signatures Behind TE Route Separation**

本项目的核心目标不是单纯生成图表，也不是为了得到一个漂亮的 R²，而是严谨地回答以下问题：

1. Combine 训练中的运动特征，是否能够在 NFL 比赛中找到对应的路线运动特征？
2. 哪些 Combine drill 与 NFL route 之间存在可靠的运动学关联？
3. 这些运动特征能否解释或预测 TE 在 NFL 比赛中的 route separation？
4. 相比传统 Combine 指标，传感器追踪数据是否真正提供了额外信息？
5. 如果无法预测 separation，究竟是数据不足、特征无效、研究设计不合理，还是 separation 本身受到防守、战术等因素影响？
6. 最终能否形成一个具有统计依据、可解释、可复现的 TE 运动能力评价框架？

**重要原则：不能为了得到正面结论而修改指标、降低门槛或美化结果。负 R²、无显著增量价值、无法构建 TERI 都是允许的真实研究结果。**

---

## 二、执行要求

1. 先完整阅读当前 `phase2` 分支，不要只看 README 或提交报告。
2. 检查全部 Python、JavaScript、Notebook、Markdown、CSV、PNG 文件。
3. 以 GitHub 实际文件和代码为准，不以之前的 Agent 交付总结为准。
4. 建立独立整改分支：

   `phase2-audit-fixes`

5. 不允许修改 `main`。
6. 不允许 force push。
7. 不允许删除历史提交。
8. 不允许覆盖或丢弃原有研究结果。
9. 不允许编造实验结果、模型指标、样本数量或 Kaggle 运行状态。
10. 每个问题必须先确认原因，再修改代码，并提供修改前后的验证证据。
11. 如果 Kaggle 数据集或运行环境无法访问，必须明确报告，不允许伪造运行成功。
12. 先完成代码、数据和实验整改，再考虑更新 Kaggle Writeup。

---

# 三、必须解决的问题

## P0-01：Phase 2 数据产物没有完整提交

### 已发现问题

当前 GitHub 文件树中：

- 5 个 CSV 位于 `audit_outputs/`。
- 8 个 PNG 位于 `outputs/figures/`。
- 3 个 Notebook。
- Phase 2 建模脚本存在。

但以下代码生成的核心数据结果没有出现在 GitHub 文件树中：

- combine_te_features.csv
- player_combine_features.csv
- nfl_te_route_features.csv
- drill_route_mapping.csv
- icc_reliability.csv
- player_level_features.csv
- model_comparison.csv
- incremental_value.csv
- teri_condition_check.csv
- model_predictions.csv

之前的交付总结称有 10 个 CSV，但当前仓库只能确认 5 个 CSV，存在交付不一致。

### 解决方案

1. 检查 `src/phase2_feature_engineering.py` 中全部 CSV 输出。
2. 建立完整的产物清单。
3. 明确每个产物的生成步骤、字段定义、行数和文件路径。
4. 将可公开、符合比赛数据使用规则的研究结果保存到：

   `outputs/tables/`

5. 每个 CSV 必须生成 SHA256。
6. 建立 `outputs/manifest.json`，记录：
   - 文件名
   - 文件类型
   - 文件大小
   - SHA256
   - 生成时间
   - 数据来源
   - 对应代码版本
   - 行数和列数
7. 对比赛原始数据和衍生数据的公开许可进行检查，不允许未经许可公开原始追踪数据或受限制的数据副本。
8. 更新 README 和交付清单，实际文件数量必须与 Git 文件树一致。

---

## P0-02：NFL 路线追踪窗口存在不一致问题

### 已发现问题

当前代码：

```python
if pf_t is not None:
    route_track = route_track[
        route_track.time_dt <= pf_dt
    ]
```

如果没有找到 `pass_forward`，代码会保留 `ball_snap` 后的剩余追踪帧。

这可能导致不同 play 使用不同观察窗口。

### 解决方案

重构 NFL 路线提取逻辑：

1. 每个 play 必须明确验证：
   - 是否存在 ball_snap
   - 是否存在 pass_forward
   - 事件时间顺序是否正确
   - 时间戳是否重复
   - 是否存在异常时间间隔
   - 是否达到最小帧数
2. 缺少关键事件的 play 必须标记为 invalid。
3. 不允许将缺失 pass_forward 的 play 自动扩展到 play 结束。
4. 保留过滤原因和排除统计。
5. 输出：
   - 原始 TE play 数
   - 有 ball_snap 的数量
   - 有 pass_forward 的数量
   - 两者均有效的数量
   - 进入特征工程的数量
   - 最终有效 separation 数量
6. 所有进入主分析的路线必须使用统一的时间窗口定义。
7. 增加单元测试，覆盖：
   - 正常事件顺序
   - 缺少 ball_snap
   - 缺少 pass_forward
   - 时间戳倒序
   - 重复时间戳
   - 追踪帧不足
   - 事件时间超出追踪范围

---

## P0-03：方向角处理存在周期变量错误

### 已发现问题

当前代码直接对 0–360 度方向角进行 Savitzky-Golay 平滑。

方向角是周期变量，359° 到 1° 实际只变化 2°，不能直接按普通连续数值平滑。

### 解决方案

修改 `compute_kinematic_features()`：

1. 优先使用 x/y 坐标计算运动方向。
2. 如果使用原始 `dir`：
   - 转换为 sin/cos 分量；
   - 分别进行平滑；
   - 重新计算角度。
3. 使用 circular difference 计算角度变化。
4. 检查方向角缺失值和异常值。
5. 明确 max_dir_change 的定义、单位和采样间隔。
6. 增加边界测试：
   - 359° → 1°
   - 1° → 359°
   - 180° → 0°
   - 连续小角度变化
   - 大幅真实转向
7. 对旧版本和新版本特征分布进行比较，判断历史 Strong Match 是否受到影响。

---

## P0-04：重新设计 separation 预测目标

### 已发现问题

当前代码使用：

```python
sep_stats = nfl_features.groupby('nfl_id').agg(
    sep_mean=('separation','mean'),
    sep_median=('separation','median'),
    sep_std=('separation','std'),
)
```

然后用球员总体平均 separation 进行预测。

问题：

不同 TE 的路线类型构成可能不同。FLAT、CORNER、GO、IN 等路线本身的 separation 分布不同。

直接使用总体均值，无法区分：

- 球员本身的运动能力；
- 球员跑了什么路线；
- 防守方给了多少 cushion；
- 防守类型；
- 球员所在赛季；
- 战术和比赛环境。

当前代码虽然保存了 cushion、coverage、coverage_type、target，但模型没有真正使用这些变量。

### 解决方案

重新构建两套研究模型。

#### 模型 A：路线级 separation 模型

以单次 play 为分析单位。

目标变量：

`separation_at_pass_forward`

主要自变量：

- Combine drill 运动特征
- 传统 Combine 指标
- route_ran
- cushion
- team_coverage_man_zone
- team_coverage_type
- season
- draft_year

根据数据可用性明确处理缺失变量，不允许静默丢弃。

考虑以下模型：

1. Baseline：总体均值模型。
2. Route Baseline：按路线类型计算均值。
3. Traditional Combine Model。
4. Skill Drill Model。
5. Combined Model。
6. Mixed Effects Model。

混合效应模型优先评估：

`separation ~ combine_features + route + cushion + coverage + season + (1 | player)`

根据数据结构判断是否还需要其他随机效应。

注意：Combine 特征属于球员级别，不能因为同一球员有很多 play，就把这些 play 当成独立球员样本。

#### 模型 B：球员级 separation 模型

保留现有球员级分析作为辅助研究。

但是必须：

1. 报告每位球员的有效路线数。
2. 报告各路线构成。
3. 执行最小有效样本数门槛。
4. 提供按路线标准化后的辅助结果。
5. 明确该模型不能代替路线级分析。

---

## P0-05：样本数量和特征维度不匹配

### 已发现问题

当前模型使用约 90 个 skill drill 特征，而有效 TE 样本只有几十人。

同时，代码没有明确执行之前可行性报告建议的最低 30 次有效路线观察门槛。

### 解决方案

1. 先统计每位 TE 的有效 play、有效 route、有效 separation 数量。
2. 设置主要分析门槛：
   - 至少 30 次有效路线观察。
3. 同时进行敏感性分析：
   - 不设门槛；
   - ≥30；
   - ≥50；
   - ≥100。
4. 报告每种门槛下剩余球员数。
5. 控制特征数量，避免在小样本下使用过多自由参数。
6. 研究以下降维和正则化方案：
   - 预先定义的运动特征组合；
   - 相关性筛选；
   - PCA；
   - Ridge；
   - Elastic Net。
7. 所有特征选择和超参数调节必须在训练折内完成。
8. 不允许先使用全部数据筛选特征，再进行交叉验证。

---

## P0-06：Leave-One-Player-Out CV 必须进一步完善

### 已发现问题

当前使用 LOPO-CV 是正确方向，但仍需要确保：

- 特征选择没有泄漏；
- 缺失值处理没有泄漏；
- 标准化没有泄漏；
- 超参数选择没有泄漏；
- 各模型使用完全相同的测试球员；
- 预测结果没有默认零值混入。

### 解决方案

1. 重构为 sklearn Pipeline 或等效的严格训练折处理流程。
2. 每个测试折必须独立完成：
   - 缺失值填补；
   - 特征筛选；
   - 标准化；
   - 超参数选择；
   - 模型训练。
3. 保存每个测试球员的预测结果。
4. 明确记录实际预测成功的球员。
5. 如果某个折失败，不能用零值填补预测结果。
6. 检查所有模型的测试 ID 是否一致。
7. 报告：
   - R²
   - MAE
   - RMSE
   - Baseline MAE
   - Baseline RMSE
   - 每个球员的预测误差
   - 预测误差分布
   - 置信区间
8. 增加不同正则化参数的训练折内搜索。
9. 不允许根据测试结果挑选最佳模型后，再把同一测试结果当作无偏性能估计。

---

## P1-01：Drill-to-Route Strong Match 需要重新验证

### 已发现问题

目前 Strong Match 使用两组总体中位数之间的相似度和固定阈值。

它只能作为探索性几何相似性判断，不能直接称为经过统计验证的运动签名迁移。

### 解决方案

1. 保留原始映射算法，作为旧版本基准。
2. 建立同一球员的 Combine 与 NFL 路线配对数据。
3. 仅对两端都存在有效数据的球员进行配对分析。
4. 比较：
   - peak_speed
   - initial_acceleration
   - deceleration
   - reacceleration
   - path_efficiency
   - directional change
   - duration
5. 对不同特征进行合理标准化。
6. 计算 Bootstrap 置信区间。
7. 报告每种映射的球员数、事件数、路线数。
8. 对小样本路线设置警告。
9. 重新评估四组 Strong Match：
   - CORNER
   - IN
   - FLAT
   - GO
10. 如果证据不足，应将 Strong Match 降级为 exploratory match，不得保留未经验证的强结论。

---

## P1-02：ICC 计算方法需要重新审查

### 已发现问题

当前 ICC 代码使用重复次数中位数作为统一 k。

实际重复次数不平衡时，可能导致 ICC 估计偏差。

### 解决方案

1. 明确需要计算的 ICC 类型。
2. 检查每个球员的重复次数。
3. 使用适合不平衡重复测量的方差分量模型。
4. 报告 ICC 置信区间。
5. 报告有效球员数和重复测量次数。
6. 不允许只根据 ICC 点估计值判断特征可靠。
7. 对 GAUNTLET_DRILL、WHEEL_ROUTE_LEFT 等结果重新计算。
8. 与旧版 ICC 结果对照。

---

## P1-03：年度稳定性不能使用 p >= 0.05 直接证明

### 已发现问题

当前 TERI 的 c3 条件使用 Kruskal-Wallis 检验，并将 p >= 0.05 当作稳定证据。

未发现显著差异不等于证明不同年份等效。

### 解决方案

1. 预先定义实际可接受的差异范围。
2. 报告不同 draft_year 的特征分布。
3. 采用等效性检验或适合研究目标的差异界限分析。
4. 报告置信区间。
5. 进行小样本敏感性分析。
6. 重新定义 TERI c3 的判定条件。

---

## P1-04：TERI 必须重新审查构建条件

TERI 当前没有构建，这是可以接受的研究结论。

但是构建条件必须具有统计依据。

需要重新检查：

- c1：ICC 可靠性；
- c2：Drill-to-Route 映射；
- c3：年度稳定性；
- c4：预测性能；
- c5：增量价值；
- c6：有效样本量。

解决方案：

1. 不允许为了通过条件而修改阈值。
2. 每项条件必须记录计算方法、样本数、指标和证据。
3. 未满足条件时必须停止 TERI 构建。
4. 如果预测性能不合格，不能用全样本拟合得到的训练内预测代替有效预测能力。
5. 如果未来条件满足，也必须使用严格的样本外预测结果来构建 TERI。
6. TERI 必须区分训练内评分与真正的 out-of-sample 评价。

---

## P1-05：Writeup 研究结论与实际代码必须一致

### 已发现问题

当前 `reports/writeup_draft.md` 中出现：

- 8,004 route observations；
- 32 TE players；
- 4 Strong Matches；
- 11 个 ICC 可靠特征；
- 所有模型负 R²。

但是审计报告显示 7,224 条 separation 观察、33 名 TE 有 Combine + NFL REG 数据。

代码中也没有明确执行最低 30 次有效路线观察过滤。

### 解决方案

重新生成 Writeup 数字。

必须逐项核对：

1. 原始 TE 样本数。
2. Combine 与 NFL 数据匹配人数。
3. 有效 NFL route 数。
4. 有效 separation 数。
5. 每个路线的样本数。
6. 每个模型的实际训练球员数。
7. 每个模型的 R²、MAE、RMSE。
8. 增量价值和显著性检验。
9. ICC 结果及其置信区间。
10. TERI 每个条件的最终状态。

特别注意：

- 不能把传统 Combine 整体模型的表现归因于 40-yard dash 或 3-cone 中某一个指标。
- 没有单独进行特征消融实验，就不能声称某个单独指标更有预测价值。
- 不能把几何相似性等同于 separation 预测能力。
- 不能把没有显著差异等同于年度稳定。
- 不能把模型负 R² 描述成成功的预测结果。

---

## P1-06：Notebook 必须真正包含完整研究流程

### 已发现问题

当前两个 Phase 2 Notebook 都只有 15 个单元格，且没有执行输出。

内容止于特征工程，缺少模型评估和 TERI 完整流程。

### 解决方案

重新组织 Notebook：

1. 环境和依赖。
2. 数据读取。
3. 数据质量检查。
4. TE 样本筛选。
5. Combine 特征工程。
6. NFL 路线特征工程。
7. Drill-to-Route Mapping。
8. ICC 可靠性。
9. 年度稳定性。
10. 球员级和路线级建模数据。
11. Baseline 模型。
12. Traditional Combine 模型。
13. Skill Drill 模型。
14. Combined 模型。
15. Mixed Effects 模型。
16. LOPO-CV。
17. Incremental Value。
18. TERI 条件判定。
19. 可视化。
20. 最终结论和局限性。

Notebook 必须能够从头运行。

要求：

- 不能依赖之前隐藏的 Notebook 状态。
- 不允许使用缺失的临时变量。
- 不允许依赖本地开发机器的绝对路径。
- 不允许把模型计算结果硬编码进 Notebook。
- 输出关键表格和图表。
- 保存运行环境、依赖版本和数据文件清单。
- 执行后保留真实执行输出。

如果 Kaggle 环境不能执行，必须提供本地等效验证，并明确注明没有经过 Kaggle 环境实测。

---

## P1-07：8 张图表必须重新验证

逐张检查：

1. fig1_drill_route_mapping.png
2. fig2_icc_reliability.png
3. fig3_model_comparison.png
4. fig4_incremental_value.png
5. fig5_teri_conditions.png
6. fig6_feature_distributions.png
7. fig7_separation_vs_features.png
8. fig8_route_distribution.png

要求：

- 图表数据必须来自本次重新运行的 CSV。
- 不能使用硬编码旧结果。
- 图表标题和图例必须与实际统计方法一致。
- 负 R² 必须正确显示。
- 小样本必须标注。
- 未构建 TERI 时，图表不能暗示 TERI 已经存在。
- 每张图表提供对应数据来源。
- 重新运行后保存新版 PNG。

---

## P1-08：检查 GitHub 与 Kaggle 提交的一致性

### 解决方案

1. 检查 GitHub 代码版本。
2. 检查 Kaggle Notebook 实际公开版本。
3. 核对 Notebook 中的代码是否对应当前 Commit。
4. 核对 Writeup 中的数字是否对应最终运行结果。
5. 核对 Card Image 是否使用当前最终图表。
6. 检查 Project Links 是否有效。
7. 检查 Open Track 是否正确。
8. 不允许仅根据本地截图或 Agent 自述宣称 Kaggle 提交成功。
9. 如果无法访问 Kaggle 实际页面，明确列出未核实项。

---

# 四、推荐优化后的研究架构

不要继续将所有研究压缩成一个球员总体平均 separation 模型。

建议建立三个相互独立但能相互验证的研究层次。

## Layer 1：运动学特征可信度

目标：确认 Combine 特征本身是否可靠。

内容：

- 特征提取；
- 轨迹平滑；
- 方向变化；
- 加速和减速；
- 运动路径效率；
- ICC；
- 年度稳定性；
- 重复测试一致性。

## Layer 2：Combine Drill → NFL Route 运动签名迁移

目标：确认 Combine drill 与 NFL 实际路线之间是否存在运动学关联。

内容：

- 路线配对；
- 同一球员配对；
- 路线形态；
- 速度曲线；
- 加速和减速；
- 转向和再加速；
- 统计相似性；
- Bootstrap 置信区间。

## Layer 3：NFL Route Separation 解释与预测

目标：确定这些运动特征是否能够解释或预测实际 separation。

内容：

- Play-level separation；
- Route 类型；
- Cushion；
- Coverage；
- Season；
- 球员随机效应；
- Traditional baseline；
- Skill Drill model；
- Combined model；
- 样本外验证；
- Incremental value；
- 特征消融。

最终必须区分：

- 运动学关联成立；
- 运动特征具有解释价值；
- 运动特征具有预测价值；
- 运动特征具有超越传统指标的增量价值。

这四种结论不能混为一谈。

---

# 五、最终交付物

整改完成后，至少需要提交：

```text
outputs/
├── tables/
│   ├── combine_te_features.csv
│   ├── player_combine_features.csv
│   ├── nfl_te_route_features.csv
│   ├── drill_route_mapping.csv
│   ├── icc_reliability.csv
│   ├── player_level_features.csv
│   ├── route_level_model_results.csv
│   ├── player_level_model_results.csv
│   ├── model_comparison.csv
│   ├── incremental_value.csv
│   ├── model_predictions.csv
│   └── teri_condition_check.csv
├── figures/
│   ├── fig1_drill_route_mapping.png
│   ├── fig2_icc_reliability.png
│   ├── fig3_model_comparison.png
│   ├── fig4_incremental_value.png
│   ├── fig5_teri_conditions.png
│   ├── fig6_feature_distributions.png
│   ├── fig7_separation_vs_features.png
│   └── fig8_route_distribution.png
└── manifest.json

reports/
├── INDEPENDENT_AUDIT_REPORT.md
├── PHASE2_RESEARCH_RESULTS.md
├── DATA_QUALITY_REPORT.md
├── MODEL_VALIDATION_REPORT.md
├── REPRODUCIBILITY_REPORT.md
└── writeup_draft.md

notebooks/
├── phase2_feature_engineering.ipynb
└── phase2_model_validation.ipynb
```

实际文件可以根据仓库现有结构调整，但不能遗漏关键研究产物。

---

# 六、最终验收标准

只有全部满足以下条件，才可以宣布整改完成。

| 验收项 | 通过标准 |
|---|---|
| Git 状态 | 分支、Commit、工作树状态清楚 |
| 数据完整性 | 所有核心产物存在且有校验信息 |
| 路线窗口 | 所有主分析路线使用统一窗口 |
| 方向角 | 周期角度处理正确且有边界测试 |
| 特征工程 | 关键特征有明确数学定义 |
| ICC | 计算方法合理并有置信区间 |
| 年度稳定性 | 使用有统计依据的方法 |
| 模型目标 | 路线级与球员级分析明确分离 |
| 防守控制 | route、cushion、coverage 等因素得到合理处理 |
| 样本门槛 | 最低样本数实际执行并报告 |
| CV | 无数据泄漏，所有预测均可追溯 |
| Baseline | 至少包含均值和路线均值基线 |
| 模型对比 | A/B/C 使用相同测试球员 |
| 增量价值 | 有正确的配对比较和统计解释 |
| TERI | 不满足条件时不构建 |
| Notebook | 从头运行成功且输出完整 |
| PNG | 全部由真实结果重新生成 |
| Writeup | 每个数字均能追溯到 CSV 或 Notebook |
| Kaggle | 明确区分已核实与未核实状态 |

---

# 七、执行完成后必须提交的报告

请生成完整交付报告，必须包括：

1. 本次发现的全部问题。
2. 每个问题的严重等级。
3. 每个问题的根本原因。
4. 修改了哪些文件。
5. 每个文件具体修改内容。
6. 修改前后对比。
7. 新增测试数量。
8. 全部测试结果。
9. Notebook 实际执行情况。
10. 数据产物数量和 SHA256。
11. 每个模型的实际 R²、MAE、RMSE。
12. Baseline 对比。
13. 每个模型使用的真实球员数量。
14. 负 R² 的解释。
15. Drill-to-Route 重新验证结果。
16. ICC 和年度稳定性重新计算结果。
17. TERI 是否构建及具体原因。
18. Writeup 是否需要修改。
19. Kaggle 实际提交是否核实。
20. GitHub 分支、Commit SHA、推送状态。

如果任何指标无法重新计算，必须明确标注：

`NOT VERIFIED`

不能用之前的报告数字替代本次运行结果。

**最终原则：这次整改的目的不是让研究报告看起来更漂亮，而是让整个研究真正经得起独立代码审查、数据审查和统计方法审查。**