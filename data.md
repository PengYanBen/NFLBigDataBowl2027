# NFL Big Data Bowl 2027 数据集说明

> **比赛主题**：探索 Combine 传感器追踪数据与 NFL 常规赛场表现之间的非显而易见的关联

## 数据集总览

| 属性 | 值 |
|------|-----|
| 球员数量 | 510 名新秀球员（2023–2025 年选秀或签约） |
| 文件数量 | 9 个 CSV 文件 |
| 总大小 | ~2.2 GiB（页面显示 2.31 GB） |
| 数据类型 | CSV |
| 许可证 | Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) |
| 总列数 | 158 列 |

数据集包含高频光学追踪数据、标准化体能测试结果以及多赛季 NFL 比赛表现指标，将选秀前的身体特征直接与常规赛场上表现关联起来。

---

## 文件 1：`players.csv`（47.3 kB）

包含 510 名新秀球员的人口统计、大学和选秀元数据。

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `nfl_id` | int64 | `55867` | 每个 NFL 球员的唯一标识符，所有追踪和表现表的主键 |
| `display_name` | str | `Will Anderson` | 球员在 NFL 注册的全名 |
| `draft_year` | int64 | `2023` | 球员参加 NFL 选秀的年份（`2023`、`2024` 或 `2025`） |
| `nfl_position` | str | `DE` | NFL 官方阵容位置（如 `WR`、`CB`、`T`、`G`、`C`、`DT`、`DE`、`OLB`、`TE`、`SS`、`FS`、`NT`、`DB`、`ILB`、`MLB`、`RB`、`FB`） |
| `birth_date` | str | `2001-09-02` | 球员出生日期，格式为 `YYYY-MM-DD` |
| `college_name` | str | `Alabama` | 球员参加选秀前就读的学院或大学 |
| `college_conference` | str | `Southeastern Conference` | 球员大学球队所属的 NCAA 运动联盟 |
| `draft_round` | int64 / null | `1` | 球员被选中的轮次（1–7），`null` 表示未选秀自由球员（UDFA） |
| `draft_pick_within_round` | int64 / null | `3` | 在特定选秀轮次中的选秀序号，`null` 表示 UDFA |
| `draft_overall_pick` | int64 / null | `3` | 整个选秀中的总选秀序号（1–259+），`null` 表示 UDFA |

---

## 文件 2：`combine_results.csv`（41.02 kB）

包含 NFL 选秀联合测试的官方人体测量数据、标准化体能测试成绩和 Next Gen Stats 选秀评分。

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `draft_year` | int64 | `2023` | 选秀联合测试年份（`2023`、`2024`、`2025`） |
| `nfl_id` | int64 | `56040` | 球员唯一标识符，关联 `players.csv` |
| `combine_position` | str | `TE` | 球员在联合测试中参加训练的位置组 |
| `combine_height` | float64 | `77.875` | 官方身高测量值，单位为英寸（如 `77.875` = 6'5.875"） |
| `combine_weight` | int64 | `245` | 官方体重测量值，单位为磅（lbs） |
| `hand_size` | float64 | `10.0` | 手掌跨度，从拇指尖到小指尖，单位为英寸 |
| `arm_length` | float64 | `32.25` | 臂长，从肩峰到中指尖，单位为英寸 |
| `wing_span` | float64 | `79.75` | 指尖到指尖的总臂展，单位为英寸 |
| `ten_yd_split` | float64 | `1.60` | 40 码冲刺中官方电子 10 码分段计时，单位为秒 |
| `forty` | float64 | `4.84` | 官方电子 40 码冲刺时间，单位为秒 |
| `vertical` | float64 | `38.5` | 原地垂直跳跃高度，单位为英寸 |
| `broad_jump` | float64 | `125.0` | 原地立定跳远距离，单位为英寸 |
| `three_cone` | float64 | `7.12` | 3-cone（L-drill）敏捷性测试时间，单位为秒（含 `null` 表示弃权） |
| `short_shuttle` | float64 | `4.25` | 20 码短穿梭（5-10-5）敏捷性测试时间，单位为秒（含 `null` 表示弃权） |
| `bench_reps` | float64 | `22.0` | 225 磅卧推完成次数（含 `null` 表示弃权） |
| `ngs_athleticism_score` | int64 | `60` | Next Gen Stats 综合运动能力评分（0–100 百分位量表） |
| `ngs_college_production_score` | float64 | `78.2` | Next Gen Stats 基于大学统计数据的大学产出评分 |
| `ngs_final_score` | float64 | `74.5` | Next Gen Stats 综合运动能力和大学产出的总体前景评分 |

---

## 文件 3：`combine_tracking.csv`（83.79 MB）

包含 10 Hz 高频光学传感器追踪数据，覆盖 6,310 次联合测试尝试，包括 40 码冲刺和位置特定敏捷性/路线训练。

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `draft_year` | int64 | `2025` | 联合测试年份（`2023`、`2024`、`2025`） |
| `event_id` | str | `2025030210...` | 唯一标识符，关联单次连续训练尝试中的所有追踪帧 |
| `nfl_id` | int64 / null | `58286` | 球员标识符，关联 `players.csv`；对于球，代表给定 `event_id` 中球员的 `nfl_id` |
| `entity_type` | str | `PLAYER` | 帧中追踪的实体类型：`PLAYER` 或 `BALL` |
| `time` | str | `2025-03-02T18:56:38.200` | 光学追踪帧的 ISO 8601 时间戳（每 0.10 秒采样一次） |
| `drill_type` | str | `SKILL_DRILLS_OL` | 训练大类（如 `FORTY_YARD_DASH`、`THREE_CONE_DRILL`、`SHORT_SHUTTLE`、`SKILL_DRILLS_WR`、`SKILL_DRILLS_DB`、`SKILL_DRILLS_OL`、`SKILL_DRILLS_DL`、`SKILL_DRILLS_TE`） |
| `drill_name` | str | `OL_PULL_DRILL_FOLD...` | 具体训练名称（如 `GAUNTLET_DRILL`、`RUN_THE_HOOP_DRILL`、`BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION`、`SLOT_STRIKE_ROUTE_LEFT`、`PASS_PRO_MIRROR_DRILL`） |
| `attempt` | int64 | `4` | 球员在给定训练中的尝试次数索引 |
| `x` | float64 | `87.09` | 球员沿球场长度方向的水平位置，单位为码（0–120） |
| `y` | float64 | `22.52` | 球员沿球场宽度方向的垂直位置，单位为码（0–53.33） |
| `s` | float64 | `0.28` | 球员瞬时速度，单位为码/秒（yd/s） |
| `a` | float64 | `0.11` | 球员瞬时加速度，单位为码/秒²（yds/sec²） |
| `dis` | float64 | `0.01` | 从上一追踪帧移动的距离，单位为码 |
| `dir` | float64 | `126.08` | 球员运动方向角度，单位为度（0–360） |

---

## 文件 4：`player_career_successes.csv`（13.8 kB）

包含 510 名球员在新秀赛季及后续赛季中累积的职业出场统计、snap 计数和荣誉。

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `nfl_id` | int64 | `55867` | 球员唯一标识符，关联 `players.csv` |
| `career_offensive_snaps` | int64 | `0` | 职业生涯累积进攻 snap 次数（含常规赛和季后赛） |
| `career_defensive_snaps` | int64 | `1884` | 职业生涯累积防守 snap 次数（含常规赛和季后赛） |
| `career_special_teams_snaps` | int64 | `92` | 职业生涯累积特勤组 snap 次数 |
| `career_games_active` | int64 | `51` | 球员进入活跃名单的常规赛总场次 |
| `career_games_started` | int64 | `44` | 球员首发出场的常规赛总场次 |
| `ap_all_pro_1st_team` | int64 | `1` | 职业生涯中获得 AP 第一阵容 All-Pro 评选的总次数 |
| `ap_all_pro_2nd_team` | int64 | `0` | 职业生涯中获得 AP 第二阵容 All-Pro 评选的总次数 |
| `pro_bowl_original_ballot` | int64 | `1` | 在原始投票中获得 Pro Bowl 评选的总次数（不含替补伤病替代） |

---

## 文件 5：`player_play.csv`（146.88 MB）

包含新秀球员群体在 2023、2024 和 2025 赛季中每 snap 的详细比赛 Next Gen Stats 和逐场指标（N=316,338 条球员-比赛记录）。

### A. 比赛上下文与标识符

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `game_id` | int64 | `2023091801` | 唯一 10 位比赛标识符，关联 `games.csv` |
| `play_id` | int64 | `56` | 比赛内的唯一 play 标识符 |
| `team_abbr` | str | `BAL` | 球员所在球队的 3 字母缩写 |
| `nfl_id` | int64 | `55976` | 球员唯一标识符，关联 `players.csv` |
| `lined_up_position` | str | `T` | 球员在该 play 中的列阵位置（如 `WR`、`CB`、`T`、`G`、`C`、`DE`、`DT`、`TE`、`FS`、`SS`、`OLB`） |
| `play_description` | str | `(15:00) P.Mahomes pass...` | 官方逐场文字描述 |
| `quarter` | int64 | `1` | 比赛节次（1、2、3、4，5 表示加时） |
| `down` | int64 | `1` | 当前档位（1、2、3、4） |
| `yards_to_go` | int64 | `10` | 达到首攻或达阵所需的码数 |
| `possession_team` | str | `CLE` | 进攻球队的 3 字母缩写 |
| `yardline_side` | str | `CLE` | 球所在场地一侧球队的 3 字母缩写 |
| `yardline_number` | int64 | `25` | 距最近球门线的码数（1 ≤ yardline ≤ 50） |
| `game_clock` | str | `15:00` | 该节剩余比赛时钟，格式为 `MM:SS` |
| `pre_snap_home_score` | int64 | `0` | snap 前主队得分 |
| `pre_snap_visitor_score` | int64 | `0` | snap 前客队得分 |
| `play_direction` | str | `left` | 进攻 play 推进方向（`left` 或 `right`） |

### B. 胜率与期望得分

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `pre_snap_home_team_win_probability` | float64 | `0.4237` | snap 前主队估计胜率 |
| `pre_snap_visitor_team_win_probability` | float64 | `0.5763` | snap 前客队估计胜率 |
| `home_team_win_probability_added` | float64 | `0.2210` | 该 play 产生的胜率变化 |
| `visitor_team_win_probility_added` | float64 | `-0.2210` | 该 play 产生的客队胜率变化 |
| `expected_points_added` | float64 | `-8.459` | 该 play 产生的净期望得分增加值（EPA） |
| `expected_points` | float64 | `1.459` | snap 前进攻驱动状态的期望得分值 |

### C. 阵型、战术与比赛结果

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `offense_formation` | str | `EMPTY` | 进攻 pre-snap 阵型（如 `SHOTGUN`、`SINGLEBACK`、`EMPTY`、`I_FORM`、`PISTOL`、`JUMBO`） |
| `receiver_alignment` | str | `3x2` | 外接手列阵分布（如 `3x1`、`2x2`、`3x2`、`1x1`、`4x1`） |
| `pass_result` | str | `IN` | 传球结果：`C`（完成）、`I`（未完成）、`S`（被擒杀）、`IN`（被拦截）、`R`（跑动） |
| `pass_length` | float64 | `5.0` | 传球越过 scrimmage 线的空中码数（负值表示向后传球） |
| `play_nullified_by_penalty` | str | `N` | `Y` 表示该 play 结果因犯规被取消，`N` 表示正常 |
| `penalty_yards` | float64 | `null` | 该 play 执行的犯规罚码总数 |
| `pre_penalty_yards_gained` | int64 | `0` | 犯规判定前的总推进码数 |
| `yards_gained` | int64 | `0` | 该 play 的官方净推进码数 |
| `team_coverage_man_zone` | str | `ZONE_COVERAGE` | 主要防守覆盖方案分类（`MAN_COVERAGE`、`ZONE_COVERAGE`） |
| `team_coverage_type` | str | `COVER_6_ZONE` | 具体防守覆盖阵型（如 `COVER_1`、`COVER_2`、`COVER_3`、`COVER_4`、`COVER_6_ZONE`、`COVER_0`、`PREVENT`） |
| `in_motion_at_ball_snap` | bool | `False` | `True` 表示球员在 snap 时处于 pre-snap 移动状态 |

### D. 接球手与持球者指标

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `target` | bool | `False` | `True` 表示该球员是传球的预定目标 |
| `rec_yards` | float64 | `14.0` | 该球员在该 play 中的接球码数 |
| `rush_yards` | float64 | `null` | 该球员在该 play 中的冲球码数 |
| `yards_after_catch` | float64 | `6.2` | 接球手接住球后获得的码数（YAC） |
| `fumble` | float64 | `0.0` | `1.0` 表示该球员在该 play 中掉球，`0.0` 表示未掉球 |
| `fumble_lost` | float64 | `0.0` | `1.0` 表示该球员的掉球被对方夺回 |
| `route_ran` | str | `SLANT` | 接球手跑的具体路线（如 `GO`、`OUT`、`SLANT`、`CROSS`、`POST`、`CORNER`、`HITCH`、`SCREEN`、`FLAT`、`WHEEL`） |
| `separation_at_pass_forward` | float64 | `2.84` | 球向前传出瞬间与最近防守者的距离，单位为码 |
| `cushion` | float64 | `6.15` | snap 前接球手与其主要覆盖防守者之间的距离，单位为码 |
| `expected_yards_after_catch` | float64 | `4.1` | Next Gen Stats 接球后期望码数模型在接球时的预测值 |

### E. 进攻线与传球保护指标

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `dropback_duration` | float64 | `1.835` | 从 snap 到传球出手、被擒杀或受压的时间，单位为秒 |
| `extended_sack_allowed` | float64 | `0.0` | 在超过 4.0 秒的延长 dropback 中允许的被擒杀次数 |
| `pass_rushers_encountered` | float64 | `1.0` | 进攻线球员在该 play 中面对的不同冲传者数量 |
| `peak_pressure_probability_allowed` | float64 | `0.1975` | 进攻线球员允许的最大估计受压概率 |
| `pressure_allowed` | bool | `False` | `True` 表示进攻线球员允许了受压（QB hurry、hit 或 sack） |
| `sack_allowed` | float64 | `0.0` | 归咎于进攻线球员的被擒杀次数（1.0 为单独，0.5 为共享） |
| `time_to_pressure_allowed` | float64 | `2.45` | 从 snap 到进攻线球员允许受压的时间，单位为秒 |

### F. 防守冲传与擒抱指标

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `blitzing` | bool | `False` | `True` 表示该防守者在突袭中冲传 |
| `player_get_off` | float64 | `0.742` | 从 ball snap 到防守冲传者向前越过 scrimmage 线的时间，单位为秒 |
| `sack` | float64 | `1.0` | `1.0` 表示该防守者在该 play 中记录了一次擒杀（`0.5` 为共享擒杀） |
| `tackle` | float64 | `1.0` | `1.0` 表示该防守者对持球者完成了一次单独擒抱 |
| `assist` | float64 | `0.0` | `1.0` 表示该防守者协助完成了一次擒抱 |
| `caused_forced_fumble` | float64 | `0.0` | `1.0` 表示该防守者在该 play 中制造了掉球 |
| `recovered_fumble` | float64 | `0.0` | `1.0` 表示该球员捡回了掉球 |
| `tackle_for_loss` | float64 | `1.0` | `1.0` 表示该擒抱在 scrimmage 线后方阻止了 play，造成负码数 |
| `time_to_pressure` | float64 | `2.18` | 从 snap 到该防守者对四分卫产生受压的时间 |
| `time_to_qb_hurry` | float64 | `2.80` | 从 snap 到该防守者迫使 QB hurry 的时间 |
| `coverage_assignment` | str | `MAN` | pre-snap 覆盖任务（如 `MAN`、`DEEP_THIRD`、`FLAT`、`HOOK_CURL`） |
| `coverage_assignment_at_snap` | str | `MAN` | snap 时根据 pre-snap 移动更新的覆盖责任 |
| `quick_pressure` | float64 | `null` | `1.0` 表示冲传者在 snap 后 2.50 秒内产生受压 |
| `unblocked_pressure` | float64 | `null` | `1.0` 表示冲传者通过该线球员的间隙在未被阻挡的情况下对 QB 产生受压 |

---

## 文件 6：`games.csv`（43.17 kB）

包含 2023、2024 和 2025 赛季所有 1,002 场 NFL 常规赛和季后赛的赛程、赛季和对阵元数据。

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `game_id` | int64 | `2023090700` | 唯一 10 位 NFL 比赛标识符（`YYYYMMDD##`），主键 |
| `game_key` | int64 | `59173` | 历史 NFL 比赛 key 标识符 |
| `season` | int64 | `2023` | NFL 赛季年份（`2023`、`2024`、`2025`） |
| `season_type` | str | `REG` | 赛季类型：`REG`（常规赛）或 `POST`（季后赛） |
| `week` | int64 | `1` | 赛季内的周次（第 1–18 周） |
| `home_team_abbr` | str | `KC` | 主队 3 字母缩写 |
| `visitor_team_abbr` | str | `DET` | 客队 3 字母缩写 |

---

## 文件 7、8、9：`game_tracking_2023.csv`、`game_tracking_2024.csv`、`game_tracking_2025.csv`

| 文件 | 大小 |
|------|------|
| `game_tracking_2023.csv` | 335.46 MB |
| `game_tracking_2024.csv` | 717.95 MB |
| `game_tracking_2025.csv` | 1.02 GB |

包含各赛季新秀球员群体所有比赛的 10 Hz 高频场内光学追踪帧数据。

| 列名 | 数据类型 | 示例值 | 描述 |
|------|----------|--------|------|
| `game_id` | int64 | `2024080952` | 比赛标识符，关联 `games.csv` |
| `play_id` | int64 | `3379` | play 标识符，关联 `player_play.csv` |
| `nfl_id` | int64 | `57367` | 球员标识符，关联 `players.csv`（追踪所有 510 名新秀球员） |
| `time` | str | `2024-08-10T01:30:31.800` | 场内光学追踪帧的 ISO 8601 时间戳（每 0.10 秒采样一次） |
| `x` | float64 | `87.09` | 球员沿球场长度方向的水平位置，单位为码（0–120） |
| `y` | float64 | `22.52` | 球员沿球场宽度方向的垂直位置，单位为码（0–53.33） |
| `s` | float64 | `0.28` | 球员瞬时速度，单位为码/秒（yd/s） |
| `a` | float64 | `0.11` | 球员瞬时加速度，单位为码/秒²（yds/sec²） |
| `dis` | float64 | `0.03` | 从上一追踪帧移动的距离，单位为码 |
| `o` | float64 | `98.51` | 球员身体朝向角度，单位为度（0–360） |
| `dir` | float64 | `126.08` | 球员运动方向角度，单位为度（0–360） |
| `event` | str / null | `pass_forward` | 比赛 play 里程碑事件标签（如 `ball_snap`、`pass_forward`、`pass_arrived`、`tackle`、`touchdown`、`first_contact`、`out_of_bounds`，或 `null` 表示常规帧） |

> **Figure 1**：数据集中包含场地坐标、方向和朝向的示意图说明。

---

## 数据文件关联关系

### 主键 / 外键关系图

```
players.csv (nfl_id) ──┬── combine_results.csv (nfl_id)
                        ├── combine_tracking.csv (nfl_id)
                        ├── player_career_successes.csv (nfl_id)
                        ├── player_play.csv (nfl_id)
                        └── game_tracking_*.csv (nfl_id)

games.csv (game_id) ──┬── player_play.csv (game_id)
                       └── game_tracking_*.csv (game_id)

player_play.csv (game_id + play_id) ── game_tracking_*.csv (game_id + play_id)

combine_tracking.csv (event_id) ── 内部关联同一训练尝试的所有追踪帧
```

### 关联字段汇总

| 关联字段 | 来源表（主键） | 关联表（外键） |
|----------|---------------|---------------|
| `nfl_id` | `players.csv` | `combine_results.csv`、`combine_tracking.csv`、`player_career_successes.csv`、`player_play.csv`、`game_tracking_*.csv` |
| `game_id` | `games.csv` | `player_play.csv`、`game_tracking_2023.csv`、`game_tracking_2024.csv`、`game_tracking_2025.csv` |
| `play_id` + `game_id` | `player_play.csv` | `game_tracking_2023.csv`、`game_tracking_2024.csv`、`game_tracking_2025.csv` |
| `event_id` | `combine_tracking.csv`（内部） | `combine_tracking.csv`（内部，关联同一训练尝试的追踪帧） |
| `draft_year` | `players.csv` | `combine_results.csv`、`combine_tracking.csv` |

---

## 其他重要说明

1. **球员范围**：数据集仅覆盖 2023–2025 年间被选秀或签约的 510 名新秀球员，不是所有 NFL 球员。
2. **赛季范围**：比赛数据覆盖 2023、2024 和 2025 三个 NFL 赛季。
3. **追踪数据采样频率**：所有光学追踪数据（联合测试和比赛）均为 10 Hz（每 0.10 秒采样一次）。
4. **联合测试训练类型**：包括 `FORTY_YARD_DASH`、`THREE_CONE_DRILL`、`SHORT_SHUTTLE` 以及各位置特定技能训练（`SKILL_DRILLS_WR`、`SKILL_DRILLS_DB`、`SKILL_DRILLS_OL`、`SKILL_DRILLS_DL`、`SKILL_DRILLS_TE`）。
5. **null 值含义**：部分体能测试列（`three_cone`、`short_shuttle`、`bench_reps`）中的 `null` 表示球员选择退出该训练项目；选秀相关列（`draft_round`、`draft_pick_within_round`、`draft_overall_pick`）中的 `null` 表示未选秀自由球员（UDFA）。
6. **比赛追踪数据分区**：按赛季分为三个独立文件，文件大小随赛季推进而增大（2025 赛季最大，达 1.02 GB）。
7. **许可证**：数据集采用 CC BY-NC 4.0（署名-非商业性使用 4.0 国际）许可证，允许非商业性使用和改编，但需注明来源。
8. **player_play.csv 规模**：包含 316,338 条球员-比赛记录，是分析比赛级别表现的核心文件。
9. **combine_tracking.csv 规模**：覆盖 6,310 次联合测试训练尝试。
10. **games.csv 规模**：覆盖 1,002 场 NFL 常规赛和季后赛。
