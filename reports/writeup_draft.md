# Beyond the 40-Yard Dash: Uncovering the Movement Signatures Behind NFL Tight End Route Separation

## Motivation

Traditional combine evaluations reduce athleticism to stopwatch numbers: 40-yard dash times, 3-cone drills, vertical jumps. Yet two tight ends with identical 40 times can produce vastly different route separation on Sundays. The 2027 NFL Big Data Bowl provides sensor tracking data from both combine drills and regular-season games, enabling us to ask: **do the micro-movements captured during combine drills contain information about route separation that traditional metrics miss?**

We focus on tight ends (TE) — a position where route running demands a unique blend of size, acceleration, and directional change. Our analysis extracts 10 kinematic features from raw sensor tracking frames, maps combine drills to specific NFL route types through geometric validation, and tests whether these movement signatures predict separation better than traditional combine metrics alone.

## Method

### Feature Engineering

From each tracking frame sequence (combine drill or NFL route), we computed 10 kinematic features using Savitzky-Golay smoothing (window = max(5, n/4) odd) on position and speed signals:

| Feature | Description |
|---------|-------------|
| `init_accel` | Mean acceleration in first 0.5s — burst off the line |
| `peak_speed` | Maximum smoothed speed achieved |
| `time_to_peak` | Seconds from start to peak speed |
| `speed_loss` | Peak speed minus final speed — deceleration signature |
| `max_dir_change` | Largest single-frame directional change (degrees) |
| `reaccel_time` | Time from minimum acceleration to re-acceleration |
| `path_length` | Total distance traveled along the path |
| `path_efficiency` | Straight-line distance / path length — route curvature |
| `duration` | Total time of the tracking sequence |
| `accel_recovery` | Mean acceleration after the deceleration point |

For NFL routes, we restricted tracking data to the **ball_snap → pass_forward** window to avoid using post-pass information. This yielded 8,004 route observations across 33 TE players and 12 route types.

### Drill-to-Route Mapping

Rather than assuming that a drill named "CORNER_ROUTE" maps to an NFL "CORNER" route, we validated each candidate mapping by comparing median geometric profiles (path efficiency, directional change) and movement profiles (speed, duration) between drill and route data. We classified mappings as **Strong Match** (geometric similarity > 0.6 AND movement similarity > 0.6), **Partial Match** (> 0.4 on either), or **No Match**.

### Predictive Modeling

We built three feature sets:
- **Model A (Traditional)**: 8 standard combine metrics (40 time, 3-cone, shuttle, height, weight, vertical, broad jump, 10-yard split)
- **Model B (Skill Drill)**: 90 kinematic features from combine sensor tracking
- **Model C (Combined)**: 98 features (A + B)

All models used **Leave-One-Player-Out Cross-Validation** (LOPO-CV) to prevent player-level data leakage, with both Linear and Ridge regression variants. We measured incremental value via ΔR² and Wilcoxon signed-rank tests on absolute prediction errors.

## Results

### Drill-to-Route Geometric Validation

Four drills achieved Strong Match status with their NFL route counterparts:

| Combine Drill | NFL Route | Geo. Sim. | Move. Sim. | Match |
|---------------|-----------|-----------|------------|-------|
| CORNER_ROUTE | CORNER | 0.981 | 0.720 | Strong |
| IN_ROUTE_LEFT | IN | 0.831 | 0.678 | Strong |
| FLAT_ROUTE_LEFT | FLAT | 0.774 | 0.651 | Strong |
| END_ZONE_FADE_RIGHT | GO | 0.712 | 0.674 | Strong |

Two additional drills showed Partial Match (HOOK_ROUTE_RIGHT→HITCH, WHEEL_ROUTE_LEFT→WHEEL). Three drills (GAUNTLET, BLOCK_EXPLOSION, OVER_SHOULDER_ADJUST) are not route-specific and showed No Match.

### Feature Reliability (ICC)

Intraclass Correlation Coefficient (ICC) analysis revealed that **GAUNTLET_DRILL** produced the most reliable features across attempts: `duration` (ICC=0.891), `init_accel` (0.833), `peak_speed` (0.641), `path_length` (0.575), `path_efficiency` (0.556). **WHEEL_ROUTE_LEFT** also showed strong reliability: `path_length` (0.972), `init_accel` (0.778), `path_efficiency` (0.717). Most route-specific drills had insufficient repeated attempts for ICC computation.

### Model Performance

All models produced **negative R²** under LOPO-CV, indicating that none could predict TE route separation better than simply guessing the mean:

| Model | Regularization | R² | MAE | RMSE |
|-------|---------------|-----|-----|------|
| A (Traditional) | Ridge | -0.523 | 0.456 | 0.590 |
| B (Skill Drill) | Ridge | -1.648 | 0.670 | 0.778 |
| C (Combined) | Ridge | -1.398 | 0.620 | 0.746 |

The traditional combine model (A) outperformed both the skill drill model (B) and the combined model (C). **Skill drill features did not add significant incremental value** (ΔR² < 0, Wilcoxon p > 0.05).

### TERI Assessment

We defined six conditions for constructing a Tight End Route Separation Index (TERI):

| Condition | Status | Evidence |
|-----------|--------|----------|
| ICC reliability | MET | 11 features with ICC > 0.5 |
| Drill-to-route mapping | MET | 4 Strong Matches |
| Year stability | MET | Sufficient features stable across draft years |
| Model performance | NOT MET | Best R² = -0.523 |
| Incremental value | NOT MET | ΔR² < 0 |
| Sample size | MET | 32 players with separation data |

**TERI was NOT constructed** — the predictive models failed to exceed the mean-baseline threshold.

## Discussion

### What the Data Tells Us

The geometric validation confirms that combine skill drills **do** share meaningful movement signatures with their NFL route counterparts. A TE who runs the CORNER_ROUTE drill at the combine is executing a movement pattern that closely mirrors (geometric similarity = 0.981) what he will run on Sundays. This validates the NFL's inclusion of route-specific drills in the combine.

However, **sharing a movement signature does not translate to predicting separation**. Route separation depends on factors that combine sensor data cannot capture: defensive coverage schemes, cornerback quality, play design, game situation, and the receiver-defender interaction at the top of the route. The negative R² values across all models suggest that with only 32 TE players, the signal-to-noise ratio is insufficient for reliable prediction.

### What Coaches Can Still Learn

While TERI as a composite predictive index is not viable, the component analyses offer actionable insights:

1. **Drill selection matters**: The four Strong Match drills (CORNER, IN, FLAT, GO) provide the most route-relevant movement data. Teams evaluating TEs should prioritize sensor data from these drills.

2. **Reliability varies by drill**: GAUNTLET_DRILL produces the most consistent kinematic signatures across attempts (ICC up to 0.891), making it a reliable assessment tool even if its movement pattern doesn't map to a single route.

3. **Traditional metrics still win**: For predicting route separation, 40-yard dash time and 3-cone drill remain more informative than any combination of sensor-derived features — a humbling reminder that sometimes the simplest metric is the best.

## Limitations

- **Small sample**: 32 TE players with both combine and NFL data is insufficient for robust predictive modeling
- **Single position**: Results may not generalize to WRs or other positions
- **Separation complexity**: Route separation is a dyadic outcome (receiver vs. defender), but we modeled it using only receiver-side features
- **No defensive data**: We did not incorporate defender positioning, coverage type, or cushion into the models

## Conclusion

Combine sensor tracking data reveals authentic movement signatures that connect drill performance to NFL route execution. The geometric mapping between drills and routes is strong and validated. However, translating these movement signatures into predictive power for route separation remains elusive — at least for tight ends with the current sample size. The most valuable output of this analysis is not a predictive score but a **validated framework for understanding which combine drills matter for which routes**, and an honest assessment of where sensor data adds value (drill-to-route mapping, reliability assessment) and where it does not (separation prediction).

---

**Kaggle Notebook**: https://www.kaggle.com/code/pennyben/nfl-bdb-2027-p2-fe
**GitHub**: https://github.com/PengYanBen/NFLBigDataBowl2027
