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

For NFL routes, we restricted tracking data to the **ball_snap → pass_forward** window to avoid using post-pass information. Plays without both ball_snap and pass_forward events were excluded. This yielded 6,999 route observations across 33 TE players and 12 route types.

### Drill-to-Route Mapping

Rather than assuming that a drill named "CORNER_ROUTE" maps to an NFL "CORNER" route, we validated each candidate mapping by comparing median geometric profiles (path efficiency, directional change) and movement profiles (speed, duration) between drill and route data. We classified mappings as **Strong Match** (geometric similarity > 0.6 AND movement similarity > 0.6, with ≥3 paired players), **Partial Match** (> 0.4 on either), or **No Match**. Bootstrap confidence intervals were computed for both similarity scores.

### Predictive Modeling

We built two levels of predictive models:

**Player-level models** (predicting mean separation per player):
- **Model A (Traditional)**: 8 standard combine metrics (40 time, 3-cone, shuttle, height, weight, vertical, broad jump, 10-yard split)
- **Model B (Skill Drill)**: 64 kinematic features from combine sensor tracking
- **Model C (Combined)**: 72 features (A + B)

All player-level models used **Leave-One-Player-Out Cross-Validation** (LOPO-CV) with sklearn Pipelines (per-fold impute/scale/train) to prevent player-level data leakage. Only players with ≥30 route observations were included (24 players).

**Route-level models** (predicting separation per play, controlling for route type, cushion, coverage):
- **Route Baseline**: Route type + cushion + coverage scheme
- **Route Traditional**: Baseline + traditional combine metrics
- **Route Combined**: Baseline + skill drill features

### Feature Reliability (ICC)

We used ICC(1,k) variance component models to assess test-retest reliability of combine drill features across repeated attempts. Features with ICC > 0.5 and confidence intervals not crossing zero were considered reliable.

### Year Stability

Rather than relying on p ≥ 0.05 from Kruskal-Wallis tests (which only fails to reject the null), we applied equivalence testing: a feature-drill combination was considered stable across draft years if the maximum year-mean difference fell within 10% of the overall mean.

## Results

### Drill-to-Route Geometric Validation

Three drills achieved Strong Match status with their NFL route counterparts:

| Combine Drill | NFL Route | Geo. Sim. | Move. Sim. | Paired Players | Match |
|---------------|-----------|-----------|------------|----------------|-------|
| HOOK_ROUTE_RIGHT | HITCH | 0.776 | 0.630 | 29 | Strong |
| WHEEL_ROUTE_LEFT | WHEEL | 0.762 | 0.632 | 11 | Strong |
| END_ZONE_FADE_RIGHT | GO | 0.708 | 0.667 | 18 | Strong |

Three additional drills showed Partial Match:

| Combine Drill | NFL Route | Geo. Sim. | Move. Sim. | Match |
|---------------|-----------|-----------|------------|-------|
| CORNER_ROUTE | CORNER | 0.721 | 0.544 | Partial |
| IN_ROUTE_LEFT | IN | 0.702 | 0.591 | Partial |
| FLAT_ROUTE_LEFT | FLAT | 0.556 | 0.498 | Partial |

Three drills (GAUNTLET, BLOCK_EXPLOSION, OVER_SHOULDER_ADJUST) are not route-specific and showed No Match.

### Feature Reliability (ICC)

ICC analysis revealed that **WHEEL_ROUTE_LEFT** produced the most reliable features across attempts: `path_length` (ICC=0.972), `init_accel` (0.778), `path_efficiency` (0.717), `max_dir_change` (0.726), `peak_speed` (0.644), `duration` (0.556). **GAUNTLET_DRILL** also showed strong reliability: `duration` (ICC=0.891), `init_accel` (0.833), `peak_speed` (0.641), `path_length` (0.575), `path_efficiency` (0.556). **CORNER_ROUTE** `init_accel` (0.519) and **END_ZONE_FADE_RIGHT** `path_length` (0.632) also exceeded the threshold. In total, **13 features across 4 drills** had ICC > 0.5.

### Year Stability

Equivalence testing (within 10% of overall mean) showed that **16 of 36 feature-drill combinations** were stable across draft years. Path efficiency was the most stable feature (8 of 9 drills equivalent), followed by peak speed (6 of 9). Max directional change (0 of 9) and duration (2 of 9) were largely unstable. This means **year stability was NOT sufficient** — fewer than half the feature-drill combinations met the equivalence threshold.

### Player-Level Model Performance

All player-level models produced **negative R²** under LOPO-CV, indicating that none could predict TE route separation better than simply guessing the mean:

| Model | Regularization | R² | MAE | RMSE | N Players | N Features |
|-------|---------------|-----|-----|------|-----------|------------|
| A (Traditional) | Linear | -0.272 | 0.265 | 0.347 | 23 | 8 |
| A (Traditional) | Ridge | -0.107 | 0.250 | 0.324 | 23 | 8 |
| B (Skill Drill) | Linear | -3.643 | 0.555 | 0.663 | 23 | 64 |
| B (Skill Drill) | Ridge | -2.852 | 0.508 | 0.604 | 23 | 64 |
| C (Combined) | Linear | -2.177 | 0.448 | 0.548 | 23 | 72 |
| C (Combined) | Ridge | -1.936 | 0.437 | 0.527 | 23 | 72 |

The traditional combine model (A) outperformed both the skill drill model (B) and the combined model (C). **Skill drill features did not add significant incremental value** (ΔR² < 0; for C vs A with Ridge, ΔR² = -1.829, Wilcoxon p = 0.001, indicating skill drill features significantly *reduced* performance).

### Route-Level Model Performance

Route-level models (predicting per-play separation with route type, cushion, and coverage controls) achieved **positive R²**:

| Model | R² | MAE | RMSE | N Plays |
|-------|-----|-----|------|---------|
| Route Baseline | 0.144 | 1.697 | 2.179 | 6,527 |
| Route Traditional | 0.137 | 1.706 | 2.189 | 6,527 |
| Route Combined | 0.112 | 1.711 | 2.220 | 6,527 |

The baseline model (route type + cushion + coverage) performed best. Adding traditional combine metrics slightly reduced performance (ΔR² = -0.007), and adding skill drill features further reduced it (ΔR² = -0.025). This confirms that **skill drill features do not add value at the route level either** — route separation is better explained by situational factors (route type, cushion, coverage) than by combine-derived movement signatures.

### TERI Assessment

We defined six conditions for constructing a Tight End Route Separation Index (TERI):

| Condition | Status | Evidence |
|-----------|--------|----------|
| ICC reliability | MET | 13 features with ICC > 0.5 (with CI not crossing 0) |
| Drill-to-route mapping | MET | 3 Strong Matches (with ≥3 paired players) |
| Year stability | NOT MET | 16/36 feature-drill combos within equivalence bound |
| Model performance | NOT MET | Best player-level R² = -0.107 |
| Incremental value | NOT MET | Best ΔR² (C vs A) = -1.829 |
| Sample size | MET | 24 players with ≥30 routes |

**TERI was NOT constructed** — year stability, model performance, and incremental value conditions were not met.

## Discussion

### What the Data Tells Us

The geometric validation confirms that combine skill drills **do** share meaningful movement signatures with their NFL route counterparts. A TE who runs the HOOK_ROUTE_RIGHT drill at the combine is executing a movement pattern that closely mirrors (geometric similarity = 0.776) what he will run on Sundays. This validates the NFL's inclusion of route-specific drills in the combine.

However, **sharing a movement signature does not translate to predicting separation**. Route separation depends on factors that combine sensor data cannot capture: defensive coverage schemes, cornerback quality, play design, game situation, and the receiver-defender interaction at the top of the route. The negative R² values across all player-level models suggest that with only 24 TE players meeting the modeling threshold, the signal-to-noise ratio is insufficient for reliable prediction.

The route-level models tell a more nuanced story: route type, cushion, and coverage scheme together explain 14.4% of separation variance (R² = 0.144), but adding combine-derived features does not improve upon this. The situational context of a route matters more than the athlete's combine movement signature.

### What Coaches Can Still Learn

While TERI as a composite predictive index is not viable, the component analyses offer actionable insights:

1. **Drill selection matters**: The three Strong Match drills (HITCH, WHEEL, GO) provide the most route-relevant movement data. Teams evaluating TEs should prioritize sensor data from these drills.

2. **Reliability varies by drill**: WHEEL_ROUTE_LEFT produces the most consistent kinematic signatures across attempts (ICC up to 0.972 for path_length), making it a reliable assessment tool. GAUNTLET_DRILL also produces reliable features (ICC up to 0.891 for duration) despite not mapping to a single route.

3. **Traditional metrics still win**: For predicting route separation, 40-yard dash time and 3-cone drill remain more informative than any combination of sensor-derived features — a humbling reminder that sometimes the simplest metric is the best.

4. **Route context dominates**: At the route level, the play situation (route type, cushion, coverage) explains more separation variance than any athlete characteristic. This underscores that separation is a dyadic, situational outcome.

## Limitations

- **Small sample**: 24 TE players with ≥30 routes is insufficient for robust predictive modeling
- **Single position**: Results may not generalize to WRs or other positions
- **Separation complexity**: Route separation is a dyadic outcome (receiver vs. defender), but we modeled it using only receiver-side features
- **No defensive data**: We did not incorporate defender positioning, coverage type, or cushion into the player-level models (though route-level models did include coverage and cushion)
- **Year instability**: Only 16/36 feature-drill combinations were stable across draft years, limiting the generalizability of combine-derived features

## Conclusion

Combine sensor tracking data reveals authentic movement signatures that connect drill performance to NFL route execution. The geometric mapping between drills and routes is strong and validated for three drill-route pairs. However, translating these movement signatures into predictive power for route separation remains elusive — at least for tight ends with the current sample size. The most valuable output of this analysis is not a predictive score but a **validated framework for understanding which combine drills matter for which routes**, and an honest assessment of where sensor data adds value (drill-to-route mapping, reliability assessment) and where it does not (separation prediction).

---

**Kaggle Notebook**: https://www.kaggle.com/code/pennyben/nfl-bdb-2027-p2-audit-fixed
**GitHub**: https://github.com/PengYanBen/NFLBigDataBowl2027
