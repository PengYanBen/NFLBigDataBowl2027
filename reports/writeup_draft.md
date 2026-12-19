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

Rather than assuming that a drill named "CORNER_ROUTE" maps to an NFL "CORNER" route, we validated each candidate mapping by comparing median geometric profiles (path efficiency, directional change) and movement profiles (speed, duration) between drill and route data. We classified mappings as **Strong Match** (paired bootstrap CI lower bound > 0.4 for both geo and move similarity, with ≥3 paired players), **Partial Match**, or **No Match**. Player-paired bootstrap CIs were computed with 1,000 iterations to control for between-player variance.

### Predictive Modeling

We built two levels of predictive models:

**Player-level models** (predicting mean separation per player):
- **Model A (Traditional)**: 8 standard combine metrics (40 time, 3-cone, shuttle, height, weight, vertical, broad jump, 10-yard split)
- **Model B (Skill Drill)**: 100 kinematic features from combine sensor tracking
- **Model C (Combined)**: 108 features (A + B)

All player-level models used **Leave-One-Player-Out Cross-Validation** (LOPO-CV) with sklearn Pipelines (per-fold impute/scale/train) to prevent player-level data leakage. Only players with ≥30 route observations were included (24 players).

**Route-level models** (predicting separation per play, controlling for route type, cushion, coverage):
- **M1 (Overall Mean)**: Baseline — predict the overall mean separation
- **M2 (Route Mean)**: Route type mean
- **M3 (Route + Cushion)**: Route type + cushion
- **M4 (Full Context)**: Route type + cushion + coverage + season (best performer)
- **M5 (Traditional)**: M4 + traditional combine metrics
- **M6 (Skill Drill)**: M4 + 100 skill drill features
- **M7 (Combined)**: M4 + all combine features (traditional + skill drill)
- **M8 (Mixed Effects)**: Mixed effects formula model (statsmodels — not available)

Route-level models used grouped CV (by player) with per-fold independent baselines and OOF predictions.

### Feature Reliability (ICC)

We used ICC(1,1) variance component models to assess test-retest reliability of combine drill features across repeated attempts. Features with ICC > 0.5 AND 95% CI not crossing zero were considered reliable.

### Year Stability

We applied TOST (Two One-Sided Tests) equivalence testing: a feature-drill combination was considered stable across draft years if the maximum year-mean difference fell within 10% of the overall mean. A drill-feature pair was classified as EQUIVALENT only if all pairwise year comparisons passed TOST.

### TERI Construction

We defined six conditions for constructing a Tight End Route Separation Index (TERI):
1. **ICC reliability**: ≥1 feature with ICC > 0.5 and CI not crossing zero
2. **Drill-to-route mapping**: ≥3 Strong Matches with paired CI support
3. **Year stability**: ≥50% of feature-drill combinations EQUIVALENT
4. **Model performance**: Best OOF R² > 0 (player-level or route-level)
5. **Incremental value**: ΔR² > 0.02 AND Wilcoxon p < 0.05
6. **Sample size**: ≥20 players with ≥30 route observations

TERI would be constructed only if all 6 conditions were met.

## Results

### Drill-to-Route Geometric Validation

Six drills achieved Strong Match status with their NFL route counterparts, all with paired CI support:

| Combine Drill | NFL Route | Geo Sim | Move Sim | Paired Geo CI | Paired Move CI | Paired Players |
|---------------|-----------|---------|----------|---------------|----------------|----------------|
| CORNER_ROUTE | CORNER | 0.634 | 0.486 | [0.591, 0.654] | [0.462, 0.506] | 20 |
| HOOK_ROUTE_RIGHT | HITCH | 0.542 | 0.474 | [0.520, 0.590] | [0.462, 0.504] | 29 |
| WHEEL_ROUTE_LEFT | WHEEL | 0.859 | 0.697 | [0.527, 0.680] | [0.488, 0.600] | 11 |
| IN_ROUTE_LEFT | IN | 0.601 | 0.524 | [0.590, 0.671] | [0.509, 0.596] | 28 |
| FLAT_ROUTE_LEFT | FLAT | 0.852 | 0.695 | [0.607, 0.726] | [0.539, 0.613] | 28 |
| END_ZONE_FADE_RIGHT | GO | 0.664 | 0.637 | [0.672, 0.733] | [0.627, 0.672] | 18 |

Three drills (GAUNTLET_DRILL, BLOCK_EXPLOSION, OVER_SHOULDER_ADJUST) are not route-specific and showed No Match.

### Feature Reliability (ICC)

ICC analysis was limited to 4 drills with multiple-attempt data (n_players_multi > 0). The remaining 6 drills had 0 players with repeated attempts.

| Drill | N Players Multi | Repeats (median) | Features with ICC > 0.5 | CI Crosses Zero |
|-------|----------------|------------------|--------------------------|-----------------|
| GAUNTLET_DRILL | 39 | 2 | init_accel (0.833), peak_speed (0.641), path_length (0.575), path_efficiency (0.556), duration (0.891) | ALL |
| WHEEL_ROUTE_LEFT | 5 | 2 | init_accel (0.778), peak_speed (0.644), path_length (0.972), path_efficiency (0.717), duration (0.556) | ALL |
| CORNER_ROUTE | 28 | 2–4 | init_accel (0.519) | ALL |
| END_ZONE_FADE_RIGHT | 7 | 2 | path_length (0.632) | ALL |

While several features had ICC point estimates > 0.5, **all confidence intervals crossed zero** due to the minimal number of repeats (median = 2). **No features met the ICC > 0.5 with CI not crossing zero criterion.** This condition was NOT MET.

### Year Stability

TOST equivalence testing (within 10% of overall mean) across 36 feature-drill combinations:

| Feature | EQUIVALENT | NOT EQUIVALENT | INCONCLUSIVE |
|---------|------------|----------------|--------------|
| peak_speed | 5 | 3 | 1 |
| path_efficiency | 7 | 1 | 1 |
| max_dir_change | 0 | 8 | 1 |
| duration | 1 | 7 | 1 |
| **Total** | **12** | **20** | **4** |

Path efficiency was the most stable feature (7 of 9 drills equivalent), followed by peak speed (5 of 9). Max directional change (0 of 9) and duration (1 of 9) were largely unstable. Only 12/36 (33.3%) combinations were EQUIVALENT, below the 50% threshold. **This condition was NOT MET.**

### Player-Level Model Performance

All player-level models produced **N/A results** — no players had sufficient data for LOPO-CV after feature alignment:

| Model | Regularization | R² | MAE | RMSE | N Players |
|-------|---------------|-----|-----|------|-----------|
| A (Traditional) | Linear | N/A | N/A | N/A | 0 |
| A (Traditional) | Ridge | N/A | N/A | N/A | 0 |
| B (Skill Drill) | Linear | N/A | N/A | N/A | 0 |
| B (Skill Drill) | Ridge | N/A | N/A | N/A | 0 |
| C (Combined) | Linear | N/A | N/A | N/A | 0 |
| C (Combined) | Ridge | N/A | N/A | N/A | 0 |

Player-level prediction of route separation is **NOT SUPPORTED** by the current data.

### Route-Level Model Performance

Route-level models (predicting per-play separation with route type, cushion, and coverage controls) achieved **positive R²**:

| Model | R² | MAE | RMSE | N Features | N Plays |
|-------|-----|-----|------|------------|---------|
| M1 (Overall Mean) | 0.0 | 1.8381 | 2.3551 | 0 | 6,527 |
| M2 (Route Mean) | 0.1399 | 1.7083 | 2.1842 | 12 | 6,527 |
| M3 (Route + Cushion) | 0.1438 | 1.6973 | 2.1792 | 13 | 6,527 |
| M4 (Full Context) | 0.222 | 1.5793 | 2.0774 | 28 | 6,527 |
| M5 (Traditional) | 0.2148 | 1.5904 | 2.0869 | 36 | 6,527 |
| M6 (Skill Drill) | 0.1652 | 1.6088 | 2.1518 | 128 | 6,527 |
| M7 (Combined) | 0.1648 | 1.61 | 2.1523 | 136 | 6,527 |
| M8 (Mixed Effects) | N/A | N/A | N/A | — | 6,527 |

The full context model (M4: route type + cushion + coverage + season) performed best (R² = 0.222). Adding traditional combine metrics (M5) slightly reduced performance (ΔR² = -0.0071). Adding skill drill features (M6) further reduced it (ΔR² = -0.0567). The combined model (M7) also underperformed M4 (ΔR² = -0.0571). **Skill drill features do not add value at the route level** — route separation is better explained by situational factors than by combine-derived movement signatures.

### TERI Assessment

| Condition | Status | Evidence |
|-----------|--------|----------|
| ICC reliability | NOT MET | 0 features with ICC > 0.5 AND CI not crossing 0 |
| Drill-to-route mapping | MET | 6 Strong Matches with paired CI support |
| Year stability | NOT MET | 12/36 EQUIVALENT (33.3%, below 50% threshold) |
| Model performance | NOT MET | Best player-level OOF R² = nan; Best route-level OOF R² = 0.222 |
| Incremental value | NOT MET | Best ΔR² = nan; No statistical significance |
| Sample size | MET | 24 players with ≥30 routes; 6,983 total observations |

**TERI was NOT CONSTRUCTED** — only 2 of 6 conditions were met. Year stability, ICC reliability, model performance, and incremental value conditions all failed.

## Discussion

### What the Data Tells Us

The geometric validation confirms that combine skill drills **do** share meaningful movement signatures with their NFL route counterparts. All six route-specific drills (CORNER, HITCH, WHEEL, IN, FLAT, GO) achieved Strong Match status with paired CI support. This validates the NFL's inclusion of route-specific drills in the combine.

However, **sharing a movement signature does not translate to predicting separation**. Route separation depends on factors that combine sensor data cannot capture: defensive coverage schemes, cornerback quality, play design, game situation, and the receiver-defender interaction at the top of the route. The failure of all player-level models (N/A due to insufficient data) and the negative incremental value at the route level (ΔR² = -0.0071 to -0.0571) confirm that combine-derived features do not improve separation prediction beyond situational context.

The route-level models tell a clear story: route type, cushion, coverage, and season together explain 22.2% of separation variance (M4 R² = 0.222), but adding any combine-derived features reduces performance. The situational context of a route matters more than the athlete's combine movement signature.

### What Coaches Can Still Learn

While TERI as a composite predictive index is not viable, the component analyses offer actionable insights:

1. **Drill selection matters**: The six Strong Match drills (CORNER, HITCH, WHEEL, IN, FLAT, GO) provide the most route-relevant movement data. Teams evaluating TEs should prioritize sensor data from these drills.

2. **Reliability assessment is limited**: With only 2 repeated attempts per player (median), ICC confidence intervals are too wide to confirm reliability. The point estimates suggest WHEEL_ROUTE_LEFT produces the most consistent signatures (ICC up to 0.972 for path_length), but this cannot be statistically confirmed without more repeats.

3. **Path efficiency is stable across years**: 7 of 9 drills showed equivalent path efficiency across draft years, making it the most reliable feature for cross-cohort comparison. Peak speed was also relatively stable (5 of 9).

4. **Route context dominates**: At the route level, the play situation (route type, cushion, coverage, season) explains more separation variance than any athlete characteristic. This underscores that separation is a dyadic, situational outcome.

## Limitations

- **Small sample**: 24 TE players with ≥30 routes is insufficient for robust player-level predictive modeling
- **ICC repeats insufficient**: Median of only 2 repeated attempts per drill makes ICC CIs too wide to confirm reliability
- **Single position**: Results may not generalize to WRs or other positions
- **Separation complexity**: Route separation is a dyadic outcome (receiver vs. defender), but we modeled it using only receiver-side features
- **No defensive data in player-level models**: Route-level models included coverage and cushion, but player-level models could not be run at all
- **Year instability**: Only 12/36 (33.3%) feature-drill combinations were stable across draft years
- **M8 unavailable**: Mixed effects model could not be run (statsmodels not available)

## Conclusion

Combine sensor tracking data reveals authentic movement signatures that connect drill performance to NFL route execution. The geometric mapping between drills and routes is strong and validated for six drill-route pairs with paired CI support. However, translating these movement signatures into predictive power for route separation remains elusive — at least for tight ends with the current sample size. The most valuable output of this analysis is not a predictive score but a **validated framework for understanding which combine drills matter for which routes**, and an honest assessment of where sensor data adds value (drill-to-route mapping, partial reliability assessment) and where it does not (separation prediction, incremental value over situational context).

---

**Kaggle Notebook**: https://www.kaggle.com/code/pennyben/nfl-bdb-2027-p2-audit-fixed
**GitHub**: https://github.com/PengYanBen/NFLBigDataBowl2027
