# Can Combine Data Predict Tight End Route Separation?

## Motivation

The NFL Combine has long served as the primary athletic evaluation gateway for draft-eligible prospects. Traditional Combine metrics — 40-yard dash times, vertical jump, broad jump, 3-cone drill — capture **outcome performance**: how fast, how high, how far. But these stopwatch results cannot describe **how** an athlete moves. Two players with identical 40-yard times may employ fundamentally different acceleration profiles, stride mechanics, or direction-change strategies.

The 2027 Combine introduced 10 Hz sensor tracking for position-specific Skill Drills, providing frame-level kinematic data that captures movement quality, not just movement outcome. For Tight Ends — a position demanding diverse route-running skills from short quick-outs to deep seams — this sensor data could potentially reveal movement signatures that translate to NFL route performance.

We focus on **route separation** (distance between TE and nearest defender at pass forward) as the NFL performance metric, because it directly measures route creation ability — the offensive value a TE generates through movement.

## Research Question

To what extent can NFL Combine metrics and Skill Drill sensor data explain or predict Tight End route creation ability (separation) in NFL games?

## Data

We use the NFL Big Data Bowl 2027 dataset, focusing on Tight Ends:

- **33 TEs** with both Combine results and NFL tracking data
- **Combine Skill Drills**: 9 drill types (6 route-specific, 3 non-route-specific), 41 TEs with sensor tracking
- **NFL Routes**: 7,224 route observations, 6,999 passing quality control
- **Route-level analysis sample**: 6,527 plays with separation data from 32 players
- **Player-level analysis sample**: 23 players (common sample for all 12 model variants)
- **TERI c6 sample**: 24 players with ≥30 routes AND valid separation mean; 6,983 separation observations

Quality control: event validation (ball_snap and pass_forward presence), duplicate timestamp removal, minimum frame requirements (≥5 frames), abnormal interval detection.

## Methods

**Feature Engineering**: We extract 10 kinematic features from tracking frame sequences using Savitzky-Golay smoothing, coordinate-derived heading angles (not raw `dir` field), and low-speed filtering (<0.5 yards/sec). Features: init_accel, peak_speed, time_to_peak, speed_loss, max_dir_change, reaccel_time, path_length, path_efficiency, duration, accel_recovery.

**Statistical Validation**:
- **ICC(1,1)**: One-way random effects reliability with Shrout & Fleiss (1979) CI
- **TOST Equivalence Testing**: Pairwise year-stability comparison with 10% equivalence bound
- **Drill-to-Route Mapping**: Player-paired bootstrap (1000 iterations) with CI-based classification
- **LOPO-CV**: Leave-One-Player-Out cross-validation with per-fold independent imputation, scaling, and baseline computation (no data leakage)

**Models**:
- Route-level (M1-M7): Progressive feature sets from baseline mean to full context + Combine features
- Player-level (A/B/C, 12 variants): Traditional Combine only, Skill Drill only, and Combined

## Results

### Route-Level Performance (OOF, LOPO-CV)

| Model | R² | MAE | RMSE |
|-------|-----|-----|------|
| M1 (overall mean) | -0.002 | 1.839 | 2.357 |
| M2 (route mean) | 0.135 | 1.712 | 2.190 |
| M3 (route+cushion) | 0.144 | 1.697 | 2.179 |
| **M4 (full context)** | **0.222** | **1.579** | **2.077** |
| M5 (+traditional) | 0.214 | 1.590 | 2.088 |
| M6 (+skill drill) | 0.161 | 1.611 | 2.157 |
| M7 (+both) | 0.160 | 1.612 | 2.158 |

N=6,527 plays, 32 players. M4 is the best route-level model.

![Route-Level Model Comparison](../outputs/figures/fig3_model_comparison.png)

### Player-Level Performance (OOF, LOPO-CV)

All 12 player-level model variants produce negative R². Best: A_traditional_ridge R²=-0.107. With only 23 players and 8-108 features, player-level prediction is not feasible. This negative finding is robust across all model variants.

### Incremental Value

**Route-level ΔR²** (vs M4 baseline):

| Comparison | ΔR² | Interpretation |
|------------|------|----------------|
| M5 vs M4 | -0.008 | Traditional Combine does NOT add value |
| M6 vs M4 | -0.061 | Skill Drill does NOT add value |
| M7 vs M4 | -0.062 | Combined does NOT add value |

**Player-level C vs A** (formal TERI c5 definition):

| Comparison | ΔR² | Wilcoxon p | Interpretation |
|------------|------|------------|----------------|
| C vs A (linear) | -1.306 | 0.0112 | Combined does NOT add value |
| C vs A (ridge) | -1.394 | 0.0039 | Combined does NOT add value |

Although Wilcoxon p-values are statistically significant (p < 0.05), the ΔR² values are strongly negative, meaning the combined model performs *worse* than traditional-only. The TERI c5 condition (ΔR² > 0.02 AND Wilcoxon p < 0.05) is NOT MET.

![Incremental Value Analysis](../outputs/figures/fig4_incremental_value.png)

### TERI Condition Status

TERI (Tight End Route Intelligence) requires 6 conditions. Current status: **4/6 MET — NOT CONSTRUCTED**.

| Condition | Status | Evidence |
|-----------|--------|----------|
| c1 ICC reliability | MET | 8 features ICC > 0.5, CI not crossing 0 |
| c2 Drill-route mapping | MET | 6 Strong Matches with paired CI |
| c3 Year stability | NOT MET | 12/36 EQUIVALENT (need ≥50%) |
| c4 Model performance | MET | Route-level M4 R²=0.222 > 0 |
| c5 Incremental value | NOT MET | ΔR² < 0.02 threshold |
| c6 Sample size | MET | 24 players, 6,983 separation observations |

![TERI Condition Status](../outputs/figures/fig5_teri_conditions.png)

## Football Application

**What NFL teams can take from this study:**

1. **Route context dominates separation prediction.** Route type, cushion, coverage scheme, and season collectively explain ~22% of separation variance (M4 R²=0.222). Combine athletic measurables add no incremental value beyond this context. Teams should prioritize route-specific scouting over raw athletic numbers when evaluating TE separation ability.

2. **Sensor data complements but does not replace traditional metrics.** The 10 Hz Skill Drill tracking captures movement quality (acceleration profiles, direction-change mechanics, path efficiency) that stopwatch results cannot. While these features do not currently predict NFL separation, they provide a richer athletic profile for qualitative movement analysis. GAUNTLET_DRILL features showed the highest test-retest reliability (ICC > 0.5 for 5 features), suggesting this drill produces the most consistent sensor measurements.

3. **Drill-to-route geometric similarity offers a scouting framework.** 6 Combine drills show Strong Match with corresponding NFL routes (e.g., WHEEL_ROUTE_LEFT ↔ WHEEL: geometric similarity 0.859, movement similarity 0.697). Teams can use this mapping to identify which Combine drills most closely resemble specific NFL route demands, even though the mapping is heuristic and internally validated only.

4. **Current data cannot support player ranking or draft decisions.** With 23 players in the common sample and all player-level models producing negative R², any attempt to rank TEs by predicted separation would be unreliable. Teams should not use this model for draft prediction or player elimination.

5. **Future data needs.** Reliable player-level prediction would require: (a) larger samples across multiple draft classes, (b) more repeated Combine measurements per player for robust reliability, (c) consistent drill protocols across years to establish year stability, and (d) potentially additional features capturing route-specific agility beyond general kinematic measures.

## Limitations

- **Small sample**: 33 TEs with both Combine and NFL data; 23-24 with sufficient routes for player-level analysis
- **ICC with only 2 repeats**: Most players have exactly 2 measurements per drill
- **3-cone data coverage limited**: Not all players have complete traditional Combine metrics
- **Year stability insufficient**: Only 33.3% of feature-drill combinations pass TOST equivalence
- **Player-level models fail**: All 12 variants produce negative R² — cannot distinguish "no signal" from "signal obscured by small sample"
- **Associative, not causal**: All findings are correlations
- **Heuristic mapping**: Drill-to-route similarity is internally validated only, not externally
- **Feature high-dimensionality**: 100+ Skill Drill features with 23 players creates severe overfitting risk

## Reproducibility

All code: https://github.com/PengYanBen/NFLBigDataBowl2027 (branch: `phase4-competition-submission`). Random seed: 42. LOPO-CV with per-fold independent preprocessing (no data leakage). Public Kaggle Notebook: https://www.kaggle.com/code/pennyben/nfl-bdb-2027-te-combine-to-separation

## Conclusion

NFL Combine data — both traditional metrics and Skill Drill sensor data — does not provide incremental predictive value for TE route separation beyond what route context already captures. This is a robust negative finding across all model comparisons. The primary predictor of separation is route context (R²=0.222), not athletic measurables. While drill-to-route geometric similarity shows internal promise and some Skill Drill features demonstrate test-retest reliability, these properties do not translate into predictive utility for NFL route performance. TERI remains unconstructed (4/6 conditions met). Future research with larger samples and more repeated measurements is needed to determine whether sensor-derived movement quality can eventually predict NFL performance.