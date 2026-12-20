# Can Combine Data Predict Tight End Route Separation?

## Subtitle
Using NFL Combine metrics and Skill Drill sensor data to explain Tight End route creation ability — with honest negative results.

---

## Research Question

To what extent can NFL Combine metrics and specialized Skill Drill data explain or predict Tight End (TE) route creation ability (separation at pass forward) in NFL games?

We address six sub-questions:
1. Do traditional Combine metrics explain NFL route performance?
2. Do Skill Drill sensor data provide additional information beyond traditional Combine?
3. How do route type, cushion, coverage, and season affect separation?
4. Do different athletic profiles correlate with different route performance?
5. Which findings have strong evidence vs. exploratory status?
6. What are the limitations of the current sample and validation design?

---

## Data

We use the NFL Big Data Bowl 2027 dataset, focusing on Tight Ends:

- **Players**: 33 TEs with both Combine results and NFL tracking data
- **Combine Skill Drills**: 9 drill types (6 route-specific, 3 non-route-specific), 41 TEs with Skill Drill tracking data
- **NFL Routes**: 7,224 route observations across 12 route types, with 6,999 passing quality control
- **Route-level analysis**: 6,527 plays with separation data from 32 players
- **Player-level analysis**: 23 players with ≥30 routes and valid separation data (common sample for all 12 model variants)
- **TERI c6 sample**: 24 players with ≥30 routes AND valid separation mean; 6,983 total separation observations

Quality control includes event validation (ball_snap and pass_forward presence), duplicate timestamp removal, minimum frame requirements (≥5 frames), and abnormal interval detection.

---

## Methods

### Feature Engineering
We extract 10 kinematic features from tracking frame sequences using Savitzky-Golay smoothing, coordinate-derived heading angles (not raw `dir` field), and low-speed filtering (<0.5 yards/sec). Features: init_accel, peak_speed, time_to_peak, speed_loss, max_dir_change, reaccel_time, path_length, path_efficiency, duration, accel_recovery.

### Statistical Validation
- **ICC(1,1)**: One-way random effects reliability with Shrout & Fleiss (1979) CI formula
- **TOST Equivalence Testing**: Pairwise year-stability comparison with 10% equivalence bound, aggregated to player-level medians to avoid pseudo-replication
- **Drill-to-Route Mapping**: Player-paired bootstrap (1000 iterations) with CI-based classification. This is a heuristic similarity assessment, not externally validated.
- **LOPO-CV**: Leave-One-Player-Out cross-validation with per-fold independent imputation, scaling, and baseline computation (no data leakage)

### Models
**Route-level (M1-M7)**:
- M1: Overall mean baseline (per-fold OOF)
- M2: Route type mean (per-fold OOF)
- M3: Route + Cushion
- M4: Route + Cushion + Coverage + Coverage Type + Season (best performer)
- M5: M4 + Traditional Combine (8 features)
- M6: M4 + Skill Drill features (100 features)
- M7: M4 + Traditional + Skill Drill (108 features)

**Player-level (A/B/C, 12 variants)**:
- A: Traditional Combine only (8 features) — linear & ridge
- B: Skill Drill (all, reduced, PCA) — linear & ridge
- C: Combined Traditional + Skill Drill — linear, ridge & elastic

All models use LOPO-CV with per-fold independent preprocessing.

---

## Results

### Route-Level Performance (OOF, LOPO-CV)

| Model | R² | MAE | RMSE | Features |
|-------|-----|-----|------|----------|
| M1 (overall mean) | -0.002 | 1.839 | 2.357 | 0 |
| M2 (route mean) | 0.135 | 1.712 | 2.190 | 12 |
| M3 (route+cushion) | 0.144 | 1.697 | 2.179 | 13 |
| **M4 (full context)** | **0.222** | **1.579** | **2.077** | 28 |
| M5 (+traditional) | 0.214 | 1.590 | 2.088 | 36 |
| M6 (+skill drill) | 0.161 | 1.611 | 2.157 | 128 |
| M7 (+both) | 0.160 | 1.612 | 2.158 | 136 |

N=6,527 plays, 32 players. M4 is the best route-level model.

### Player-Level Performance (OOF, LOPO-CV)

All 12 player-level model variants produce negative R². Best: A_traditional_ridge R²=-0.107. With only 23 players in the common sample and 8-108 features, player-level prediction is not feasible. This negative finding is robust across all model variants.

### Incremental Value

**Route-level ΔR²** (vs M4 baseline):

| Comparison | ΔR² | Interpretation |
|------------|------|----------------|
| M5 vs M4 | -0.008 | Traditional Combine does NOT add value |
| M6 vs M4 | -0.061 | Skill Drill does NOT add value |
| M7 vs M4 | -0.062 | Combined does NOT add value |
| M7 vs M5 | -0.054 | Skill Drill reduces performance vs traditional |

**Player-level C vs A** (formal TERI c5 definition):

| Comparison | ΔR² | Wilcoxon p | Interpretation |
|------------|------|------------|----------------|
| C vs A (linear) | -1.306 | 0.0112 | Combined does NOT add value |
| C vs A (ridge) | -1.394 | 0.0039 | Combined does NOT add value |

**This is a negative finding**: Adding Combine-derived features consistently reduces predictive performance at both route and player levels. Although Wilcoxon p-values are statistically significant (p < 0.05), the ΔR² values are strongly negative (well below the +0.02 threshold), meaning the combined model performs *worse* than the traditional-only model. The TERI c5 condition (ΔR² > 0.02 AND Wilcoxon p < 0.05) is NOT MET because the ΔR² criterion fails.

### Drill-to-Route Mapping

6 route-specific drills show Strong Match with paired CI support. This is a heuristic geometric/movement similarity assessment based on internal data, not externally validated:

| Drill | NFL Route | Geo Sim | Move Sim | Paired Players |
|-------|-----------|---------|----------|----------------|
| CORNER_ROUTE | CORNER | 0.634 | 0.486 | 20 |
| HOOK_ROUTE_RIGHT | HITCH | 0.542 | 0.474 | 29 |
| WHEEL_ROUTE_LEFT | WHEEL | 0.859 | 0.697 | 11 |
| IN_ROUTE_LEFT | IN | 0.601 | 0.524 | 28 |
| FLAT_ROUTE_LEFT | FLAT | 0.852 | 0.695 | 28 |
| END_ZONE_FADE_RIGHT | GO | 0.664 | 0.637 | 18 |

### ICC Reliability

8 features have ICC > 0.5 with CIs not crossing zero, concentrated in GAUNTLET_DRILL (5 features) and WHEEL_ROUTE_LEFT (2 features).

### TERI Condition Status

TERI (Tight End Route Intelligence) requires 6 conditions. Current status: **4/6 MET — NOT CONSTRUCTED**.

| Condition | Status | Evidence |
|-----------|--------|----------|
| c1 ICC reliability | MET | 8 features ICC > 0.5, CI not crossing 0 |
| c2 Drill-route mapping | MET | 6 Strong Matches with paired CI |
| c3 Year stability | NOT MET | 12/36 EQUIVALENT (need ≥50%) |
| c4 Model performance | MET | Route-level M4 R²=0.222 > 0 |
| c5 Incremental value | NOT MET | Player-level C vs A: ΔR²=-1.306 (linear, Wilcoxon p=0.0112), ΔR²=-1.394 (ridge, Wilcoxon p=0.0039); ΔR² < 0.02 threshold |
| c6 Sample size | MET | 24 players (≥30 routes + valid sep), 6,983 separation observations |

Note: c6 uses 24 players meeting the formal threshold (≥30 routes AND valid separation mean), distinct from the 23-player common model sample and the 32-player route-level sample.

---

## Key Findings

1. **Route context is the primary predictor of separation** (M4 R²=0.222). Route type, cushion, coverage scheme, and season collectively explain ~22% of separation variance.

2. **Combine features do NOT add predictive value** at either level. Both route-level ΔR² (all negative) and player-level C vs A ΔR² (all strongly negative) confirm this. This negative finding is robust across all comparisons.

3. **Player-level prediction is not feasible** with 23 players. All 12 model variants produce negative R², indicating severe overfitting with high-dimensional features on small samples.

4. **Drill-to-route geometric similarity is heuristic**, validated internally via paired bootstrap but not externally. 6 Strong Matches found, but this does not imply predictive utility.

5. **ICC reliability is partially established** — 8 features meet the threshold, but reliability is concentrated in GAUNTLET_DRILL.

6. **Year stability is insufficient** — only 33.3% of feature-drill combinations pass TOST equivalence testing.

7. **TERI remains unconstructed** — 4/6 conditions met. The missing conditions (year stability and incremental value) reflect fundamental data limitations, not methodological gaps.

---

## Limitations

- **Small sample**: 33 TEs with both Combine and NFL data; 23-24 with sufficient routes for player-level analysis
- **ICC with only 2 repeats**: Most players have exactly 2 measurements per drill
- **Negative R² at player level**: Cannot distinguish "no signal" from "signal obscured by small sample"
- **Associative, not causal**: All findings are correlations
- **TERI incomplete**: 2/6 conditions unmet — TERI should not be treated as a validated composite metric
- **Heuristic mapping**: Drill-to-route similarity is internally validated only, not externally
- **Feature high-dimensionality**: 100+ Skill Drill features with 23 players creates severe overfitting risk

---

## Reproducibility

All code is available at: https://github.com/PengYanBen/NFLBigDataBowl2027

- Branch: `phase3-final-acceptance-fixes`
- Random seed: 42
- All unit tests pass (70 Phase 2 + Phase 3 tests)
- Manifest with SHA256 hashes for all output files
- LOPO-CV with per-fold independent preprocessing (no data leakage)

---

## Conclusion

NFL Combine data — both traditional metrics and Skill Drill sensor data — does not provide incremental predictive value for TE route separation beyond what route context (route type, cushion, coverage, season) already captures. This is a robust negative finding across all model comparisons at both route and player levels. The primary predictor of separation is route context, not athletic measurables. While drill-to-route geometric similarity shows internal promise and some Skill Drill features demonstrate test-retest reliability, these properties do not translate into predictive utility for NFL route performance. The TERI composite metric remains unconstructed due to insufficient year stability and lack of incremental value.
