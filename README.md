# Can Combine Data Predict Tight End Route Separation?

> NFL BDB 2027 TE Data Audit — NFL Big Data Bowl 2027 competition entry

This study investigates whether NFL Combine sensor tracking data can explain or predict Tight End route separation in NFL games.

## Research Question

To what extent can NFL Combine metrics and Skill Drill sensor data explain or predict Tight End route creation ability (separation) in NFL games?

## Data

- **33 TEs** with both Combine results and NFL tracking data
- **Combine Skill Drills**: 9 drill types (6 route-specific, 3 non-route-specific), 41 TEs with sensor tracking
- **NFL Routes**: 7,224 route observations, 6,999 passing quality control
- **Route-level analysis sample**: 6,527 plays with separation data from 32 players
- **Player-level analysis sample**: 23 players (common sample for all 12 model variants)

## Methods

- **Feature Engineering**: 10 kinematic features from Savitzky-Golay smoothed tracking frames (init_accel, peak_speed, time_to_peak, speed_loss, max_dir_change, reaccel_time, path_length, path_efficiency, duration, accel_recovery)
- **ICC(1,1)**: Test-retest reliability with Shrout & Fleiss (1979) CI
- **TOST Equivalence Testing**: Year-stability comparison with 10% equivalence bound
- **Drill-to-Route Mapping**: Player-paired bootstrap (1000 iterations) with CI-based classification
- **LOPO-CV**: Leave-One-Player-Out cross-validation with per-fold independent preprocessing

## Key Results

| Finding | Value |
|---------|-------|
| Best route-level model (M4) R² | 0.222 |
| Player-level models | All 12 variants negative R² (best: -0.107) |
| Traditional Combine incremental value | ΔR² = -0.008 (does NOT add value) |
| Skill Drill incremental value | ΔR² = -0.061 (does NOT add value) |
| TERI condition status | 4/6 MET — NOT CONSTRUCTED |

**Core negative finding**: NFL Combine data — both traditional metrics and Skill Drill sensor data — does not provide incremental predictive value for TE route separation beyond what route context already captures.

## Directory Structure

```
.
├── notebooks/          # Final Kaggle Notebook
├── src/                # Source code
│   ├── stats_utils.py              # Statistical utilities (ICC, TOST, LOPO-CV)
│   ├── phase2_feature_engineering.py  # Feature extraction implementation
│   ├── phase3_unified_results.py   # Unified results generation
│   ├── fix_notebook.py             # Notebook patching tool
│   ├── regenerate_hotfix_products.py # Product regeneration tool
│   └── regenerate_manifest.py      # Manifest regeneration tool
├── tests/              # Unit tests
├── outputs/
│   ├── figures/        # 8 publication figures (PNG)
│   ├── tables/         # Research result CSVs and verified outputs
│   └── manifest.json   # Deliverable manifest with SHA256 hashes
├── reports/
│   └── COMPETITION_WRITEUP.md  # Final competition writeup
├── audit_outputs/      # Data audit CSVs
├── data/processed/     # Processed intermediate data
├── archive/            # Historical research files (Phase 2/3 notebooks, reports)
├── LICENSE             # Apache 2.0
└── .gitignore
```

## Reproduction

1. **Kaggle Notebook** (recommended): Run directly on Kaggle with the NFL Big Data Bowl 2027 competition dataset attached.
   - Public Notebook: https://www.kaggle.com/code/pennyben/nfl-bdb-2027-te-combine-to-separation
2. **Local reproduction**: Clone this repo, download competition data from Kaggle, and run the notebook with `DATA` path pointing to the local data directory.
3. Random seed: 42. LOPO-CV with per-fold independent preprocessing (no data leakage).

## Links

- **Kaggle Notebook**: https://www.kaggle.com/code/pennyben/nfl-bdb-2027-te-combine-to-separation
- **Kaggle Writeup**: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/new-writeup-1797578175753
- **GitHub Repository**: https://github.com/PengYanBen/NFLBigDataBowl2027
- **Competition**: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027

## License

Apache 2.0 (see [LICENSE](LICENSE), matching the Kaggle Notebook license)
