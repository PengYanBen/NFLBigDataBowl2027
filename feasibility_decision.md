# FEASIBILITY DECISION — TE Route Separation Study

**Date:** 2026-12-18  
**Project:** NFL Big Data Bowl 2027  
**Research Direction:** Beyond the 40-Yard Dash: Uncovering the Movement Signatures Behind NFL Tight End Route Separation

---

## Decision: **GO** ✅

Data is sufficient to proceed to Phase 2 (feature engineering and modeling).

---

## Condition Evaluation

| ID | Condition | Threshold | Actual | Pass? |
|----|-----------|-----------|--------|-------|
| A | ≥15 TE with both Combine + NFL data | 15 | 33 | ✅ GO |
| B | Sufficient routes + separation samples | — | 7,224 sep / 33 TE / 12 route types | ✅ GO |
| C | Reliable kinematic metrics | — | 3-cone: 18 TE, Skill drills: 41 TE | ✅ GO |
| D | No systematic year-level differences | min ≥10/year | 2023:13, 2024:13, 2025:16 (min=13) | ✅ GO |
| E | Controllable variables (route, cushion, coverage) | — | 12 routes, 5,774 cushion, 7,221 coverage | ✅ GO |

---

## Key Numbers

- **42 TE players** in dataset (2023: 13, 2024: 13, 2025: 16)
- **33 TE** with both Combine tracking + NFL REG game data (78.6% match rate)
- **7,224 separation observations** across 12 route types
- **36,858 combine tracking frames** for TE players
- **41/42 TE** have SKILL_DRILLS_TE data (97.6% coverage)
- **18/42 TE** have THREE_CONE_DRILL data (42.9% coverage)
- **Zero duplicate join keys** — clean data associations
- **10Hz sampling** at both Combine and NFL level

---

## Critical Caveats

1. **3-cone coverage gap (42.9%)** — Cannot rely on 3-cone as sole kinematic feature. Must use SKILL_DRILLS_TE route-specific drills as primary combine feature source.
2. **4 TE with no NFL data** — Exclude from NFL-side analysis (Leonard Taylor, Gavin Bartholomew, Jake Briningstool, Jalin Conyers).
3. **1 TE with only 1 valid NFL play** — Apply minimum-play threshold (≥30 plays recommended) for modeling inclusion.
4. **Separation null rate 12.3%** — Requires explicit handling strategy (imputation or exclusion).
5. **2023 season has fewer TE plays (1,027)** vs 2024 (2,865) and 2025 (4,350) — 2023 TEs have less NFL data, may bias cross-year comparisons.

---

## Approved Next Phase

**Phase 2: Feature Engineering & Modeling**

1. Extract combine-level movement signatures from SKILL_DRILLS_TE route-specific drills
2. Map combine drill routes → NFL route_ran categories
3. Build mixed-effects model: separation ~ combine_metrics + (1|TE) + route_ran + cushion + coverage
4. Apply ≥30 NFL plays threshold for TE inclusion
5. Use SKILL_DRILLS_TE as primary combine feature (97.6% coverage), supplement with 3-cone/short-shuttle where available
