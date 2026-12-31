# CHANGELOG

## v2.0 — Senior Engineering Audit & Fixes
1. **Oracle Dominance & RNG Pairing (`sim/world.py`, `sim/planner.py`):**
   - Fixed RNG sharing: spawned four independent `np.random.Generator` streams (`rng_world`, `rng_threats`, `rng_detect`, `rng_link`) from `np.random.SeedSequence(seed)` so map, threats, detection draws, and LoRa shadowing are identical across all methods for a given seed.
   - Fixed `oracle` planner to use the exact `proposed` decision rule and safety constraints with full knowledge of the true map and zero GNSS drift.
2. **Coverage Metric (`sim/sensing.py`, `sim/robot.py`, `experiments/run_mc.py`):**
   - Fixed area coverage bug: previously `robot.visited` only marked the robot's center cell; now `robot.sensed_cells` marks all unique cells within line-of-sight sensor range (20 m ground, 40 m air).
3. **Aerial Baseline (`sim/planner.py`):**
   - Split `aerial_only` into `aerial_naive` and `aerial_smart` (valid landing zones only, fixed 20% return reserve, recharges at charger).
4. **Safety & Energy Metrics (`sim/robot.py`, `sim/planner.py`, `experiments/run_mc.py`):**
   - Added `stranded`, `min_battery_margin_j`, `energy_per_m2`, `time_in_air_frac`, `recharges`, and GNSS safety factor (`1.1`) in `E_return`.
5. **Perception & LoRa (`sim/sensing.py`, `sim/link.py`):**
   - Added linear interpolation across occlusion bins (`0, 25, 50, 75`) in `PerceptionModel.lookup` with loud failure on missing keys.
   - Added `EU868`/`IN865` payload-size assertions in `LoRaLink.__post_init__`.

## Step 2 Pre-Run Notes
- **(a) `ground_only` area (96,377 vs. 65,151 m²):** `96,377 m²` was from `max_s=7200 s` (2h multi-sortie) across all river densities; `65,151 m²` was from `max_s=1800 s` (30 min) on `high` river density.
- **(b) `oracle` area below `heuristic_hybrid`:** `oracle` uses `high_margin` + `steep_path` aerial hops, which drain battery 7× faster than ground rolling, forcing earlier returns.
- **(c) `proposed` 1.80 failed landings/episode:** `proposed` lands on valid cells (`C(x,y) < 0.5`) where `p_fail = 0.25 * C(x,y) > 0`.

## Step 2 Diagnosis
- **Linear canopy loss formula:** `L_veg = canopy_loss_db_per_cell * n_canopy_cells` grows without bound (e.g. >150 dB across 25+ canopy cells), making any `G <= 15 dB` ineffective.
- **Added ITU-R P.833 saturating vegetation loss:** `L_veg = A_m * (1 - exp(-d_v * gamma / A_m))` with `A_m = 25.0 dB`, `gamma = 0.45 dB/m` at 868 MHz, keeping `linear` as a second result.

## `drive_to_spot` Audit (Seeds 200–299 Rerun)
- **Bug fixed:** `drive_to_spot` previously added a flat `+1.5 dB` instead of recomputing `PL(max(1.0, d_m - 50.0))` after driving 50 m toward the base.

## Sensitivity Audit (`experiments/sensitivity.py`)
- **Bug 1 (`deadline_s` unused):** `eval_condition` accepted `deadline_s` but never used it (instant 3-retry check only).
- **Bug 2 (`reloc_m` unused):** `eval_condition` accepted `reloc_m` but did not evaluate `drive_to_spot`.
- **Poor-link threshold (`0.3–0.7`):** At the 10 discrete distances (`0.5–10 km`), `p_rx_gnd - sens` jumps across `[-1.57, +1.57]` dB between `1.56 km` and `2.61 km`, so all 3 thresholds classify the exact same 8/10 distances as poor.
- **`+0.377` vs `+0.383`:** Caused by `rng_link` draw-order difference (`sensitivity.py` alternated `ground_sf` and `takeoff_if_poor` inside one loop, whereas `long_range_test.py` ran each rule independently).
