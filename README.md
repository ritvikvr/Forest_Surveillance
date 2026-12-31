# Hybrid Ground–Aerial Forest Surveillance

A reproducible 2.5D simulation, energy-aware mode-switching planner, occlusion-aware perception abstraction (`p_detect.csv`), LoRaWAN (EU868/IN865) link-budget co-simulator, and paired Monte Carlo evaluation suite for hybrid ground–aerial forest surveillance.

## Overview & Key Contributions
1. **Coupled Mobility–Perception–Telemetry Co-Simulation:** Integrates a 2.5D forest environment (elevation, steepest-descent rivers, Poisson-disk tree trunks, canopy density, and dynamic threats) with energy-weighted A\* ground planning, aerial hopping, and LoRaWAN store-and-forward alerting.
2. **Energy-Aware Mode-Switching:** Evaluates ground detours vs. aerial hops using Skater-anchored power parameters ($226\text{ W}$ flight, $32\text{ W}$ ground, $19\text{ W}$ compute/standby), hysteresis margin, post-flight lock-out, canopy-dependent landing risk, and position-dependent return-to-charger reserve ($E_{\text{return}}$).
3. **Sim-to-Real Perception Abstraction:** Distills YOLOv8-nano (RGB, thermal, late fusion) validation metrics across synthetic canopy occlusion bins ($0\%, 25\%, 50\%, 75\%$) into `data/p_detect.csv` with linear interpolation.
4. **Long-Range Hop-to-Report Analysis:** Demonstrates under ITU-R P.833 saturating vegetation loss ($A_m = 25\text{ dB}$) over $0.5\text{–}10\text{ km}$ that conditional aerial takeoff (`takeoff_if_poor`) increases 5-minute alert delivery by **$+0.414$** (95% CI $[+0.391, +0.437]$) over ground store-and-forward while saving $8{,}960\text{ J}$ per episode compared to unconditional takeoff.

## Repository Structure
```text
forest-hybrid/
├── configs/params.yaml            # Global simulation, robot, LoRa, and evaluation parameters
├── sim/
│   ├── world.py                   # 2.5D forest generator, threats, Bresenham LOS, isolated RNGs
│   ├── energy.py                  # Skater-anchored ground/aerial/transition power model
│   ├── robot.py                   # Robot state, sensed_cells coverage, safety margins
│   ├── planner.py                 # Energy-weighted A* + ground/aerial/hybrid/oracle planners
│   ├── sensing.py                 # LOS map reveal + interpolated p_detect.csv lookup
│   └── link.py                    # LoRaWAN EU868/IN865 link budget (linear & ITU-R P.833)
├── colab/train_detectors.ipynb    # Google Colab YOLOv8-nano training & p_detect.csv export
├── data/p_detect.csv              # Measured/interpolated detection probability table
├── experiments/
│   ├── run_mc.py                  # 1,500-episode paired Monte Carlo runner
│   ├── analyze.py                 # Wilson CIs, paired-bootstrap CIs, Wilcoxon + Holm -> results.md
│   ├── long_range_test.py         # 0.5–10 km hop-to-report evaluation (seeds 200–299)
│   ├── sensitivity.py             # One-factor-at-a-time sensitivity analysis
│   ├── check_map.py               # Analytic decision map vs. simulation verification
│   ├── plot_results.py            # Publication figures (PNG)
│   └── make_videos.py             # 2D and 3D proof-of-work trajectory animations (GIF)
├── tests/test_all.py              # pytest unit test suite
├── results/                       # Generated CSVs, figures, and animations
├── Methodology_and_Results.docx   # Full methodology & results write-up with embedded figures
├── CHANGELOG.md                   # Engineering audit & bug-fix log
└── hypotheses.md                  # Pre-registered hypotheses & stop rules
```

## Quick Start
```bash
python3 -m venv .venv
.venv/bin/python3 -m pip install numpy scipy pyyaml matplotlib pytest python-docx

# Run unit tests
PYTHONPATH=. .venv/bin/python3 -m pytest -v tests/test_all.py

# Run full 1,500-episode paired Monte Carlo & statistical analysis
PYTHONPATH=. .venv/bin/python3 experiments/run_mc.py --config configs/params.yaml --n-seeds 50 --out results/episodes.csv
PYTHONPATH=. .venv/bin/python3 experiments/analyze.py --input results/episodes.csv --out-md results.md
```
