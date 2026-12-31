# Hybrid Ground–Aerial Forest Surveillance

Simulation, energy-aware mode-switching planner, perception abstraction (`p_detect.csv`), LoRaWAN EU868/IN865 telemetry, and statistical evaluation pipeline for hybrid ground–aerial forest surveillance.

## Project Structure
- `configs/params.yaml` — Global simulation, energy, planner, LoRa, and evaluation parameters.
- `sim/` — 2.5D forest world (`world.py`), energy model (`energy.py`), robot state (`robot.py`), A\* + mode-switching planner (`planner.py`), LOS + `p_detect` sensing (`sensing.py`), and LoRaWAN link budget (`link.py`).
- `colab/train_detectors.ipynb` — Google Colab YOLOv8-nano training & `p_detect.csv` export.
- `experiments/` — Paired Monte Carlo runner (`run_mc.py`), statistical analysis (`analyze.py`), long-range hop-to-report test (`long_range_test.py`), sensitivity analysis (`sensitivity.py`), decision-map check (`check_map.py`), and animation/plot generators (`plot_results.py`, `make_videos.py`).
- `tests/test_all.py` — `pytest` unit test suite.
- `results/` — Generated CSVs, figures, and 2D/3D simulation GIFs.

## Quick Start
```bash
python3 -m venv .venv
.venv/bin/python3 -m pip install numpy scipy pyyaml matplotlib pytest python-docx
PYTHONPATH=. .venv/bin/python3 -m pytest -v tests/test_all.py
PYTHONPATH=. .venv/bin/python3 experiments/run_mc.py --config configs/params.yaml --n-seeds 50 --out results/episodes.csv
PYTHONPATH=. .venv/bin/python3 experiments/analyze.py --input results/episodes.csv --out-md results.md
```
