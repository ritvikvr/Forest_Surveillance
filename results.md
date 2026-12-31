# Evaluation Results (Generated from `results/episodes.csv`)

## 1. Overall Summary (All 1,500 Episodes)

| Method | Area (m²) | Energy/m² (J/m²) | Recall | Alert Delivery | Stranded Rate (95% Wilson CI) | Failed Landings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ground_only` | 96377.2 | 2.15 | 0.414 | 0.507 | 0.000 [0.000, 0.013] | 0.00 |
| `aerial_smart` | 1509.5 | 451.22 | 0.059 | 0.669 | 0.000 [0.000, 0.013] | 7.78 |
| `heuristic_hybrid` | 89688.1 | 6.95 | 0.390 | 0.536 | 0.000 [0.000, 0.013] | 2.03 |
| `proposed` | 88363.6 | 7.67 | 0.387 | 0.537 | 0.023 [0.011, 0.047] | 2.54 |
| `oracle` | 80985.8 | 14.75 | 0.368 | 0.590 | 0.017 [0.007, 0.038] | 3.30 |

## 2. Paired Comparisons (`proposed` vs `heuristic_hybrid`)

- **Overall Area:** -1324.5 m² (95% CI [-2530.9, -274.0]), W/T/L=137/12/151, Holm p=0.2371 (not significant)
- **Low River Area:** +669.7 m² (95% CI [-393.3, +2094.0]), W/T/L=48/4/48, Holm p=0.5811 (not significant)
- **Medium River Area:** -1870.2 m² (95% CI [-4161.9, -274.8]), W/T/L=44/3/53, Holm p=0.2534 (not significant)
- **High River Area:** -2772.9 m² (95% CI [-5472.0, -628.5]), W/T/L=45/5/50, Holm p=0.1748 (not significant)

## 3. Limitations

- Power numbers beyond the Skater anchors (226 W / 32 W / 9 W) are assumed.
- `p_detect.csv` is distilled from LLVIP/BIRDSAI/FLAME 3 (domain gap to dense forest).
- 2.5D grid abstracts away 3D flight dynamics and sub-cell tree-gap collisions.
- LoRa parameters (n=2.34, 5–9 dB canopy loss) come from one oil-palm study.
