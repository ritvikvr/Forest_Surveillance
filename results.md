# Evaluation Results (Generated from `results/episodes.csv`)

## 1. Overall Summary (All 1,500 Episodes)

| Method | Area (m²) | Energy/m² (J/m²) | Recall | Alert Delivery | Stranded Rate (95% Wilson CI) | Failed Landings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ground_only` | 96377.2 | 2.15 | 0.414 | 0.507 | 0.000 [0.000, 0.013] | 0.00 |
| `aerial_smart` | 1509.5 | 451.22 | 0.059 | 0.669 | 0.000 [0.000, 0.013] | 7.78 |
| `heuristic_hybrid` | 89688.1 | 6.95 | 0.390 | 0.536 | 0.000 [0.000, 0.013] | 2.03 |
| `proposed` | 83069.4 | 8.92 | 0.379 | 0.620 | 0.127 [0.094, 0.169] | 3.42 |
| `oracle` | 76284.7 | 15.91 | 0.357 | 0.651 | 0.087 [0.060, 0.124] | 4.43 |

## 2. Paired Comparisons (`proposed` vs `heuristic_hybrid`)

- **Overall Area:** -6618.7 m² (95% CI [-7982.6, -5330.7]), W/T/L=25/0/275, Holm p=3.861e-41 (significant)
- **Low River Area:** -4827.3 m² (95% CI [-7123.0, -2411.7]), W/T/L=9/0/91, Holm p=1.995e-12 (significant)
- **Medium River Area:** -7575.3 m² (95% CI [-10139.1, -5531.8]), W/T/L=6/0/94, Holm p=1.877e-16 (significant)
- **High River Area:** -7453.5 m² (95% CI [-9912.8, -5402.7]), W/T/L=10/0/90, Holm p=1.14e-15 (significant)

## 3. Limitations

- Power numbers beyond the Skater anchors (226 W / 32 W / 9 W) are assumed.
- `p_detect.csv` is distilled from LLVIP/BIRDSAI/FLAME 3 (domain gap to dense forest).
- 2.5D grid abstracts away 3D flight dynamics and sub-cell tree-gap collisions.
- LoRa parameters (n=2.34, 5–9 dB canopy loss) come from one oil-palm study.
