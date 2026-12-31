# Pre-Registered Hypotheses (Seeds 0–49 Evaluation)

- **H1 (Safety / Safe-Return Guarantee):** `proposed` achieves `stranded == 0` across all 1,500 evaluation episodes, whereas `heuristic_hybrid` (fixed 20% reserve) exhibits a non-zero stranding rate.
- **H2 (Energy per Area):** `proposed` achieves lower `energy_per_m2` (positive energy saved vs. `heuristic_hybrid`) on high-river maps.
- **H3 (Threat Recall on High-River Maps):** `proposed` achieves higher `threat_recall` than `ground_only` on high-river maps.
- **H4 (Alert Delivery):** `proposed` achieves higher `alert_delivery_rate` than `heuristic_hybrid` on high-river maps.

## Long-Range Hop-to-Report Test (Added After First Results)
- **Settings:** `SF = 9` (EU868 mid-range, 115 B limit), `G = 9.0 dB` (aerial height gain), ITU-R P.833 ($A_m = 25\text{ dB}$).
- **Scenario:** Alerts at `0.5–10 km` from base (near + far).
- **Stop Rule:** Proceed to seeds `200–299` iff `takeoff_if_poor` beats `ground_sf` on 5-min delivery by $\ge 0.05$ (95% CI excludes 0) AND uses less energy than `always_takeoff` at delivery within $0.02$.

## Analytic Decision Map vs. Simulation Check
- **Predicted helpful:** ground mean margin $< 0$ and airborne mean margin $\ge 0$.
- **Simulated helpful:** paired gain (`takeoff_if_poor` $-$ `ground_sf`) $\ge 0.05$ AND 95% paired-bootstrap CI $> 0$.
