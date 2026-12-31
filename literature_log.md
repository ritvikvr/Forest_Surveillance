# Literature Search Log (`2026-12-31`)

> [!NOTE]
> Searches were executed via `search_web` on `2026-12-31`. Because `search_web` does not expose exact database hit counts or paginated 50-result lists from IEEE Xplore / Google Scholar, hit counts are recorded as **Not exposed by search tool** (never invented), and full 50-result screening requires direct interactive access to IEEE Xplore / Google Scholar.

## 1. Search Table

| # | Database | Exact Query | Date | Filters | Total Hit Count |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | IEEE Xplore | `("hybrid aerial-ground" OR "air-ground robot") AND (communication OR LoRa) AND energy` | 2026-12-31 | `site:ieeexplore.ieee.org` | Not exposed by search tool |
| 2 | IEEE Xplore | `(UAV OR drone) AND (perch OR "intermittent flight" OR hop) AND retransmission AND energy` | 2026-12-31 | `site:ieeexplore.ieee.org` | Not exposed by search tool |
| 3 | IEEE Xplore | `("take-off" OR climb) AND ("link quality" OR LoRa) AND forest` | 2026-12-31 | `site:ieeexplore.ieee.org` | **0** (no matching documents) |
| 4 | IEEE Xplore | `"communication-aware" AND "mode switching" AND robot` | 2026-12-31 | `site:ieeexplore.ieee.org` | Not exposed by search tool |
| 5 | Web / Scholar | `"To go or not to go: on energy-aware and communication-aware robotic operation" Yan Mostofi "Cited by" OR MYCELIUM "2612.11671"` | 2026-12-31 | None | Not exposed by search tool |

## 2. Shortlist

1. **Yan, Y., & Mostofi, Y. (2014).** *"To Go or Not to Go: On Energy-aware and Communication-aware Robotic Operation."* *IEEE Transactions on Control of Network Systems*, vol. 1, no. 3, pp. 218–231. *(Abstract / summary only via search)*
   - **Robot type:** Mobile ground robot.
   - **Take-off / move decision:** Joint MILP co-optimization of motion vs. communication ("spend motion energy to seek out better communication spots").
   - **Hover vs. hops:** No (ground robot only).
   - **Landing risk:** No.
   - **Forest:** No (general probabilistic wireless fading).
   - **Measured or simulated:** Analytical + simulated.

## 3. Final Verdict

Based on the verified results, **no paper** in the screened results performs your exact comparison: a hybrid ground–aerial forest robot retrying a threat alert over LoRa, comparing **hovering** against **repeated take-off/land hops** while modeling **landing-failure risk**. Yan & Mostofi (2014) is the closest foundational work on movement-vs-communication energy trade-offs, but it considers a ground robot without aerial hopping or landing-failure risk.
