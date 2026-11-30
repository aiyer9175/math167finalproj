# Decisions log

Every judgment call that departs from or fills a gap in the spec, with a one-line reason. Feeds paper §4 and Q&A prep.

| # | Date | Decision | Reason |
|---|---|---|---|
| 1 | 2026-11-30 | Exclude the 2024 Seoul and 2025 Tokyo regular-season games (config start dates 3/28/2024, 3/27/2025). | Negligible sample (2 games/season, <0.1% of pitches); neutral foreign parks played about a week before every other team's opener, right out of spring training. |
| 2 | 2026-11-30 | Bat-speed reference = each batter's own median **in the season being labeled** (also in the estimate-2024 → check-2025 run). | Players change bat speed between seasons; a prior-season median would mislabel them. Limitation: changes within a season still share one median. |
| 3 | 2026-11-30 | Accept that 2024 has no bat speed before about 4/2 (first ~5 days); those swings are dropped and logged with the missing-bat-speed drops. | Bat tracking was not published for those days; negligible share of the season. |
| 4 | 2026-11-30 | Drop `automatic_ball` / `automatic_strike` explicitly and log them. | Pitch-clock violations, not pitches (~0.3% of rows); otherwise they would breach the 0.1% unmapped-description limit. |
| 5 | 2026-11-30 | Add 2026 as a robustness / check season; 2025 remains the main estimation season. | Most recent complete season. 2026 introduced ABS challenges, which can change called-pitch outcomes, so it is used as a check rather than mixed into estimation; also motivates the ABS future-work slide. |
| 7 | 2026-11-30 | 2026 season window = 3/25 (single opening-night game) through 9/27. | First and last `game_type == "R"` dates in Statcast; spring training before, postseason after. |
| 8 | 2026-11-30 | 2026 ABS-challenged pitches cannot be identified; called pitches use the final (post-challenge) call. | Statcast has no new description value or column for challenges in 2026. Noted as a limitation of the 2026 check. |
| 9 | 2026-11-30 | No second baseline from the original "sit fastball / sit breaking / sit offspeed" matrix (§4.7 optional item). | Team judged it not useful; the pooled single-matrix baseline remains. |
| 6 | 2026-11-30 | Raw Statcast data is not committed to the (public) repo; only code and aggregate outputs. | Size (100+ MB per season) and MLB data redistribution terms. `run_all.py` re-pulls it. |
