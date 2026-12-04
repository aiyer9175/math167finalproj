# Paper facts

Numbers and bullet facts, organized by paper section, for writing the paper. No prose: the paper is the team's.
Sources: `RESULTS.md` (all tables), `DECISIONS.md` (reasoning, numbered #), `outputs/tables/`, `outputs/figures/`.
Main model: 2025 regular season, about 704k pitches; batter take/swing x pitcher zone/chase in each of 12 counts.

## B1. Main result: how close real players are to equilibrium

- Two measures (#33):
  - strategy distance: equilibrium vs observed mix;
  - payoff distance: exploitability, in runs per 100 pitches a best responder gains against the league's actual habits.
- Blind model (p = 0.5, the original):
  - equilibrium out-of-zone share 56.6% vs observed 49.5% (pitch-weighted); bootstrap gap 6.7-7.8 points;
  - batter exploitability 1.22, pitcher 0.55 runs per 100 pitches.
- Exploitability is concentrated at 3 balls: batter gain 5.8 (3-0), 9.0 (3-1), 6.8 (3-2) vs 0.3-1.0 elsewhere.
- At the calibrated read p* = 0.69 (headline, #28-30):
  - equilibrium out-of-zone 44.5% vs observed 49.5%; bootstrap gap -5.2 to +0.2 points; equilibrium below observed in 86% of resamples;
  - without the 3-ball counts: 47.6% vs 50.4% (gap -2.8 points; blind: 59.9% vs 50.4%, +9.6);
  - batter exploitability 0.71, pitcher 0.31.
  - Wording: the blind model's "pitchers should chase more" gap disappears once batters read; not a definite sign flip (the 0-1 regime switch at p ~ 0.685 sits inside p*'s interval).
- The pitcher's mix was not used to fit p*, and it crosses the observed mix at p ~ 0.68, next to p* (an independent agreement).
- Figures: fig2 (eq vs observed), fig3 (exploitability), fig13 (reading sweep).

## B2. Method

- Data and seasons (#36): MLB Statcast regular seasons, never pooled.
  - 2025 (main): model, reading extension, baseline, situations. Most recent full season before ABS challenges.
  - 2024: out-of-sample check (estimate 2024, check 2025).
  - 2026 (ABS season): robustness checks and the type-vs-type games (types defined from 2025 behavior).
  - Each season uses its own FanGraphs constants for the run scale.
- Shapley stochastic game: states = 12 counts; zero-sum 2x2 stage game in each; outcomes ball, called strike, whiff, foul, in play, HBP.
- Payoff: runs above average per PA, from the batter's side.
  - Walk +0.307, HBP +0.332, strikeout -0.254 (2025 FanGraphs constants: lg wOBA .313, scale 1.232).
  - Ball in play: (xwOBA - .313) / 1.232.
  - Not delta_run_exp: it already contains the change in count value, so it would count it twice.
- Backward induction over states, not paths:
  - a count's value depends only on the count (Markov), and stationary strategies are optimal (Shapley);
  - counts only move forward, so solve 3-2 back to 0-0.
- Two-strike foul loop: v = Val(A0 + vF), solved by bisection (Val is monotone in v, slope < 1).
- All equilibria: LP min/max probability ranges; unique in 12/12 counts; no saddle points in the main model.
- Worked example 0-2: matrix entries -0.217, -0.135, -0.089, -0.166 (`worked_example_0-2.csv`); closed-form formulas match the LP (`closed_form_check.csv`).
- Hand-solved toy at-bat test: `test_count_game.py::test_toy_at_bat_matches_hand_solution`.
- Reading extension (#28-29):
  - read right with probability p; plans (action if read zone, action if read chase); 4x2 per count;
  - Mario and Andrew's `full_game`, imported unchanged;
  - report P(swing | read zone) and P(swing | read chase) (Kuhn);
  - p and 1 - p give the same game.
  - General form. Each count's 2x2 (batter's view; entries include the value of the next count; at two strikes they depend on the count's own value through the foul loop):

    | | zone | chase |
    |---|---|---|
    | take | a | b |
    | swing | c | d |

    The 4x2 with a read right with probability p; rows are plans (action if the read says zone / action if it says chase):

    | plan | vs zone | vs chase |
    |---|---|---|
    | take / take | a | b |
    | take / swing | p·a + (1-p)·c | (1-p)·b + p·d |
    | swing / take | p·c + (1-p)·a | (1-p)·d + p·b |
    | swing / swing | c | d |

  - Checks: at p = 0.5 the middle rows are 50/50 blends of take and swing, so the game reduces to the 2x2; at p = 1, swing / take is [c, b] (swing at every strike, take every ball); p -> 1 - p swaps the middle rows.
  - The construction is linear in (a, b, c, d), so the foul loop is solved the same way as in the 2x2.
  - Mario and Andrew's `full_game` orders rows swing-first (S, T); ours are take-first. Same math (`tests/test_site.py` checks it); take plan names from this table.

## B3. The 3-0 puzzle and the 3-ball counts (#32)

| | 3-0 blind | 3-0 at p* | 3-0 observed | 3-1 blind | 3-1 at p* | 3-1 observed |
|---|---|---|---|---|---|---|
| swing | 78% | 89% | 8% | 84% | 93% | 54% |
| pitcher out of zone | 13% | 6% | 37% | 7% | 2% | 37% |

- Equilibrium walk rate 1.0% (blind) / 0.5% (p*) vs 8.2% actual.
- Reading does not fix it: the best p at 3-0 and 3-1 is 0.5.
- Walk check (`reading_walk_check.csv`), walk rate from 0-0:

| | blind | p* |
|---|---|---|
| equilibrium everywhere | 1.0% | 0.5% |
| real pitchers at 3 balls, equilibrium elsewhere | 1.4% | 1.1% |
| real pitchers and batters at 3 balls, equilibrium elsewhere | 4.0% | 3.0% |
| real play everywhere (actual) | 8.2% | 8.2% |

- PAs reaching a 3-ball count: 20% real vs 10.8% (blind) / 8.5% (p*) in equilibrium.
- So the missing walks have two similar-sized parts: half as many PAs reach 3 balls (equilibrium batters swing more, pitchers throw fewer balls earlier), and equilibrium play at 3 balls rarely converts them. Pitcher command at 3 balls alone barely helps (the equilibrium batter keeps swinging at chase pitches).
- The estimated game itself is not the problem: fed real behavior in every count, it reproduces 8.2% walks and 22.5% strikeouts (#21).
- Likely cause: command. Statcast records where the pitch landed, not where it was aimed. At 3-0, 37% of pitches miss the zone; with the bases loaded and 2 out (a ball forces in a run), 30% still miss (76 pitches).
- Revealed league command from 3-0: 63% of pitches land in the zone when (presumably) aimed there.
- 3-2 swing on zone pitches matches: 91% at p* vs 89% observed.
- 3-ball counts are about 9% of pitches.

## B4. Reading extension results (#30-31)

- p* = 0.691; bootstrap 90% interval 0.683-0.702.
- Same p* from other fits: without 3-0/3-1 0.696; best response to observed pitchers 0.69.
- Fit RMSE of swing rates: 0.242 (blind) -> 0.173 (p*).
- Validation (not fitted):

| | blind | p* | actual |
|---|---|---|---|
| 0-0 value | -0.068 | -0.028 | +0.003 |
| strikeout rate | 35.4% | 25.8% | 22.4% |
| walk rate | 1.0% | 0.5% | 8.2% |
| count-value correlation | 0.997 | 0.982 | |

- 0-0 value equals the actual value at p ~ 0.85.
- Swing rates (pitch-weighted), p* vs observed:
  - on zone pitches 73% vs 67%;
  - on chase pitches 40% vs 28%.
- Lower bound on p from real swing rates (#37): the exact bound is 0.73-0.84 by count, above p* in every count (0-0 0.74; two-strike counts 0.83-0.84).
  - The zone/chase gap alone gives only 0.54-0.77; the binding limit is that real batters swing too little at chase pitches relative to zone pitches for a reader at p*.
  - So p* is a best fit, not a read that reproduces real swings; real batters read better than p* (consistent with the 0-0 value matching at p ~ 0.85).
- Per-count best p: 0.57-0.82 for nine counts; 0.5 at 3-0 and 3-1; 0.94 at 3-2.
- Pitcher exploitability at p = 0.5 is -0.61: real batters beat any blind batter, direct evidence of reading.
- Kuhn: behavior strategies were unique in every count; plan mixes need not be.

## B5. What we tried first and why it failed (#18, #34)

- Original 3x4: batter take / controlled swing / max swing x pitcher FB zone / BR zone / OS zone / chase.
  - Controlled swings never used (dominated; they whiff more than max swings even on chase pitches, 54% vs 50% at 0-0).
  - In-zone mix went all-in on one pitch type: offspeed 39% at 0-0 and 95% at 3-0 (observed ~4% and ~1%).
  - Fit: exploitability 1.91 / 1.42 vs 1.22 / 0.55 for the 2x2; value correlation 0.987 vs 0.997.
- Theorem: in a 2 x n zero-sum game the column player has an optimal strategy using at most 2 columns.
  - So any take/swing x pitch-type model predicts at most 2 pitch categories per count.
  - 2x3 fastball/secondary/chase variant: drops one category in all 12 counts; 3-0 secondary in zone 94% vs 3% observed.
  - Mario and Andrew's pooled 2x4 (2024), solved: 75% fastball in zone, 25% outside, 0% breaking/offspeed.
- Pooled single-matrix baseline (ignores the count): equilibrium chase 17.8% (26.3% with delta_run_exp) vs 49.4% observed.

## B6. Count values (#15, #30)

- Model vs actual values: correlation 0.997, rank correlation 1.0.
- Level shifted down: 0-0 -0.068 vs +0.003; relative to 0-0, mean absolute difference 0.019.
- Model values by count: 0-0 -0.068; 0-2 -0.151; 3-0 +0.061; 3-2 -0.045.
- Explanation: the blind batter is worse off everywhere. At p* the level gap shrinks (0-0 -0.028), but the shape gets slightly worse (0.982).
- Figure: fig4.

## B7. Robustness, situations, types

- Robustness (#23): 17 variants (seasons, platoon, shrinkage, valuation, game state, action schemes).
  - Equilibrium out-of-zone above observed in every variant except the waste split.
- ABS (2026):
  - observed out-of-zone 49.5% (2025) -> 52.5% (2026);
  - 2025 model vs 2026 reality: gap 3.9 points;
  - 2026-only model: 60.0% vs 52.5%;
  - challenges not identifiable (#8).
- Situations (RE24):
  - walk/strikeout values: all states +0.342/-0.272; bases loaded 2 out +0.984/-0.751; runner on 3rd <2 out +0.319/-0.523 (1,606 PAs).
  - Bases loaded 2 out: 3-0 equilibrium swing 92%, chase 1%; 3-1 saddle point (zone, take). Observed 3-0 swing 4%, out of zone 30%.
- Types (#25-26, #35):
  - 4 batter x 7 pitcher types; types from 2025, games on 2026 pitches.
  - Stability 2025 -> 2026: 65% of batters, 54% of pitchers keep their type.
  - Whiff ability dominates: bat-missers -0.08 to -0.09 per PA, contact pitchers -0.04 to -0.06.
  - At p* (same read for every type, #38): every 0-0 value rises (mean -0.072 blind -> -0.036); the ordering is mostly kept (rank correlation 0.94 across the 28 games).
    - Bat-missing pitcher types -0.059 to -0.027, contact types -0.049 to -0.012: pitcher whiff still matters most, but the ranges overlap.
    - Batter types barely differ on average (-0.033 to -0.041 at p*; selective attackers lowest in both versions).
  - Example batters (stable in both seasons, clear of the median): chaser, passive in zone: Luis Arráez, Nico Hoerner; free swinger: Cal Raleigh, Julio Rodríguez; patient: Geraldo Perdomo, Juan Soto; selective attacker: Bryan Reynolds, Dansby Swanson. Full lists in `type_definitions.csv`.

## Limitations (for the paper's limitations section)

- Markov in the count: no pitch-sequence memory; no times through the order.
- One symmetric read p; batter knows p. It cannot match both swing level and zone/chase pattern (#37).
- Perfect pitcher command: landed location treated as chosen (#32).
- Selection: cells conditioned on chosen actions (swings at chase pitches are the hittable-looking ones).
- ABS challenges not identifiable.
- Types are tendencies (65% / 54% stability).
- Future work: see the end of `DECISIONS.md`.
