# Paper facts

Numbers and bullet facts, organized by paper section, for writing the paper. No prose: the paper is the team's.
Sources: `RESULTS.md` (all tables), `DECISIONS.md` (reasoning, numbered #), `outputs/tables/`, `outputs/figures/`.
Main model: the 4x2 reading game, 2025 regular season, about 704k pitches, 12 counts.

## The throughline

- Theme: the batter **perceives** the pitch before he swings, and the model puts a number on how well (#28, #39).
- How the model evolved:
  1. **3x4 by pitch type** (take / controlled / max swing x fastball / breaking / offspeed in zone / chase): collapsed onto one or two pitch types; the 2 x n theorem says it must (#18, #34).
  2. **Blind 2x2** (take / swing x zone / chase, simultaneous): fits the shape of count values (correlation 0.997), but the batter commits without seeing anything. It says pitchers should throw out of the zone more than they do (56.6% vs 49.5%), the batter is badly off (0-0 -0.068 vs actual +0.003; strikeouts 35% vs 22%), and real batters beat every blind batter (pitcher exploitability -0.61).
  3. **4x2 reading game** (Mario and Andrew): the batter gets a read of the location, right with probability p, and plans an action for each read. The blind 2x2 is the special case p = 0.5.
- One parameter spans the timing of the at-bat:
  - p = 0.5: simultaneous game (the read is noise); the blind 2x2.
  - p = 1: fully sequential game (the pitcher commits, the batter sees the location and responds).
  - Real batters sit in between: p\* = 0.69 (90% interval 0.68-0.70). The at-bat is neither simultaneous nor sequential; p\* says where it falls.
- What perception buys: at p\*, the "pitchers should chase more" gap closes (44.5% vs 49.5%), the 0-0 value and strikeout rate move most of the way to reality, and exploitability falls by about 40%.
- What perception does not explain: the 3-ball counts and walks, which point to pitcher command, the pitcher-side counterpart of the read (#32; future work).

## B1. The model: the reading game (#28-29)

- Shapley stochastic game: states are the 12 counts; in each, a zero-sum stage game; outcomes ball, called strike, whiff, foul, in play, HBP.
- Stage game (blind core). Each count's 2x2, batter's view; entries include the value of the next count (at two strikes they depend on the count's own value through the foul loop):

  | | zone | chase |
  |---|---|---|
  | take | a | b |
  | swing | c | d |

- The read: before acting, the batter sees a signal of the location, right with probability p. A plan is (action if the read says zone / action if it says chase). The 4x2 game:

  | plan | vs zone | vs chase |
  |---|---|---|
  | take / take | a | b |
  | take / swing | p·a + (1-p)·c | (1-p)·b + p·d |
  | swing / take | p·c + (1-p)·a | (1-p)·d + p·b |
  | swing / swing | c | d |

- Properties:
  - p = 0.5: the middle rows are 50/50 blends of take and swing, so the game is the blind 2x2.
  - p = 1: swing / take is [c, b] (swing at every strike, take every ball); the pitcher effectively moves first.
  - p and 1 - p give the same game (the middle rows swap); value rises with p for p >= 0.5 (a better read never hurts).
  - Linear in (a, b, c, d): the foul loop v = Val(A0 + vF) is solved the same way as in the 2x2 (bisection; Val is monotone in v, slope < 1).
  - Not a pure sequential game: the pitcher commits, the batter acts on a noisy observation. It is a game of imperfect information whose information quality is p.
- Strategies reported as behavior strategies (Kuhn): P(swing | read zone) = s_Z, P(swing | read chase) = s_C.
  - Swing rate on zone pitches = p·s_Z + (1-p)·s_C; on chase pitches = (1-p)·s_Z + p·s_C.
  - Behavior strategies unique in every count; plan mixes need not be.
- Backward induction over states, not paths: a count's value depends only on the count (Markov), stationary strategies are optimal (Shapley), and counts only move forward, so solve 3-2 back to 0-0.
- Implementation: Mario and Andrew's `full_game` imported unchanged. Their rows are swing-first (S, T); ours are take-first; same math (`tests/test_site.py`). Take plan names from the table above.

## B2. Data and estimation

- Data and seasons (#36): MLB Statcast regular seasons, never pooled.
  - 2025 (main): model, reading game, baseline, situations. Most recent full season before ABS challenges.
  - 2024: out-of-sample check (estimate 2024, check 2025).
  - 2026 (ABS season): robustness checks and the type-vs-type games (types defined from 2025 behavior).
  - Each season uses its own FanGraphs constants for the run scale.
- Payoff: runs above average per PA, from the batter's side.
  - Walk +0.307, HBP +0.332, strikeout -0.254 (2025 FanGraphs constants: lg wOBA .313, scale 1.232).
  - Ball in play: (xwOBA - .313) / 1.232.
  - Not delta_run_exp: it already contains the change in count value, so it would count it twice.
- Worked example 0-2 (blind core): matrix entries -0.217, -0.135, -0.089, -0.166 (`worked_example_0-2.csv`); closed-form 2x2 formulas match the LP (`closed_form_check.csv`).
- All equilibria of the blind core: LP min/max probability ranges; unique in 12/12 counts; no saddle points.
- Hand-solved toy at-bat test: `test_count_game.py::test_toy_at_bat_matches_hand_solution`.

## B3. Main result: measuring perception (#30-31, #37)

- p\* = 0.691; bootstrap 90% interval 0.683-0.702.
- Fit only to swing rates on zone and on chase pitches. Same p\* from other fits: without 3-0/3-1 0.696; best response to observed pitchers 0.69.
- Fit RMSE of swing rates: 0.242 (blind) -> 0.173 (p\*).
- Across the range of p (not fitted except p\*):

  | | p = 0.5 (simultaneous) | p\* = 0.69 | p = 0.85 | p = 1 (sequential) | actual |
  |---|---|---|---|---|---|
  | 0-0 value | -0.068 | -0.028 | +0.003 | +0.027 | +0.003 |
  | equilibrium out-of-zone | 56.6% | 44.5% | 36.8% | 0% | 49.5% |
  | strikeout rate | 35.4% | 25.8% | 17.2% | 9.5% | 22.4% |
  | walk rate | 1.0% | 0.5% | 0.1% | 0% | 8.2% |
  | swing-rate fit RMSE | 0.242 | 0.173 | 0.222 | 0.336 | |

- Count-value correlation with actual: 0.997 (blind), 0.982 (p\*).
- The pitcher's mix was not used to fit p\*, and it crosses the observed mix at p ~ 0.68, next to p\* (an independent agreement).
- Swing rates (pitch-weighted), p\* vs observed: on zone pitches 73% vs 67%; on chase pitches 40% vs 28%.
- Pitcher exploitability at p = 0.5 is -0.61: real batters, described by their swing rates on zone and chase pitches, do better than any blind batter could. Direct evidence that batters read the pitch.
- Lower bound on p from real swing rates (#37): 0.73-0.84 by count, above p\* in every count (0-0 0.74; two-strike counts 0.83-0.84).
  - The zone/chase gap alone gives only 0.54-0.77; the binding limit is that real batters swing too little at chase pitches relative to zone pitches for a reader at p\*.
  - So p\* is the best single fit, not a read that reproduces real swings; real batters' patterns imply a better read (consistent with the 0-0 value matching at p ~ 0.85).
- Per-count best p: 0.57-0.82 for nine counts; 0.5 at 3-0 and 3-1; 0.94 at 3-2.
- Figure: fig13 (the sweep over p).

## B4. How close real players are to equilibrium (#33)

- Two measures:
  - strategy distance: equilibrium vs observed mix;
  - payoff distance: exploitability, in runs per 100 pitches a best responder gains against the league's actual habits.
- Reading game at p\* (headline):
  - equilibrium out-of-zone 44.5% vs observed 49.5%; bootstrap gap -5.2 to +0.2 points; equilibrium below observed in 86% of resamples;
  - without the 3-ball counts: 47.6% vs 50.4% (gap -2.8 points);
  - batter exploitability 0.71, pitcher 0.31 runs per 100 pitches.
  - Wording: the blind model's "pitchers should chase more" gap disappears once batters read; not a definite sign flip (the 0-1 regime switch at p ~ 0.685 sits inside p\*'s interval).
- Blind core (p = 0.5), for contrast:
  - equilibrium out-of-zone 56.6% vs observed 49.5% (bootstrap gap 6.7-7.8 points); without the 3-ball counts 59.9% vs 50.4% (+9.6);
  - batter exploitability 1.22, pitcher 0.55.
- Exploitability is concentrated at 3 balls: blind batter gain 5.8 (3-0), 9.0 (3-1), 6.8 (3-2) vs 0.3-1.0 elsewhere.
- Figures: fig2 (eq vs observed), fig3 (exploitability), fig13 (reading sweep).

## B5. How the model evolved (#18, #34, #28)

- Stage 1, original 3x4: batter take / controlled swing / max swing x pitcher FB zone / BR zone / OS zone / chase.
  - Controlled swings never used (dominated; they whiff more than max swings even on chase pitches, 54% vs 50% at 0-0).
  - In-zone mix went all-in on one pitch type: offspeed 39% at 0-0 and 95% at 3-0 (observed ~4% and ~1%).
  - Fit: exploitability 1.91 / 1.42 vs 1.22 / 0.55 for the 2x2; value correlation 0.987 vs 0.997.
- Why pitch types cannot work: in a 2 x n zero-sum game the column player has an optimal strategy using at most 2 columns.
  - So any take/swing x pitch-type model predicts at most 2 pitch categories per count.
  - 2x3 fastball/secondary/chase variant: drops one category in all 12 counts; 3-0 secondary in zone 94% vs 3% observed.
  - Mario and Andrew's pooled 2x4 (2024), solved: 75% fastball in zone, 25% outside, 0% breaking/offspeed.
- Stage 2, blind 2x2: the location choice is what the pitcher really mixes over; fits count values well (correlation 0.997, rank correlation 1.0), but the batter has no information when he decides.
  - Level shifted down: 0-0 -0.068 vs +0.003; relative to 0-0, mean absolute difference 0.019. Model values: 0-0 -0.068; 0-2 -0.151; 3-0 +0.061; 3-2 -0.045 (fig4).
  - The blind batter is worse off everywhere, the first sign that something on the batter's side is missing.
- Stage 3, the reading game: adds the batter's perception and keeps the 2x2 as its p = 0.5 case. In the 4x2 the batter uses at most 2 plans in equilibrium (same theorem, transposed), which costs nothing: the behavior strategies are what is reported.
  - At p\* the value level gap shrinks (0-0 -0.028) while the shape gets slightly worse (correlation 0.982).
- Pooled single-matrix baseline (ignores the count): equilibrium chase 17.8% (26.3% with delta_run_exp) vs 49.4% observed. The count matters as much as perception.

## B6. What perception does not explain: the 3-ball counts (#32)

| | 3-0 blind | 3-0 at p\* | 3-0 observed | 3-1 blind | 3-1 at p\* | 3-1 observed |
|---|---|---|---|---|---|---|
| swing | 78% | 89% | 8% | 84% | 93% | 54% |
| pitcher out of zone | 13% | 6% | 37% | 7% | 2% | 37% |

- Equilibrium walk rate 1.0% (blind) / 0.5% (p\*) vs 8.2% actual.
- Reading does not fix it: the best p at 3-0 and 3-1 is 0.5.
- Walk check (`reading_walk_check.csv`), walk rate from 0-0:

| | blind | p\* |
|---|---|---|
| equilibrium everywhere | 1.0% | 0.5% |
| real pitchers at 3 balls, equilibrium elsewhere | 1.4% | 1.1% |
| real pitchers and batters at 3 balls, equilibrium elsewhere | 4.0% | 3.0% |
| real play everywhere (actual) | 8.2% | 8.2% |

- PAs reaching a 3-ball count: 20% real vs 10.8% (blind) / 8.5% (p\*) in equilibrium.
- So the missing walks have two similar-sized parts: half as many PAs reach 3 balls (equilibrium batters swing more, pitchers throw fewer balls earlier), and equilibrium play at 3 balls rarely converts them. Pitcher command at 3 balls alone barely helps (the equilibrium batter keeps swinging at chase pitches).
- The estimated game itself is not the problem: fed real behavior in every count, it reproduces 8.2% walks and 22.5% strikeouts (#21).
- Likely cause: command. Statcast records where the pitch landed, not where it was aimed. At 3-0, 37% of pitches miss the zone; with the bases loaded and 2 out (a ball forces in a run), 30% still miss (76 pitches).
- Revealed league command from 3-0: 63% of pitches land in the zone when (presumably) aimed there.
- Framing: the read is the batter's imperfect perception; command would be the pitcher's imperfect execution. The model has the first and not yet the second.
- 3-2 swing on zone pitches matches: 91% at p\* vs 89% observed.
- 3-ball counts are about 9% of pitches.

## B7. Robustness, situations, types

- Robustness (#23), blind core: 17 variants (seasons, platoon, shrinkage, valuation, game state, action schemes).
  - Equilibrium out-of-zone above observed in every variant except the waste split.
- ABS (2026):
  - observed out-of-zone 49.5% (2025) -> 52.5% (2026);
  - 2025 model vs 2026 reality: gap 3.9 points;
  - 2026-only model: 60.0% vs 52.5%;
  - challenges not identifiable (#8).
- Situations (RE24):
  - walk/strikeout values: all states +0.342/-0.272; bases loaded 2 out +0.984/-0.751; runner on 3rd <2 out +0.319/-0.523 (1,606 PAs).
  - Bases loaded 2 out: 3-0 equilibrium swing 92%, chase 1%; 3-1 saddle point (zone, take). Observed 3-0 swing 4%, out of zone 30%.
- Types (#25-26, #35, #38):
  - 4 batter x 7 pitcher types; types from 2025, games on 2026 pitches; the same league p\* for every type.
  - Stability 2025 -> 2026: 65% of batters, 54% of pitchers keep their type.
  - Pitcher whiff ability matters most. Average 0-0 value by pitcher type: bat-missers -0.076 to -0.088 (blind), -0.038 to -0.052 (p\*); contact pitchers -0.053 to -0.070 (blind), -0.017 to -0.034 (p\*). The ranges nearly touch.
  - At p\* every 0-0 value rises (mean -0.072 blind -> -0.036); the ordering is mostly kept (rank correlation 0.94 across the 28 games).
  - Batter types barely differ on average (-0.033 to -0.041 at p\*; selective attackers lowest in both versions).
  - Example batters (stable in both seasons, clear of the median): chaser, passive in zone: Luis Arráez, Nico Hoerner; free swinger: Cal Raleigh, Julio Rodríguez; patient: Geraldo Perdomo, Juan Soto; selective attacker: Bryan Reynolds, Dansby Swanson. Full lists in `type_definitions.csv`.

## Limitations (for the paper's limitations section)

- One symmetric read p, the same in every count and for every player; the batter knows p. It cannot match both swing level and zone/chase pattern (#37).
- Perfect pitcher command: landed location treated as chosen (#32).
- Markov in the count: no pitch-sequence memory; no times through the order.
- Selection: cells conditioned on chosen actions (swings at chase pitches are the hittable-looking ones).
- ABS challenges not identifiable.
- Types are tendencies (65% / 54% stability).
- Future work: see the end of `DECISIONS.md` (first: pitcher command c, the counterpart of p).
