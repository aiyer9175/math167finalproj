# Paper fixes (sprint list, short version)

For `Math_167_Final_Project.pdf`. Two parts: **cuts** (less to explain) and **fixes** (what's left to correct or
define). Numbers come from committed tables in `outputs/tables/`; nothing needs rerunning or the server.

The story every section should serve: *batters partly see where the pitch is going; we measure how well (69%), and
once that's in the model, real play is close to optimal, except at 3-0, where pitchers miss.*

---

## Cuts

**Cut or move to an appendix**
- §6.5 Player types (separate analysis).
- §6.5 Robustness: one sentence ("results hold under 17 alternative setups"); drop Fig 8.
- §7 "Why not machine learning?".
- §6.4: keep one or two sentences (model misses walks and 3-ball counts; cause is command). Drop Table 4.
- Fig 5 (pooled matrix, 18%).
- Exploitability: keep only "real play is within about 1 run per game of optimal" (batter side, 1.22 → 0.71 runs
  per 100 pitches). Drop the pitcher-side numbers. **This also removes the Table 3 error.**
- Table 3: drop the p = 0.85 column and the exploitability rows.

**Shrink to one sentence each**
- §3.1 Stage 1 (3x4) + Theorem 1: "pitch-type models collapse: with only take/swing, the pitcher needs at most two
  options." Theorem as one stated line or a footnote.
- Kuhn / behavior strategies / plan mixes: "we report how often the batter swings when the read says zone vs. chase."
- Information sets / Pascal's wager: "the read puts the game between simultaneous and sequential."
- §4 foul-loop contraction proof: "a two-strike foul loops back; we solve that count as a fixed point."
- "Most beneficial equilibrium": one sentence if the spec requires it, otherwise cut.
- Sign-flip caveat at p ≈ 0.685 and the bootstrap gap interval: "the equilibrium matches the observed pitch mix
  within a few points."
- §7 parallelogram bound: "one read accuracy can't fit everything; real swings suggest batters read even better."

**Keep:** §1.1 background, Fig 1, Fig 3, the 0-2 worked example, the p idea + Fig 7, Fig 6, and the bases-loaded 3-0
result as a sidebar.

---

## Fixes

### 1. Payoff scale: we could use run expectancy, and nothing really changes — §2 (short) + appendix or robustness
The point to make is not "wOBA is better" but "the choice doesn't matter here, and here's why."

**The alternative.** A run-expectancy payoff values a plate appearance's ending by
RE(base-out state after) − RE(base-out state before) + runs scored. Pooled over every base-out state, that gives the
same kind of number as our payoffs: runs relative to an average plate appearance.

**Why it gives the same answer — three steps.**
1. **wOBA's weights are built from run expectancy.** Linear weights (and so wOBA) are the average change in run
   expectancy caused by each event, averaged over all the base-out states where it happens. So pooled run-expectancy
   payoffs and wOBA payoffs measure the same thing; they differ only in details (below).
2. **The numbers line up almost exactly as a rescaling.** 2025, pooled over all base-out states:

   | Ending | wOBA payoff | Run-expectancy payoff |
   |---|---|---|
   | Walk | +0.307 | +0.342 |
   | HBP | +0.332 | +0.359 |
   | Strikeout | −0.254 | −0.272 |

   The run-expectancy values are about **1.09 × the wOBA values + 0.006** (that line predicts HBP at 0.369 vs.
   0.359 actual). (`RESULTS.md`, Situations table, "all states (reference)".)
3. **A zero-sum game's equilibrium doesn't change when every payoff is rescaled** (multiplied by a positive number
   and shifted). Every entry of a count's matrix is an expected end-of-PA payoff, and every path ends in exactly
   one ending, so rescaling the endings rescales every matrix entry and every count value the same way: the
   optimal strategies are identical, and only the values are stretched. So to the extent the two scales are a
   rescaling of each other, the strategies can't differ.

**Where they actually differ (the small residual).**
- **Balls in play:** run expectancy uses what actually happened (hits that found holes, errors, defense); our model
  uses xwOBA (exit velocity and launch angle only). Same average, different noise.
- **Outs aren't all equal in run expectancy:** a double play, a sac fly, or a ground out that moves a runner
  changes run expectancy differently; wOBA treats every out as 0.
- **Weighting:** pooled run-expectancy values weight each event by the base-out states where it tends to happen.

**Evidence that the residual is small.** Solving the reading game with run-expectancy payoffs gives the same
equilibrium: pitch-weighted out-of-zone share **44.2% vs. 44.5%** (observed 49.5%); 0-0 71% vs. 72%; 0-2 86% vs. 85%;
the largest gap is 2-0 (15% vs. 18%). (`situations_observed.csv` vs. `reading_by_count.csv`.)
Caveat clause: solved at the wOBA-fitted p\* (not refit).

**Where run expectancy *does* matter:** in a specific base-out state, not pooled (e.g. bases loaded, 2 out, 3-0,
where a walk forces in a run). That's the situations sidebar, and it is the version that needs outs and runners in
the state.

- Optional later, needs the server: refit p\* under run-expectancy payoffs (~3–4 h), which removes the caveat.

### 2. Wording errors
- **§4.1 "worth 0.031 runs … at 0–2 alone":** drop "alone". The 0.031 (−0.120 vs. −0.151) includes the read's
  effect in the counts after 0-2.
- **Fig 2 caption "taking a ball means a walk (+0.29)":** the cell is take × chase pitch, which includes occasional
  called strikes, so it is 0.29, not the walk's +0.307. Reword: "taking a chase pitch at 3–1/3–2 (+0.29, almost
  always a walk)".

### 3. Missing definitions — §5
- **Why the model's 0-0 value isn't 0:** payoffs are relative to an average PA, so the actual 0-0 is about 0
  (+0.003); the model's −0.028 is the model's error, not bookkeeping.
- **Actual count values:** each 2025 PA is valued by how it ended (walk +0.307, strikeout −0.254, HBP +0.332, ball
  in play (xwOBA − .313)/1.232); a count's actual value is the average over every PA that passed through it
  (0-0 +0.003, 3-0 +0.191). Model values are v(s), solved, not observed. (`src/observed.py`)
- **How p\* is found:**
  1. For a given p, solve the 12 counts backward.
  2. Read off s_Z, s_C (swing probability when the read says zone / chase).
  3. Convert to swing rates on real zone and chase pitches (eq. 3).
  4. Loss = pitch-weighted squared error against the observed rates (24 targets).
  5. Grid search in 0.01 steps, then refine: **p\* = 0.691** (90% interval 0.683–0.702 from 50 game resamples).

  Nothing else enters the fit; count values, strikeouts and the pitch mix are validation. (`src/reading.py`)

### 4. Andrew's expected runs — §2 and §8
- One sentence in §2: expected runs to the end of the inning, V(outs, runners, count), credited to Andrew
  (`sequential_solutions.py`), is the natural alternative payoff; the run-expectancy check in fix 1 is our version
  of it. His table averages over real play; our values are equilibrium values.
- Future-work bullet: "Andrew's inning-level game: 288 states linked across plate appearances."

### 5. Worked 0-2 example — §4.1 (or appendix)
- **Show all four cells, not just c** (blind case; v(0-2) = −0.151, v(1-2) = −0.138; `worked_example_0-2.csv`):

  | Cell | Outcomes (probability × worth) | Entry |
  |---|---|---|
  | a: take, zone | ball → 1-2: 0.317 × −0.138; called strike → K: 0.683 × −0.254 | **−0.217** |
  | b: take, chase | ball → 1-2: 0.983 × −0.138; called strike: 0.009 × −0.254; HBP: 0.009 × +0.332 | **−0.135** |
  | c: swing, zone | whiff: 0.160 × −0.254; foul → 0-2: 0.414 × −0.151; in play: 0.426 × +0.034 | **−0.089** |
  | d: swing, chase | whiff: 0.437 × −0.254; foul → 0-2: 0.322 × −0.151; in play: 0.241 × −0.027 | **−0.166** |

  Note: a taken zone pitch at 0-2 is called a ball 31.7% of the time, which is why a is −0.217, not −0.254.
- **One sentence on the p\* matrix:** the entries change (a −0.217 → −0.208, b −0.135 → −0.105, c −0.089 → −0.076,
  d −0.166 → −0.156) only because the counts that follow are worth more when the batter reads; the outcome
  probabilities don't change. (`reading_by_count.csv`)
- **One worked conversion in §2:** "a ball in play with xwOBA .900 is worth (.900 − .313)/1.232 = +0.476 runs."
