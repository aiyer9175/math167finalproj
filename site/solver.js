// 2x2 zero-sum games, batter (rows) maximizes. Same formulas as src/paper_tables.closed_form_2x2,
// plus pure saddle points. Used by docs/index.html; tested against the Python LP in tests/test_site.py.
function solve2x2(A) {
  const rowMin = A.map(r => Math.min(r[0], r[1]));
  const colMax = [0, 1].map(j => Math.max(A[0][j], A[1][j]));
  const lower = Math.max(...rowMin), upper = Math.min(...colMax);
  if (upper - lower < 1e-12) {  // saddle point: both players pure
    const i = rowMin.indexOf(lower), j = colMax.indexOf(upper);
    return { v: A[i][j], p: i === 0 ? [1, 0] : [0, 1], q: j === 0 ? [1, 0] : [0, 1], saddle: true };
  }
  const [[a, b], [c, d]] = A, D = a - b - c + d;
  const p0 = (d - c) / D, q0 = (d - b) / D;
  return { v: (a * d - b * c) / D, p: [p0, 1 - p0], q: [q0, 1 - q0], saddle: false };
}

// Payoffs of each pure strategy against an opponent mix.
const rowPayoffs = (A, q) => A.map(r => r[0] * q[0] + r[1] * q[1]);
const colPayoffs = (A, p) => [0, 1].map(j => p[0] * A[0][j] + p[1] * A[1][j]);

// How much the opponent gains (runs per pitch) by best-responding to a fixed mix, relative to v.
const batterGain = (A, q, v) => Math.max(...rowPayoffs(A, q)) - v;
const pitcherGain = (A, p, v) => v - Math.min(...colPayoffs(A, p));

// Pitch reading (Mario and Andrew's model, sequential_solver.full_game): the batter's read of the location is right with
// probability p, and a plan is (row if the read says zone, row if it says chase). Rows of the plan matrix follow PLANS.
const PLANS = [[0, 0], [0, 1], [1, 0], [1, 1]];
const planMatrix = (A, p) => PLANS.map(([i, j]) => [p * A[i][0] + (1 - p) * A[j][0], (1 - p) * A[i][1] + p * A[j][1]]);
// Swing rates on actual zone / chase pitches for a batter who swings sZ on a zone read and sC on a chase read.
const swingByLocation = (p, sZ, sC) => [p * sZ + (1 - p) * sC, (1 - p) * sZ + p * sC];
// The batter's payoff against each pitcher column when he swings at rates sw = [on zone pitches, on chase pitches].
const vsColumns = (A, sw) => [0, 1].map(j => (1 - sw[j]) * A[0][j] + sw[j] * A[1][j]);
// The lowest read accuracy (>= 0.5) at which a batter can swing at rates sw. The reachable rates at p are the
// parallelogram with corners (0,0), (1,1), (p,1-p), (1-p,p), and it grows with p; each bound keeps one of
// P(swing | zone read), P(swing | chase read) inside [0, 1].
function minRead(sw) {
  const [z, c] = sw, s = z + c, frac = (a, b) => b > 1e-12 ? a / b : 0;
  return Math.max(0.5, frac(c, s), frac(z, s), frac(1 - c, 2 - s), frac(1 - z, 2 - s));
}
// Sliders move in 0.1% steps, so allow a little slack before calling rates unreachable.
const reachable = (p, sw) => minRead(sw) <= Math.max(p, 1 - p) + 0.005;

if (typeof module !== "undefined")
  module.exports = { solve2x2, rowPayoffs, colPayoffs, batterGain, pitcherGain, planMatrix, swingByLocation, vsColumns, minRead, reachable };
