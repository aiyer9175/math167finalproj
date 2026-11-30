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

if (typeof module !== "undefined") module.exports = { solve2x2, rowPayoffs, colPayoffs, batterGain, pitcherGain };
