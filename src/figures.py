"""§4.9: figures for the paper and slides, built from outputs/tables (main model unless a suffix is given).

Usage: python -m src.figures
Writes PNG (dpi 200) and SVG to outputs/figures/.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch

from src.labels import TABLES
from src.pull import ROOT

FIGS = ROOT / "outputs" / "figures"

# Palette (dataviz reference instance, light mode). Model = slot 1, observed = slot 2.
MODEL, OBSERVED = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
POOLED = "#86b6ef"
# Diverging: pitcher-favorable cool (blue) <- gray -> batter-favorable warm (red).
DIVERGING = LinearSegmentedColormap.from_list(
    "pitcher_batter", ["#184f95", "#6da7ec", "#f0efec", "#ee8b8a", "#b8302f"])
COUNT_ORDER = [f"{b}-{s}" for b in range(4) for s in range(3)]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})


def save(fig, name: str):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def read(name: str, suffix: str = "") -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}{suffix}.csv")


def fig_payoff_heatmaps(counts=("0-0", "0-2", "3-1", "3-2"), suffix=""):
    """Each count's payoff matrix, colored relative to that count's value (warm = good for the batter)."""
    eq = read("equilibrium_by_count", suffix).set_index("count")
    mats = {c: pd.read_csv(TABLES / f"payoff_matrix_{c}{suffix}.csv", index_col=0) for c in counts}
    lim = max(np.abs(m.to_numpy() - eq.loc[c, "value"]).max() for c, m in mats.items())
    norm = TwoSlopeNorm(0, -lim, lim)
    fig, axes = plt.subplots(1, len(counts), figsize=(3.2 * len(counts), 3.0))
    for ax, c in zip(axes, counts):
        m, v = mats[c], eq.loc[c, "value"]
        ax.imshow(m.to_numpy() - v, cmap=DIVERGING, norm=norm, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m.iat[i, j]:+.3f}", ha="center", va="center", fontsize=11, color=INK)
        ax.set_xticks(range(m.shape[1]), m.columns)
        ax.set_yticks(range(m.shape[0]), m.index)
        ax.tick_params(length=0, colors=INK2)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{c}   value {v:+.3f}", fontsize=11)
    fig.suptitle("Payoff matrix by count (runs, batter's view). Warm = better than the count's value for the batter",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig1_payoff_heatmaps")


def grouped_bars(ax, labels, series: dict, colors: dict, fmt="{:.0%}"):
    x = np.arange(len(labels))
    w = 0.38
    for k, (name, vals) in enumerate(series.items()):
        ax.bar(x + (k - 0.5) * w, vals, w - 0.03, color=colors[name], label=name)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0, colors=INK2)


def fig_mix_comparison(suffix=""):
    mc = read("mix_comparison", suffix)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    for ax, (player, action, title) in zip(axes, [("batter", "swing", "Batter: share of pitches swung at"),
                                                 ("pitcher", "chase", "Pitcher: share of pitches out of the zone")]):
        t = mc[(mc["player"] == player) & (mc["action"] == action)].set_index("count").loc[COUNT_ORDER]
        grouped_bars(ax, COUNT_ORDER, {"Equilibrium": t["equilibrium"], "Observed (MLB 2025)": t["observed"]},
                     {"Equilibrium": MODEL, "Observed (MLB 2025)": OBSERVED})
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_title(title)
    axes[0].legend(loc="upper left", ncols=2)
    axes[1].set_xlabel("Count (balls-strikes)")
    fig.tight_layout()
    save(fig, "fig2_equilibrium_vs_observed")


def fig_exploitability(suffix=""):
    ex = read("exploitability", suffix).set_index("count")
    avg = ex.loc["pitch-weighted"]
    ex = ex.loc[COUNT_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, col, title in zip(axes, ["batter_gain_per100", "pitcher_gain_per100"],
                              ["Batter's gain from exploiting real pitchers", "Pitcher's gain from exploiting real batters"]):
        ax.bar(COUNT_ORDER, ex[col], 0.6, color=MODEL)
        ax.axhline(avg[col], color=INK2, lw=1, ls="--")
        ax.text(-0.45, avg[col], f"avg {avg[col]:.2f}", ha="left", va="bottom", color=INK2, fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", length=0, colors=INK2, labelsize=9)
    axes[0].set_ylabel("Runs per 100 pitches")
    fig.tight_layout()
    save(fig, "fig3_exploitability")


def fig_value_scatter(suffix=""):
    vv = read("value_validation", suffix)
    st = read("value_stats", suffix).iloc[0]
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    lo = min(vv["model_value"].min(), vv["empirical_value"].min()) - 0.03
    hi = max(vv["model_value"].max(), vv["empirical_value"].max()) + 0.03
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1.5, zorder=1)
    ax.text(hi, hi, "model = actual ", ha="right", va="bottom", color=MUTED, fontsize=9)
    ax.scatter(vv["empirical_value"], vv["model_value"], s=60, color=MODEL, edgecolor=SURFACE, lw=2, zorder=3)
    # Label placement: default to the right; a few nearby pairs go elsewhere to avoid overlap.
    offsets = {"1-0": (-26, -3), "2-2": (-26, -6), "3-2": (6, 2), "2-1": (6, -8)}
    for _, r in vv.iterrows():
        ax.annotate(r["count"], (r["empirical_value"], r["model_value"]), xytext=offsets.get(r["count"], (6, -3)),
                    textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual value of the count (runs vs average PA)")
    ax.set_ylabel("Model value (runs vs average PA)")
    ax.set_title(f"Count values: correlation {st['correlation']:.3f}")
    save(fig, "fig4_value_validation")


def fig_count_ladder(suffix=""):
    """The 12 counts as states: balls go right, strikes go down, fouls with two strikes loop back."""
    eq = read("equilibrium_by_count", suffix).set_index("count")
    vals = eq["value"]
    lim = np.abs(vals).max()
    norm = TwoSlopeNorm(0, -lim, lim)
    fig, ax = plt.subplots(figsize=(9, 6.4))
    ax.set_xlim(-0.6, 4.9)
    ax.set_ylim(3.0, -0.75)
    ax.set_aspect("equal")
    ax.axis("off")
    pos = {(b, s): (b, s) for b in range(4) for s in range(3)}
    arrow = dict(arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2, shrinkA=24, shrinkB=24)
    for (b, s), (x, y) in pos.items():
        if b < 3:
            ax.add_patch(FancyArrowPatch((x, y), (x + 1, y), **arrow))
        if s < 2:
            ax.add_patch(FancyArrowPatch((x, y), (x, y + 1), **arrow))
        else:
            ax.add_patch(FancyArrowPatch((x - 0.16, y + 0.2), (x + 0.16, y + 0.2), connectionstyle="arc3,rad=1.6",
                                         arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1))
    for s in range(3):
        ax.add_patch(FancyArrowPatch((3, s), (4.1, s), **arrow))
        ax.text(4.25, s, "Walk", va="center", fontsize=10, color=INK2)
    ax.text(1.5, 2.72, "Strikeout (third strike) ↓  ·  foul with two strikes loops back", ha="center",
            fontsize=10, color=INK2)
    for (b, s), (x, y) in pos.items():
        v = vals[f"{b}-{s}"]
        ax.add_patch(plt.Circle((x, y), 0.3, color=DIVERGING(norm(v)), ec=AXIS, lw=1, zorder=3))
        ax.text(x, y - 0.07, f"{b}-{s}", ha="center", va="center", fontsize=11, fontweight="bold", zorder=4)
        ax.text(x, y + 0.11, f"{v:+.3f}", ha="center", va="center", fontsize=9, color=INK, zorder=4)
    ax.text(-0.55, -0.6, "Balls →", fontsize=10, color=INK2)
    ax.text(-0.55, 1.0, "Strikes ↓", fontsize=10, color=INK2, rotation=90, va="center")
    ax.set_title("The at-bat as a stochastic game: equilibrium value of each count (runs, batter's view)",
                 loc="left")
    save(fig, "fig5_count_ladder")


def fig_pooled_vs_count(suffix=""):
    base = read("baseline_pooled").set_index("version")
    ch = read("chase_by_count", suffix)
    w = ch["n_pitches"] / ch["n_pitches"].sum()
    labels = ["One pooled matrix\n(equilibrium)", "Count-by-count game\n(equilibrium)", "MLB 2025\n(observed)"]
    vals = [base.loc["pa_terminal_value", "q_chase"], (w * ch["equilibrium"]).sum(), (w * ch["observed"]).sum()]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bars = ax.bar(labels, vals, 0.55, color=[POOLED, MODEL, OBSERVED])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 0.7)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.tick_params(axis="x", length=0, colors=INK2)
    ax.set_title("Share of pitches thrown out of the zone (pitch-weighted)")
    save(fig, "fig6_pooled_vs_count")


def fig_reaction(suffix=""):
    """What reacting to the pitch is worth: how PAs starting at 0-0 end under each assumption."""
    pr = read("predicted_rates", suffix)
    pr = pr[pr["count"] == "0-0"].set_index("ending")
    cols = ["equilibrium", "observed_mixes", "observed_joint", "actual"]
    names = ["Equilibrium,\nbatter commits", "Real mixes,\nbatter commits", "Real mixes,\nbatter reacts", "Actual\nMLB 2025"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, ending, title in zip(axes, ["strikeout", "walk"], ["Strikeout rate", "Walk rate"]):
        vals = pr.loc[ending, cols].to_numpy(float)
        bars = ax.bar(names, vals, 0.6, color=[MODEL, POOLED, OBSERVED, OBSERVED])
        bars[3].set_hatch("///")
        bars[3].set_edgecolor(SURFACE)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v * 1.02 + 0.003, f"{v:.1%}", ha="center", fontsize=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.tick_params(axis="x", length=0, colors=INK2, labelsize=9)
        ax.set_title(title + " of plate appearances from 0-0", fontsize=11)
        ax.set_ylim(0, vals.max() * 1.18)
    fig.tight_layout()
    save(fig, "fig7_reaction_value")


def fig_swing_by_location(suffix=""):
    d = read("swing_zone_dependence", suffix)
    d = d[d["b_act"] == "swing"].pivot(index="count", columns="p_act", values="share_given_pitch").loc[COUNT_ORDER]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    grouped_bars(ax, COUNT_ORDER, {"Pitch in the zone": d["zone"], "Pitch out of the zone": d["chase"]},
                 {"Pitch in the zone": MODEL, "Pitch out of the zone": OBSERVED})
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("Batters react to location: swing rate by where the pitch was (MLB 2025)")
    save(fig, "fig8_swing_by_location")


def fig_situations(counts=("0-0", "1-2", "3-1")):
    """Equilibrium swing and chase shares at a few counts across base-out situations (RE24 payoffs)."""
    path = TABLES / "situations_equilibria.csv"
    if not path.exists():
        return
    eq = pd.read_csv(path)
    sits = [s for s in eq["situation"].unique() if not s.startswith("all states")]
    shades = ["#9ec5f4", "#5598e7", "#256abf", "#0d366b"]  # ordinal steps of one hue: situations are categories,
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)  # but ordered here only for reading
    for ax, (action, title) in zip(axes, [("swing", "Batter: equilibrium swing share"),
                                          ("chase", "Pitcher: equilibrium chase share")]):
        t = eq[(eq["action"] == action) & eq["count"].isin(counts)].pivot_table(
            index="count", columns="situation", values="lp_prob").loc[list(counts), sits]
        x = np.arange(len(counts))
        w = 0.8 / len(sits)
        for k, sit in enumerate(sits):
            xs = x + (k - (len(sits) - 1) / 2) * w
            ax.bar(xs, t[sit], w - 0.02, color=shades[k], label=sit)
            for xi, v in zip(xs, t[sit]):
                if v < 0.005:  # a pure strategy: say so rather than leave an empty slot
                    ax.text(xi, 0.01, "0", ha="center", va="bottom", fontsize=9, color=INK2)
        ref = eq[(eq["action"] == action) & eq["count"].isin(counts) & eq["situation"].str.startswith("all states")]
        ref = ref.set_index("count")["lp_prob"].loc[list(counts)]
        ax.scatter(x, ref, marker="_", s=900, color=INK, lw=2, zorder=4, label="all states (reference)")
        ax.set_xticks(x, counts)
        ax.tick_params(axis="x", length=0, colors=INK2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=11)
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Same count, different situation (RE24 payoffs)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig9_situations")


def fig_all_matrices(suffix=""):
    """All 12 payoff matrices laid out like the count ladder (balls across, strikes down)."""
    eq = read("equilibrium_by_count", suffix).set_index("count")
    mats = {c: pd.read_csv(TABLES / f"payoff_matrix_{c}{suffix}.csv", index_col=0) for c in COUNT_ORDER}
    lim = max(np.abs(m.to_numpy() - eq.loc[c, "value"]).max() for c, m in mats.items())
    norm = TwoSlopeNorm(0, -lim, lim)
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.4))
    for c, m in mats.items():
        b, s_ = map(int, c.split("-"))
        ax = axes[s_, b]
        v = eq.loc[c, "value"]
        ax.imshow(m.to_numpy() - v, cmap=DIVERGING, norm=norm, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m.iat[i, j]:+.3f}", ha="center", va="center", fontsize=10, color=INK)
        ax.set_xticks(range(m.shape[1]), m.columns if s_ == 2 else [""] * m.shape[1])
        ax.set_yticks(range(m.shape[0]), m.index if b == 0 else [""] * m.shape[0])
        ax.tick_params(length=0, colors=INK2)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        p_sw, q_ch = eq.loc[c, "p_swing"], eq.loc[c, "q_chase"]
        ax.set_title(f"{c}  v {v:+.3f}  swing {p_sw:.0%}  chase {q_ch:.0%}", fontsize=9.5)
    fig.suptitle("All 12 payoff matrices (runs, batter's view; balls across, strikes down). "
                 "Warm = better than the count's value for the batter", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig10_all_matrices")


def fig_robustness():
    """Equilibrium vs observed out-of-zone share (pitch-weighted) under each robustness variant."""
    path = TABLES / "robustness.csv"
    if not path.exists():
        return
    r = pd.read_csv(path).iloc[::-1].reset_index(drop=True)
    boot = pd.read_csv(TABLES / "bootstrap_summary.csv").set_index("quantity") if (TABLES / "bootstrap_summary.csv").exists() else None
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(r) + 1.2))
    y = np.arange(len(r))
    ax.hlines(y, r["obs_out_of_zone_w"], r["eq_out_of_zone_w"], color=AXIS, lw=2, zorder=1)
    ax.scatter(r["eq_out_of_zone_w"], y, s=60, color=MODEL, edgecolor=SURFACE, lw=2, zorder=3, label="Equilibrium")
    ax.scatter(r["obs_out_of_zone_w"], y, s=60, color=OBSERVED, edgecolor=SURFACE, lw=2, zorder=3, label="Observed")
    if boot is not None:
        m = r.index[r["name"] == "main"][0]
        lo, hi = boot.loc["eq_out_of_zone_w", ["p05", "p95"]]
        ax.plot([lo, hi], [m - 0.3, m - 0.3], color=MODEL, lw=1.5)
        ax.text(hi + 0.002, m - 0.3, "90% bootstrap interval", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [f"{n}  ({g})" if g != "main" else "main model" for n, g in zip(r["name"], r["group"])], fontsize=9)
    ax.tick_params(axis="y", length=0, colors=INK2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", ncols=2)
    ax.set_ylim(-0.7, len(r) + 0.4)
    ax.set_title("Robustness: share of pitches out of the zone, equilibrium vs observed (pitch-weighted)")
    save(fig, "fig11_robustness")


def fig_type_matchups():
    """0-0 value for every batter type x pitcher type game (2026 pitches, types from 2025), with 90% bootstrap."""
    path = TABLES / "type_games.csv"
    if not path.exists():
        return
    t = pd.read_csv(path)
    t["b"] = t["batter_type"].str.split(" \\(").str[0]
    v = t.pivot(index="pitcher_type", columns="b", values="value_0_0")
    lo = t.pivot(index="pitcher_type", columns="b", values="value_0_0_p05").loc[v.index, v.columns]
    hi = t.pivot(index="pitcher_type", columns="b", values="value_0_0_p95").loc[v.index, v.columns]
    n = t.pivot(index="pitcher_type", columns="b", values="pitches").loc[v.index, v.columns]
    mid = np.average(t["value_0_0"], weights=t["pitches"])
    lim = 1.6 * np.abs(v.to_numpy() - mid).max()  # muted so the small interval text stays legible
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.imshow(v.to_numpy() - mid, cmap=DIVERGING, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i - 0.12, f"{v.iat[i, j]:+.3f}", ha="center", va="center", fontsize=11, color=INK,
                    fontweight="bold")
            ax.text(j, i + 0.2, f"[{lo.iat[i, j]:+.3f}, {hi.iat[i, j]:+.3f}]  n={n.iat[i, j] / 1000:.1f}k",
                    ha="center", va="center", fontsize=7.5, color=INK2)
    ax.set_xticks(range(v.shape[1]), v.columns)
    ax.set_yticks(range(v.shape[0]), v.index)
    ax.tick_params(length=0, colors=INK2)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Type vs type: value of the 0-0 count (runs, batter's view; warm = better for the batter)\n"
                 "types from 2025 behavior, games estimated on 2026 pitches; 90% game-bootstrap interval",
                 loc="left", fontsize=11)
    fig.tight_layout()
    save(fig, "fig12_type_matchups")


def fig_reading():
    """Pitch reading (DECISIONS.md #28): what changes as the batter's read accuracy p goes from 0 to 1."""
    path = TABLES / "reading_sweep.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    cal = pd.read_csv(TABLES / "reading_calibration.csv").set_index("calibration")
    p_star = cal.loc[cal.index.str.startswith("calibrated"), "p"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    def finish(ax, title, ylabel, pct=True):
        ax.axvline(0.5, color=AXIS, lw=1)
        ax.axvline(p_star, color=INK2, lw=1, ls=":")
        ax.text(p_star, 1.0, f" p* = {p_star:.2f}", transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=9, color=INK2)
        ax.text(0.5, 0.0, " blind\n (main model)", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                fontsize=8, color=MUTED)
        if pct:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_xlabel("Read accuracy p")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    ax = axes[0]
    ax.plot(s["p"], s["value_0_0"], color=MODEL, lw=2)
    ax.axhline(s["empirical_value_0_0"].iloc[0], color=OBSERVED, lw=1.5, ls="--")
    ax.text(0.02, s["empirical_value_0_0"].iloc[0], "actual", color=INK2, fontsize=9, va="bottom")
    finish(ax, "Value of 0-0", "Runs vs average PA", pct=False)

    ax = axes[1]
    for col, obs, name in (("eq_swing_zone_w", "obs_swing_zone_w", "zone pitches"),
                           ("eq_swing_chase_w", "obs_swing_chase_w", "chase pitches")):
        ls = "-" if name.startswith("zone") else (0, (4, 2))
        ax.plot(s["p"], s[col], color=MODEL, lw=2, ls=ls, label=f"Equilibrium, {name}")
        ax.axhline(s[obs].iloc[0], color=OBSERVED, lw=1.5, ls=ls, label=f"Observed, {name}")
    ax.legend(loc="upper center", fontsize=8, ncols=2, bbox_to_anchor=(0.5, -0.2))
    finish(ax, "Swing rate on zone vs chase pitches", "Swing rate (pitch-weighted)")

    ax = axes[2]
    ax.plot(s["p"], s["eq_chase_w"], color=MODEL, lw=2, label="Equilibrium")
    ax.axhline(s["obs_chase_w"].iloc[0], color=OBSERVED, lw=1.5, ls="--", label="Observed")
    ax.legend(loc="upper center", fontsize=8, ncols=2, bbox_to_anchor=(0.5, -0.2))
    finish(ax, "Pitches out of the zone", "Share of pitches (pitch-weighted)")
    for ax in axes:
        ax.set_xlim(0, 1.0)
    fig.tight_layout(w_pad=3)
    save(fig, "fig13_reading")


def main():
    for f in [fig_reading, fig_type_matchups, fig_all_matrices, fig_robustness, fig_situations, fig_payoff_heatmaps, fig_mix_comparison, fig_exploitability, fig_value_scatter, fig_count_ladder,
              fig_pooled_vs_count, fig_reaction, fig_swing_by_location]:
        f()
    print("wrote", len(list(FIGS.glob("*.png"))), "figures to", FIGS)


if __name__ == "__main__":
    main()
