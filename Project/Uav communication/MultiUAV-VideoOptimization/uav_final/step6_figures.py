"""STEP 6: figures. Base paper in orange, upgraded model in blue, everywhere."""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import logbook as log
import step3_base_paper as base
from settings import DATA, MODELS, OUT, RUNS
from step5_compare import BASE, PARTS, UP

FIG = OUT / "figures"
C = {BASE: "#f47230", UP: "#257de0"}
INK, MUTED = "#1d2733", "#5d6b7a"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b8c1ca", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6ebf0", "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 220, "pdf.fonttype": 42})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{e}", bbox_inches="tight")
    plt.close(fig)
    log.action(f"figure {name} written")


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def fig_reproduction():
    d = pd.read_csv(OUT / "reproduction.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5))
    name = {"DQN": "DQN (not used for calibration)", "PF": "PF", "Best-CQI": "Best-CQI", "RR": "Round robin"}
    col = {"DQN": C[BASE], "PF": "#8c8c8c", "Best-CQI": "#7d6bc4", "RR": "#1f9e83"}
    for a, (f, x, t) in zip(ax, (("Fig. 9", "Resource blocks", "(a) Fig. 9 of the base paper"), ("Fig. 10", "UAVs", "(b) Fig. 10 of the base paper"))):
        for s in name:
            g = d[(d.figure == f) & (d.scheduler == s)]
            v = [int(k.split()[0]) for k in g.x]
            a.plot(v, g.published, color=col[s], lw=1.4)
            a.plot(v, g.reproduced, color=col[s], lw=0, marker="o", ms=4.5, mec="white", mew=0.7, label=name[s])
        a.set(title=t, xlabel=x, ylabel="System video quality")
        a.set_xticks(v)
    ax[0].plot([], [], color=INK, lw=1.4, label="Line: published")
    ax[0].plot([], [], color=INK, lw=0, marker="o", ms=4, label="Dots: our reproduction")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5)
    save(fig, "fig1_reproduction")


def fig_training():
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.2))
    for r in RUNS:
        p = MODELS / f"forecast_{r}.pkl"
        q = MODELS / f"base_tr_{base.MAIN.replace(' ', '').replace(',', '_')}_{r}.pkl"
        if p.exists():
            c = pickle.load(open(p, "rb"))["curve"]
            ax[1].plot(range(len(c)), c, color=C[UP], lw=1, alpha=0.7)
        if q.exists():
            w = pickle.load(open(q, "rb"))["reward"]
            ax[0].plot(np.arange(len(w) // 20) * 20 + 10, w[:len(w) // 20 * 20].reshape(-1, 20).mean(axis=1) / 1e3, color=C[BASE], lw=0.9, alpha=0.7)
    ax[0].set(title="(a) Base paper: DQN, 5 runs", xlabel="Episode", ylabel="Episode reward (thousand)")
    ax[1].set(title="(b) Upgraded: forecast, 5 runs", xlabel="Epoch (0: last sounding)", ylabel="Error (bit/s/Hz)")
    b = pickle.load(open(MODELS / "forecast_1.pkl", "rb"))["bins"]
    ax[2].plot([0, 0.7], [0, 0.7], color="#b5b5b5", lw=0.9, ls=(0, (3, 3)))
    ax[2].plot(b["predicted"], b["actual"], color=C[UP], marker="o", ms=4.5, mec="white")
    ax[2].set(title="(c) Upgraded: error prediction", xlabel="Predicted block error rate", ylabel="Actual")
    fig.tight_layout()
    save(fig, "fig2_training")


def bars(ax, d, key, cases, title, digits, short):
    m = d.groupby(["case", "model", "seed"])[key].mean()
    for i, n in enumerate((BASE, UP)):
        v = [m[c, n].mean() for c in cases]
        e = [ci(m[c, n]) for c in cases]
        x = np.arange(len(cases)) + (i - 0.5) * 0.38
        ax.bar(x, v, 0.36, color=C[n], label=n, yerr=e, error_kw=dict(elinewidth=0.8, ecolor="#444444", capsize=1.5))
        for a, b, h in zip(x, v, e):
            ax.text(a, b + h, f"{b:.{digits}f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(range(len(cases)), short)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)


def fig_load(d):
    d = d[d.part == "load"]
    cases = list(base.CASES)
    short = ["20 UAVs\n10 MHz", "30 UAVs\n10 MHz", "40 UAVs\n10 MHz", "20 UAVs\n5 MHz"]
    fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.3))
    for a, (k, t, n) in zip(ax.ravel(), (("quality", "(a) Video quality, sum", 1), ("vmaf", "(b) VMAF of the played video", 1), ("stall", "(c) Stalled playback, %", 1), ("bitrate", "(d) Delivered bitrate, Mbps", 1), ("bler", "(e) Block errors, %", 1), ("gap", "(f) TTIs without delivery, %", 0))):
        bars(a, d, k, cases, t, n, short)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2)
    save(fig, "fig3_load")


def fig_scatter(d):
    d = d[(d.part == "load")]
    m = d.groupby(["case", "model", "seed"])[["quality", "stall", "vmaf"]].mean()
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5))
    mk = dict(zip(base.CASES, "o^sD"))
    for a, (k, t) in zip(ax, (("quality", "(a) Video quality"), ("vmaf", "(b) Played VMAF"), ("stall", "(c) Stalled playback, %"))):
        hi = 0
        for c in base.CASES:
            x, y = m.loc[c, BASE][k], m.loc[c, UP][k]
            a.scatter(x, y, s=11, marker=mk[c], color={"o": "#1f6fd0", "^": "#1f9e83", "s": "#7d6bc4", "D": "#d98200"}[mk[c]], lw=0, alpha=0.8, label=c)
            hi = max(hi, x.max(), y.max())
        a.plot([0, hi], [0, hi], color="#999999", lw=0.8, ls=(0, (3, 3)))
        a.set(title=t, xlabel="Base paper", ylabel="Upgraded")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5)
    save(fig, "fig4_placements")


def fig_conditions(d):
    d = d[(d.part == "condition") & d.model.isin([BASE, UP])]
    g = d.groupby(["case", "model"])[["quality", "stall", "bler"]].mean().unstack()
    names = list(g.index)[::-1]
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.7), sharey=True)
    for a, (k, t) in zip(ax, (("quality", "(a) Video quality"), ("stall", "(b) Stalled playback, %"), ("bler", "(c) Block errors, %"))):
        for i, n in enumerate(names):
            x, y = g.loc[n, (k, BASE)], g.loc[n, (k, UP)]
            a.plot([x, y], [i, i], color="#c3ccd6", lw=2, zorder=1)
        a.scatter(g[(k, BASE)][names], range(len(names)), color=C[BASE], s=30, marker="s", ec="white", lw=0.6, zorder=2, label=BASE)
        a.scatter(g[(k, UP)][names], range(len(names)), color=C[UP], s=32, ec="white", lw=0.6, zorder=3, label=UP)
        a.set_title(t)
        a.grid(axis="y", visible=False)
        a.tick_params(length=0)
    ax[0].set_yticks(range(len(names)), names)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    save(fig, "fig5_conditions")


def fig_parts(d):
    g = d[d.part == "ablation"].groupby("model")[["quality", "stall", "bler", "gap"]].mean()
    names = [BASE, *list(PARTS)[1:], "Upgraded (full)"][::-1]
    fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.6), sharey=True)
    for a, (k, t, n) in zip(ax, (("quality", "(a) Video quality", 1), ("stall", "(b) Stalls, %", 2), ("bler", "(c) Block errors, %", 1), ("gap", "(d) TTIs without\ndelivery, %", 0))):
        v = g.loc[names, k]
        a.barh(range(len(names)), v, 0.66, color=[C[UP] if m == "Upgraded (full)" else C[BASE] if m == BASE else "#a9c8ee" for m in names])
        for i, x in enumerate(v):
            a.text(x, i, f" {x:.{n}f}", va="center", fontsize=6.5)
        a.set_xlim(0, v.max() * 1.28)
        a.set_title(t, fontsize=8)
        a.grid(axis="y", visible=False)
        a.tick_params(length=0)
    ax[0].set_yticks(range(len(names)), [m.replace(" (best per-RB rule instead)", "") for m in names])
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig6_contributions")


def fig_video():
    d = pd.read_csv(DATA / "video_rate_quality.csv")
    fig, a = plt.subplots(figsize=(3.5, 2.4))
    for i, ((c, v), g) in enumerate(d.groupby(["clip", "view"])):
        a.plot(g.measured_mbps, g.vmaf, color="#257de0" if c.startswith("Songdo") else "#1f9e83", lw=1.1, marker="o", ms=2.8, label=c if i % 4 == 0 else None)
    a.set(xscale="log", xlabel="Bitrate (Mbps)", ylabel="VMAF", title="Real UAV footage, 8 views")
    a.set_xticks([0.33, 1, 3, 10], ["0.33", "1", "3", "10"])
    a.legend(loc="lower right")
    save(fig, "fig7_video")


def main():
    log.step(6, "Figures")
    f = OUT / "comparison.csv"
    d = pd.read_csv(f if f.exists() else OUT / "comparison_quick.csv")
    fig_reproduction()
    fig_training()
    fig_load(d)
    fig_scatter(d)
    fig_conditions(d)
    fig_parts(d)
    fig_video()


if __name__ == "__main__":
    main()
