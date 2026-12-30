"""Draw the paper figures from the CSV files written by run_upgrade_eval.py (PDF for LaTeX, PNG for viewing)."""
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent / "results" / "upgrade_v2"
FIG = OUT / "figures"
NEW, DQN, PFC, OLD, PF = "Upgraded (C1-C5)", "Base Paper (DQN)", "PF + C3 Repair", "Previous (Attention-PPO)", "Proportional Fair (PF)"
COL = {NEW: "#257de0", DQN: "#f47230", PFC: "#00b894", OLD: "#f2a600", PF: "#8c8c8c"}
MRK = {NEW: "o", DQN: "s", PFC: "^", OLD: "D", PF: "v"}
LAB = {NEW: "Upgraded (this work)", DQN: "Base-paper DQN", PFC: "PF + C3", OLD: "Previous C1-C5 (PPO)", PF: "PF"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.7, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.7, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def ci(df, keys, metric):
    """Mean and 95 % CI over channel seeds (training runs averaged first)."""
    g = df.groupby(keys + ["seed"], sort=False)[metric].mean().groupby(keys, sort=False)
    n = g.count()
    return g.mean(), stats.t.ppf(0.975, n - 1) * g.std(ddof=1) / np.sqrt(n)


def curve(ax, df, methods, metric):
    for m in methods:
        mu, h = ci(df[df.method == m], ["x"], metric)
        mu, h = mu.sort_index(), h.sort_index()
        ax.fill_between(mu.index, mu - h, mu + h, color=COL[m], alpha=0.13, lw=0)
        ax.plot(mu.index, mu, color=COL[m], marker=MRK[m], ms=4.5, mec="white", mew=0.7, label=LAB[m], zorder=4 if m == NEW else 3)


def fig_main(df):
    d = df[df.exp == "main"]
    order = ["Best-CQI", PF, DQN, "Round Robin (RR)", "DQN + limit", "PF + limit", "RR + C3 Repair", "DQN + C3 Repair", PFC, OLD, NEW]
    names = ["Best-CQI", "PF", "Base-paper DQN", "Round robin", "DQN + 4-RB limit", "PF + 4-RB limit", "RR + C3", "DQN + C3", "PF + C3", "Previous C1-C5 (PPO)", "Upgraded (this work)"]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.9), sharey=True)
    for a, (k, t, f) in zip(ax, (("outage", "(a) Outage, % (lower is better)", "{:.1f}"), ("quality", "(b) Fleet video quality (higher)", "{:.2f}"), ("weighted_qoe", "(c) Mission-weighted QoE (higher)", "{:.2f}"))):
        mu, h = ci(d, ["method"], k)
        v, e = mu[order].to_numpy(), h[order].to_numpy()
        c = [COL[NEW] if m == NEW else "#b9c4d0" for m in order]
        a.barh(range(len(order)), v, color=c, height=0.66, zorder=2)
        a.errorbar(v, range(len(order)), xerr=e, fmt="none", ecolor="#444444", elinewidth=0.8, capsize=1.6, zorder=3)
        for i, (x, w) in enumerate(zip(v, e)):
            a.text(x + w + 0.012 * v.max(), i, f.format(x), va="center", fontsize=6.8, fontweight="bold" if order[i] == NEW else "normal")
        a.set_xlim(0, v.max() * 1.17)
        a.set_title(t, fontsize=7.2)
        a.grid(axis="y", visible=False)
        a.tick_params(length=0)
    ax[0].set_yticks(range(len(order)), names)
    ax[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_main")


def fig_ablation(sig):
    d = sig[sig.exp == "ablation"].copy()
    d["v"] = d.B.str.partition("|")[2]
    rows = [("no_c1", "Without C1 (argmax seed)"), ("no_policy", "C1 with fixed priorities"), ("averaged", "C1 outputs averaged over UAVs"), ("scalar", "C1 retrained with shared output"), ("no_c2", "Without C2"), ("no_c4", "Without C4"), ("no_c3", "Without C3 repair"), ("no_olla", "Without OLLA (C5)")]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45), sharey=True)
    for a, (k, t, good) in zip(ax, (("quality", "(a) Change in fleet quality", 1), ("weighted_qoe", "(b) Change in weighted QoE", 1), ("outage", "(c) Change in outage (points)", -1))):
        s = d[d.metric == k].set_index("v")
        a.axvline(0, color="#777777", lw=0.9)
        for i, (v, _) in enumerate(rows[::-1]):
            r = s.loc[v]
            x, lo, hi = -r["diff"], -r.ci_high, -r.ci_low
            sigf = lo > 0 or hi < 0
            c = "#9a9a9a" if not sigf else ("#d03b3b" if x * good < 0 else "#008a17")
            a.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round")
            a.plot(x, i, "o", color=c, ms=5.5, mec="white", mew=0.8)
            a.annotate(f"{x:+.2f}" if k != "outage" else f"{x:+.1f}", (x, i), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.3)
        a.set_title(t, fontsize=7.4)
        a.margins(x=0.16)
        a.set_ylim(-0.6, len(rows) - 0.3)
        a.grid(axis="y", visible=False)
        a.tick_params(length=0)
    ax[0].set_yticks(range(len(rows)), [n for _, n in rows[::-1]])
    fig.text(0.5, -0.03, "Variant minus full method, 95 % CI over ten channel seeds. Red = variant is worse, green = better, grey = CI includes zero.", ha="center", fontsize=6.6, color=MUTED)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_ablation")


def fig_c1(df):
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
    d = df[df.exp == "alpha"].copy()
    d["x"] = d.method.str[6:].astype(float)
    m = df[(df.exp == "main") & df.seed.isin(d.seed.unique())]
    for a, k, t in ((ax[0], "quality", "(a) Quality vs. exponent"), (ax[1], "outage", "(b) Outage vs. exponent, %")):
        mu, h = ci(d, ["x"], k)
        a.fill_between(mu.index, mu - h, mu + h, color=COL[PFC], alpha=0.15, lw=0)
        a.plot(mu.index, mu, color=COL[PFC], marker="^", ms=4.5, mec="white", mew=0.7)
        u = ci(m[m.method == NEW], ["method"], k)[0].iloc[0]
        a.axhline(u, color=COL[NEW], lw=1.7)
        a.annotate("Upgraded C1 allocation", (2.0, u), xytext=(0, 4 if k == "quality" else -9), textcoords="offset points", ha="right", fontsize=6.6)
        a.annotate(r"Argmax seed + C3, fixed $\alpha$", (2.0, mu.iloc[-1]), xytext=(0, -30 if k == "quality" else 30), textcoords="offset points", ha="right", fontsize=6.6)
        a.set_xlabel(r"Priority exponent $\alpha$")
        a.set_title(t)
        a.margins(y=0.25)
    H = []
    for p in sorted((OUT / "ckpt").glob("full_*.pkl")):
        with open(p, "rb") as fh:
            h = pd.DataFrame(pickle.load(fh)[1]).set_index("generation").val_objective
        H.append(h)
        ax[2].plot(h.index, h, color="#a9c8ef", lw=0.9)
    h = pd.concat(H, axis=1).mean(axis=1)
    ax[2].plot(h.index, h, color=COL[NEW], marker="o", ms=4, mec="white", mew=0.7)
    ax[2].annotate("mean of three runs", (h.index[0], h.iloc[0]), xytext=(14, 2), textcoords="offset points", ha="left", fontsize=6.6)
    ax[2].set_xlabel("Policy-search generation")
    ax[2].set_title("(c) Validation objective")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_c1")


def fig_c2(df, pr):
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.2))
    sty = {"Last report": ("#8c8c8c", "v", "Last report"), "Previous GRU (wideband shift)": (COL[OLD], "D", "Previous GRU"), "Upgraded per-RB network": (COL[NEW], "o", "Per-RB network")}
    for a, ch, t in ((ax[0], "ar1", "(a) SE error, C5 channel"), (ax[1], "jakes", "(b) SE error, fast fading")):
        for m, (c, k, lb) in sty.items():
            g = pr[(pr.method == m) & (pr.channel == ch)].groupby("delay").rmse.mean()
            a.plot(g.index, g, color=c, marker=k, ms=4.5, mec="white", mew=0.7, label=lb)
        a.set_title(t, fontsize=7.2)
        a.set_ylim(0, 2.0)
    ax[0].legend(loc="upper left", fontsize=6.2, handlelength=1.4)
    d = df[df.exp == "delay"]
    for m, c, mk, ls, lb in ((NEW, COL[NEW], "o", "-", "with C2"), (f"{NEW}|no_c2", "#6a4ce2", "s", (0, (4, 2)), "without C2")):
        mu, h = ci(d[d.method == m], ["x"], "outage")
        ax[2].fill_between(mu.index, mu - h, mu + h, color=c, alpha=0.13, lw=0)
        ax[2].plot(mu.index, mu, color=c, marker=mk, ls=ls, ms=4.5, mec="white", mew=0.7, label=lb)
    ax[2].set_title("(c) Outage, C5 channel, %", fontsize=7.2)
    ax[2].set_ylim(0)
    ax[2].legend(loc="lower right", fontsize=6.4, handlelength=1.8)
    f = df[df.exp == "fast_fading"]
    names = ((PFC, "PF + C3"), (OLD, "Prev."), (f"{NEW}|no_policy_no_c2", "no C2"), (f"{NEW}|no_policy", "C2"))
    mu, h = ci(f, ["method"], "outage")
    for i, (m, _) in enumerate(names):
        ax[3].bar(i, mu[m], 0.66, color=COL.get(m, COL[NEW] if m.endswith("policy") else "#6a4ce2"))
        ax[3].errorbar(i, mu[m], h[m], color="#444444", lw=0.8, capsize=2)
        ax[3].set_ylim(0, 46)
        ax[3].text(i, mu[m] + h[m] + 0.8, f"{mu[m]:.1f}", ha="center", fontsize=6.6)
    ax[3].set_xticks(range(4), [n for _, n in names], fontsize=6.2)
    ax[3].grid(axis="x", visible=False)
    ax[3].set_title("(d) Outage, fast fading, %", fontsize=7.2)
    for i in (0, 1, 2):
        ax[i].set_xlabel("CQI delay, TTIs")
        ax[i].set_xticks([0, 1, 2, 4, 6])
    fig.tight_layout(w_pad=0.7)
    save(fig, "fig_c2")


def fig_c4(df):
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.4))
    p = df[df.exp == "price"].copy()
    p["x"] = p.method.str.split("=").str[1].astype(float)
    q, o = p.groupby("x").quality.mean(), p.groupby("x").outage.mean()
    a = ax[0]
    a.plot(o, q, color=COL[NEW], marker="o", ms=5, mec="white", mew=0.8, zorder=3)
    off = {0.03: (-2, 7), 0.1: (-2, -11)}
    for x in (0.0, 0.005, 0.01, 0.03, 0.1):
        a.annotate(f"{x:g}", (o[x], q[x]), xytext=off.get(x, (0, 7)), textcoords="offset points", ha="center", fontsize=6.4, color=MUTED)
    m = df[(df.exp == "main") & df.seed.isin(p.seed.unique())].groupby("method")[["outage", "quality", "weighted_qoe"]].mean()
    for k in (PFC, OLD, "RR + C3 Repair"):
        a.plot(m.outage[k], m.quality[k], color=COL.get(k, "#8c8c8c"), marker=MRK.get(k, "P"), ms=6, mec="white", mew=0.8, ls="none", zorder=4)
        a.annotate({OLD: "Previous"}.get(k, LAB.get(k, k.replace(" Repair", ""))), (m.outage[k], m.quality[k]), xytext=(6, -3), textcoords="offset points", fontsize=6.6)
    a.annotate("numbers: price", (o.iloc[2], q.iloc[2]), xytext=(-6, -13), textcoords="offset points", fontsize=6.4, color=MUTED)
    a.set_xlabel("Outage, %")
    a.set_title("(a) Quality vs. outage by price")
    a.margins(x=0.13, y=0.15)
    s = df[df.exp == "mission"].copy()
    s["x"] = s.method.str.split("=").str[1].astype(float)
    a = ax[1]
    g = s.groupby("x")[["q_high", "q_med", "q_low"]].mean()
    g = 100 * (g / g.loc[0.0] - 1)
    for k, c, mk, lb in (("q_high", "#257de0", "o", "High"), ("q_med", "#f47230", "s", "Medium"), ("q_low", "#00b894", "^", "Low")):
        a.plot(g.index, g[k], color=c, marker=mk, ms=4.8, mec="white", mew=0.8)
        a.annotate(lb, (g.index[-1], g[k].iloc[-1]), xytext=(6, -2), textcoords="offset points", fontsize=6.6)
    a.axhline(0, color="#777777", lw=0.8)
    a.set_xlim(-0.04, 1.42)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a.set_xlabel("Mission exponent $\\eta$")
    a.set_title("(b) Class quality vs. $\\eta$=0, %")
    a = ax[2]
    g = df[df.exp == "content"].pivot_table(index=["x", "seed"], columns="method", values="quality")
    g = (g[f"{NEW}|aware"] - g[f"{NEW}|blind"]).reset_index(name="d")
    mu = g.groupby("x").d.mean()
    h = stats.t.ppf(0.975, g.seed.nunique() - 1) * g.groupby("x").d.std() / np.sqrt(g.seed.nunique())
    cls = np.array([[0.850, 0.976, 1.150][k % 3] for k in range(20)])
    xs = np.linspace(0, 3, 31)
    th = [(lambda v: (v * np.log10(v / v.mean())).sum())(0.976 + x * (cls - 0.976)) for x in xs]
    a.plot(xs, th, color="#777777", lw=1.1, ls=(0, (4, 3)))
    a.annotate("Proposition 1", (2.3, np.interp(2.3, xs, th)), xytext=(-8, 6), textcoords="offset points", ha="right", fontsize=6.6, color=MUTED)
    a.errorbar(mu.index, mu, h, color=COL[NEW], marker="o", ms=5, mec="white", mew=0.8, capsize=2, lw=1.7)
    a.annotate("simulated", (2, mu.loc[2.0]), xytext=(38, -12), textcoords="offset points", ha="right", fontsize=6.6)
    a.set_xlabel("Spread of $\\theta$ (1 = default)")
    a.set_title("(c) Quality gain from $\\theta$ alone")
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_c4")


def fig_channels(df):
    """T3 and T7: the same methods on three channels."""
    ms = [("Proportional Fair (PF)", "PF"), ("PF, updated per RB", "PF, updated per RB"), ("Round Robin (RR)", "Round robin"), ("RR + C3 Repair", "RR + C3"), (PFC, "PF + C3"), (OLD, "Previous C1-C5"), (NEW, "Upgraded")]
    seeds = df[df.exp == "umaav"].seed.unique()
    base = df[df.exp.isin(["main", "c5_order"]) & df.seed.isin(seeds)]
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.3), sharey=True)
    for a, (d, k, t) in zip(ax, ((base, "outage", "(a) C5 channel: outage, %"), (base, "quality", "(b) C5 channel: quality"),
                                 (df[df.exp == "umaav"], "outage", "(c) UMa-AV: outage, %"), (df[df.exp == "umaav"], "quality", "(d) UMa-AV: quality"))):
        mu, h = ci(d, ["method"], k)
        for i, (m, _) in enumerate(ms):
            a.barh(i, mu[m], 0.66, color=COL[NEW] if m == NEW else "#b9c4d0")
            a.errorbar(mu[m], i, xerr=h[m], color="#444444", lw=0.8, capsize=1.6)
            a.text(mu[m] + h[m] + 0.02 * mu.max(), i, f"{mu[m]:.1f}", va="center", fontsize=6.6)
        a.set_xlim(0, mu[[m for m, _ in ms]].max() * 1.24)
        a.set_title(t, fontsize=7.2)
        a.grid(axis="y", visible=False)
        a.tick_params(length=0)
    ax[0].set_yticks(range(len(ms)), [n for _, n in ms])
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_channels")


def fig_reproduction():
    d = pd.read_csv(OUT / "t8_reproduction.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
    col = {"Proposed / DQN": COL[DQN], "Proportional Fair (PF)": COL[PF], "Best-CQI": COL[NEW], "Round Robin (RR)": COL[PFC]}
    for a, sw, xl in ((ax[0], "bandwidth", "Resource blocks $N$"), (ax[1], "step", "Bitrate step, Mbps")):
        for m, c in col.items():
            g = d[(d.sweep == sw) & (d.method == m)].sort_values("x")
            a.plot(g.x, g.published, color=c, ls=(0, (4, 2)), marker="o", ms=4, mfc="white")
            a.plot(g.x, g.ours, color=c, marker="o", ms=5, mec="white", mew=0.7, label=m.replace("Proportional Fair (PF)", "PF").replace("Round Robin (RR)", "Round robin"))
        a.set_xlabel(xl)
        a.set_xticks(sorted(d[d.sweep == sw].x.unique()))
    ax[0].set_title("(a) Fleet quality vs. bandwidth")
    ax[1].set_title("(b) Fleet quality vs. ladder step")
    h, l = ax[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="#444444", marker="o", ms=4), plt.Line2D([], [], color="#444444", ls=(0, (4, 2)), marker="o", mfc="white", ms=4)]
    fig.legend(h, l + ["ours", "published"], loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.06), columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_reproduction")


def fig_sweeps(df):
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 3.75))
    ms = (PF, DQN, PFC, OLD, NEW)
    base = df[(df.exp == "main") & df.seed.isin(df[df.exp == "fleet"].seed.unique()) & df.method.isin(ms)]
    for j, (e, xl, x0) in enumerate((("fleet", "Number of UAVs $K$", 20), ("bandwidth", "Resource blocks $N$", 52), ("step", "Bitrate step, Mbps", 0.33))):
        d = pd.concat([df[df.exp == e], base.assign(x=x0)])
        if e == "fleet":
            d = d.assign(quality=d.quality / d.x)
        else:
            d = d.assign(quality=d.quality / 20)
        curve(ax[0, j], d, ms, "quality")
        curve(ax[1, j], d, ms, "outage")
        ax[1, j].set_xlabel(xl)
        ax[1, j].set_ylim(0, 100)
        for i in (0, 1):
            ax[i, j].set_xticks(sorted(d.x.unique()))
    ax[0, 0].set_ylabel("Quality per UAV")
    ax[1, 0].set_ylabel("Outage, %")
    for a, t in zip(ax[0], ("(a) Fleet size", "(b) Bandwidth", "(c) Ladder step")):
        a.set_title(t)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.045), handlelength=1.8, columnspacing=1.4)
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    save(fig, "fig_sweeps")


def fig_users(tr):
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
    ms = (DQN, PFC, OLD, NEW)
    for m in ms:
        x = np.sort(tr[m + "/Q"][:, 20:].reshape(-1))
        ax[0].plot(x[::50], (np.arange(len(x)) / len(x))[::50], color=COL[m], label=LAB[m])
    ax[0].set_xlabel("Quality of a UAV in a TTI")
    ax[0].set_title("(a) CDF of quality")
    w = 0.2
    for i, m in enumerate(ms):
        o = 100 * (tr[m + "/R"][:, 20:] <= 0.01).mean(axis=(0, 1)).reshape(4, 5).mean(axis=1)
        ax[1].bar(np.arange(4) + (i - 1.5) * w, o, w * 0.88, color=COL[m])
    ax[1].set_xticks(range(4), ["400", "800", "1200", "1600"])
    ax[1].set_xlabel("Distance ring, m")
    ax[1].set_title("(b) Outage by ring, %")
    ax[1].grid(axis="x", visible=False)
    for m in ms:
        ax[2].plot(np.arange(20, 300), tr[m + "/Q"][0, 20:].sum(axis=1), color=COL[m], lw=1.1)
    ax[2].set_xlabel("TTI (channel seed 42)")
    ax[2].set_title("(c) Fleet quality over time")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), handlelength=1.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_users")


if __name__ == "__main__":
    df = pd.read_csv(OUT / "raw_runs.csv")
    sig = pd.read_csv(OUT / "paired_tests.csv")
    fig_main(df)
    fig_ablation(sig)
    fig_c1(df)
    fig_c2(df, pd.read_csv(OUT / "c2_prediction.csv"))
    fig_c4(df)
    fig_sweeps(df)
    fig_channels(df)
    fig_reproduction()
    fig_users(np.load(OUT / "traces.npz"))
    print("figures in", FIG)
