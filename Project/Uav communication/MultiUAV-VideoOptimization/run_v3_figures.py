"""Draw the v3 figures from results/upgrade_v3/*.csv: python run_v3_figures.py"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_upgrade_figures as base
from run_v3_eval import OUT, SCEN, STEPS
from run_v3_train import RUNS

base.FIG = OUT / "figures"
INK, MUTED, ci, save = base.INK, base.MUTED, base.ci, base.save
UP, BF, PC, PR, P0 = "Upgraded v3", "Best fixed priority", "PF + C3", "PF, updated per RB", "PF"
COL = {UP: "#257de0", BF: "#f47230", PC: "#00b894", PR: "#f2a600", P0: "#8c8c8c", "Upgraded v2": "#7aa7d9"}
MRK = {UP: "o", BF: "s", PC: "^", PR: "D", P0: "v"}
LAB = {UP: "Upgraded (this work)", BF: "Best fixed priority", PC: "PF + C3", PR: "PF, updated per RB", P0: "PF"}


def read(name):
    d = pd.read_csv(OUT / f"{name}.csv")
    return d[d.part == name] if name != "trace" else d


def lines(ax, d, x, metric, methods, xs=None):
    for m in methods:
        mu, h = ci(d[d.method == m], [x], metric)
        mu, h = mu.sort_index(), h.sort_index()
        pos = mu.index.to_numpy(float) if xs is None else np.array([xs[v] for v in mu.index])
        ax.fill_between(pos, mu - h, mu + h, color=COL[m], alpha=0.14, lw=0)
        ax.plot(pos, mu, color=COL[m], marker=MRK[m], ms=4.5, mec="white", mew=0.7, label=LAB[m], zorder=4 if m == UP else 3)


def fig_main():
    d = read("main")
    order = ["PF", "DQN (base paper)", "PF, updated per RB", "Round Robin", "M-LWDF", "PF + limit", "PF per RB + limit", "EXP/PF", "MaxWeight", "Best fixed priority, mission", BF,
             "PF per RB + C3", "DQN + C3", "PF + C3, mission", PC, "Previous PPO", "Upgraded v2", UP]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 3.9), sharey=True)
    for a, (k, t, f) in zip(ax, (("outage", "(a) Outage, % (lower is better)", "{:.1f}"), ("quality", "(b) Fleet quality (higher)", "{:.2f}"), ("weighted_qoe", "(c) Mission-weighted QoE (higher)", "{:.2f}"))):
        mu, h = ci(d, ["method"], k)
        v, e = mu[order].to_numpy(), h[order].to_numpy()
        c = [COL[UP] if m == UP else "#9dbde2" if m == "Upgraded v2" else "#c3ccd6" for m in order]
        a.barh(range(len(order)), v, color=c, height=0.68, zorder=2)
        a.errorbar(v, range(len(order)), xerr=e, fmt="none", ecolor="#444444", elinewidth=0.8, capsize=1.4, zorder=3)
        for i, (x, w) in enumerate(zip(v, e)):
            a.text(x + w + 0.012 * v.max(), i, f.format(x), va="center", fontsize=6.5, fontweight="bold" if order[i] == UP else "normal")
        a.set_xlim(0, v.max() * 1.18)
        a.set_title(t, fontsize=7.2)
        a.grid(axis="y", visible=False)
        a.tick_params(length=0)
    names = {"DQN (base paper)": "Base-paper DQN", BF: "Best fixed priority", UP: "Upgraded (this work)", "Upgraded v2": "Upgraded, previous version", "Previous PPO": "Earlier C1-C5 (PPO)"}
    ax[0].set_yticks(range(len(order)), [names.get(m, m) for m in order])
    ax[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_main")


def fig_steps():
    """What each part contributes, added one at a time to the best classical rule."""
    d = read("main")
    st = list(STEPS) + [UP]
    names = ["Best fixed priority", "+ C2 forecast", "+ joint MCS choice", "+ C1 allocation rule", "+ C4 outage price", "+ C4 mission weights"]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.4), sharey=True)
    for a, (k, t) in zip(ax, (("outage", "(a) Outage, %"), ("quality", "(b) Fleet quality"), ("weighted_qoe", "(c) Mission-weighted QoE"))):
        mu, h = ci(d[d.method.isin(st)], ["method"], k)
        v, e = mu[st].to_numpy(), h[st].to_numpy()
        y = np.arange(len(st))[::-1]
        span = v.max() - v.min()
        for i in range(1, len(st)):
            a.plot([v[i - 1], v[i]], [y[i], y[i]], color="#9dbde2" if (v[i] < v[i - 1]) == (k == "outage") else "#f3b08e", lw=5, solid_capstyle="butt", zorder=2)
            a.plot([v[i - 1]] * 2, [y[i - 1], y[i]], color="#b5b5b5", lw=0.8, zorder=1)
        a.errorbar(v, y, xerr=e, fmt="o", color=COL[UP], ecolor="#444444", elinewidth=0.8, ms=4.5, mec="white", mew=0.7, zorder=4)
        for x, yy in zip(v, y):
            a.annotate(f"{x:.1f}" if k == "outage" else f"{x:.2f}", (x, yy), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5)
        a.set_xlim(v.min() - 0.14 * span, v.max() + 0.14 * span)
        a.set_ylim(-0.5, len(st) - 0.3)
        a.set_title(t)
        a.tick_params(length=0)
    ax[0].set_yticks(np.arange(len(st))[::-1], names)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_steps")


def fig_limit():
    d = read("limit")
    lim = sorted(d.limit.unique())
    xs = {v: i for i, v in enumerate(lim)}
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for a, (k, t) in zip(ax, (("outage", "(a) Outage, %"), ("quality", "(b) Fleet quality"))):
        lines(a, d, "limit", k, (P0, PR, BF, UP), xs)
        a.axvline(xs[4], color="#b5b5b5", lw=0.8, ls=(0, (3, 3)), zorder=1)
        a.set_xticks(range(len(lim)), ["none" if v == 999 else str(int(v)) for v in lim])
        a.set_xlabel("Most RBs one UAV may hold")
        a.set_title(t)
    ax[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_limit")


def fig_training():
    from run_v3_eval import load, make_config
    from uav_opt.tables import CQI_SE_TABLE
    from uav_opt.upgrade.worlds import make_world
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
    pol = []
    for r in RUNS:
        with open(OUT / "ckpt" / f"predictor_{r}.pkl", "rb") as f:
            c = np.sqrt(pickle.load(f)[1])
        ax[0].plot(range(1, len(c) + 1), c, color=COL[UP], lw=1.1, alpha=0.75)
        with open(OUT / "ckpt" / f"policy_{r}.pkl", "rb") as f:
            h = pickle.load(f)[1]
        y = np.array([v["val_objective"] for v in h])
        pol.append(y - y[0])
        ax[1].plot([v["generation"] for v in h], y - y[0], color=COL[UP], lw=0.9, alpha=0.5)
    ax[1].plot([v["generation"] for v in h], np.mean(pol, axis=0), color=INK, lw=1.8)
    ax[1].axhline(0, color="#b5b5b5", lw=0.8)
    ax[0].set(title="(a) C2 training error, 5 runs", xlabel="Epoch", ylabel="RMSE of SE (bit/s/Hz)")
    ax[1].set(title="(b) C1 policy, 5 runs and mean", xlabel="Generation", ylabel="Validation gain over fixed settings")
    cfg, rows = make_config(), []
    for w, n in (("random", "Default"), ("random_umaav", "UMa-AV"), ("random_jakes", "Fast fading")):
        for s in range(5001, 5005):
            ep = make_world(w, cfg).generate(K=20, N=52, T=300, seed=s)
            true = CQI_SE_TABLE[ep.cqi_true][20:]
            rows.append((n, "last", np.sqrt(((CQI_SE_TABLE[ep.cqi_obs][20:] - true) ** 2).mean())))
            rows += [(n, "c2", np.sqrt(((load("predictor", r).predict_episode(ep)[0][20:] - true) ** 2).mean())) for r in RUNS]
    e = pd.DataFrame(rows, columns=["w", "m", "v"]).groupby(["w", "m"], sort=False).v.mean().unstack()
    x = np.arange(3)
    for i, (m, c, l) in enumerate((("last", "#c3ccd6", "Last report"), ("c2", COL[UP], "C2 forecast"))):
        ax[2].bar(x + (i - 0.5) * 0.36, e[m], 0.34, color=c, label=l)
        for xx, v in zip(x, e[m]):
            ax[2].text(xx + (i - 0.5) * 0.36, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
    ax[2].set_xticks(x, e.index)
    ax[2].set_ylim(0, e.max().max() * 1.25)
    ax[2].grid(axis="x", visible=False)
    ax[2].set_title("(c) Forecast error by channel")
    ax[2].legend(loc="upper left")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_training")
    e.to_csv(OUT / "forecast_error.csv")


def fig_scenarios():
    d = read("scenarios")
    sc = list(SCEN)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 3.0), sharey=True)
    ms = (PC, PR, BF, UP)
    ref = ci(d[d.method == BF], ["scenario"], "quality")[0]
    for a, k in zip(ax, ("outage", "quality")):
        for m in ms:
            mu, h = ci(d[d.method == m], ["scenario"], k)
            v = mu[sc] if k == "outage" else 100 * (mu[sc] / ref[sc] - 1)
            a.scatter(v, range(len(sc)), color=COL[m], marker=MRK[m], s=34, edgecolor="white", linewidth=0.7, label=LAB[m], zorder=4 if m == UP else 3)
        a.grid(axis="y", visible=False)
        for i in range(len(sc)):
            a.axhline(i, color="#eeeeee", lw=0.8, zorder=0)
        a.tick_params(length=0)
    ax[0].set_yticks(range(len(sc)), sc)
    ax[0].set_title("(a) Outage, %")
    ax[1].set_title("(b) Fleet quality against the best fixed priority, %")
    ax[1].axvline(0, color="#b5b5b5", lw=0.8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    save(fig, "fig_scenarios")


def fig_long():
    d = pd.read_csv(OUT / "long.csv")
    t = d[d.part == "trace"].copy()
    t["x"] = 0.5 * t.half_second + 0.25
    m = read("main")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    lines(ax[0], t, "x", "outage", (PR, BF, UP))
    ax[0].set(title="(a) Ten-second runs, outage per half second, %", xlabel="Time (s)")
    ax[0].set_ylim(0, 52)
    ax[0].legend(loc="upper left", ncol=2)
    p = m.groupby(["method", "seed"]).outage.mean().unstack(0)
    for k in (PC, BF):
        ax[1].scatter(p[k], p[UP], s=12, color=COL[k], marker=MRK[k], edgecolor="white", linewidth=0.4, label=f"against {LAB[k]}")
    hi = max(p[PC].max(), p[BF].max()) * 1.05
    ax[1].plot([0, hi], [0, hi], color="#999999", lw=0.8, ls=(0, (3, 3)))
    ax[1].text(hi * 0.60, hi * 0.66, "equal outage", fontsize=6.5, color=MUTED, rotation=35, rotation_mode="anchor")
    ax[1].set(title="(b) 100 random placements, outage in %", xlabel="Baseline", ylabel="Upgraded (this work)", xlim=(0, hi), ylim=(0, hi))
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_long")


def fig_price():
    d = read("price")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    g = d.groupby(["method", "price"])[["outage", "quality", "q_high", "q_low", "weighted_qoe"]].mean().reset_index()
    for m, c, mk, l in ((UP, COL[UP], "o", "Upgraded, price 0 to 0.25"), ("Fixed priority, per RB + limit", COL[BF], "s", "Fixed priority, exponent 0.4 to 2")):
        x = g[g.method == m].sort_values("price")
        ax[0].plot(x.outage, x.quality, color=c, marker=mk, ms=4.5, mec="white", mew=0.7, label=l)
    x = g[(g.method == UP)]
    for p in (0.0, 0.02, 0.065, 0.25):
        r = x[np.isclose(x.price, p)].iloc[0]
        ax[0].annotate(f"{p:g}", (r.outage, r.quality), xytext=(4, 4), textcoords="offset points", fontsize=6.5)
    ax[0].set(title="(a) Quality against outage", xlabel="Outage, %", ylabel="Fleet quality")
    ax[0].legend(loc="lower left")
    x = g[g.method == "Upgraded v3, mission exponent"].sort_values("price")
    for k, c, mk, l in (("q_high", COL[UP], "o", "High-priority UAVs"), ("quality", "#8c8c8c", "D", "All UAVs"), ("q_low", COL[BF], "s", "Low-priority UAVs")):
        v = 100 * (x[k] / x[k].iloc[0] - 1)
        ax[1].plot(x.price, v, color=c, marker=mk, ms=4.5, mec="white", mew=0.7, label=l)
    ax[1].set(title="(b) Quality change from mission weights, %", xlabel="Mission exponent")
    ax[1].legend(loc="lower left")
    fig.tight_layout()
    save(fig, "fig_price")


def fig_sensitivity():
    d = read("sensitivity")
    base_cases = ["table values", "theta, beta random", "mission weights independent of class", "all random", "one class only", "class order reversed"]
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw=dict(width_ratios=(1.35, 1)))
    q = d.groupby(["case", "seed", "method"]).weighted_qoe.mean().unstack()
    y = np.arange(len(base_cases))[::-1]
    for i, c in zip(y, base_cases):
        g = 100 * (q.loc[c][UP] / q.loc[c][[BF, "Best fixed priority, mission"]].max(axis=1) - 1)
        ax[0].scatter(g, i + np.random.default_rng(0).uniform(-0.16, 0.16, len(g)), s=7, color="#9dbde2", lw=0)
        ax[0].plot([g.mean()] * 2, [i - 0.28, i + 0.28], color=INK, lw=1.8)
        ax[0].text(1.01, i, f"{g.mean():+.1f} %", transform=ax[0].get_yaxis_transform(), va="center", fontsize=6.8)
    ax[0].set_yticks(y, base_cases)
    ax[0].axvline(0, color="#999999", lw=0.8)
    ax[0].set_title("(a) Gain in weighted QoE over the best fixed rule")
    ax[0].grid(axis="y", visible=False)
    mis = ["table values", "20 % of classes misreported", "50 % of classes misreported", "100 % of classes misreported"]
    mu, h = ci(d[d.method == UP], ["case"], "weighted_qoe")
    ax[1].errorbar(range(4), mu[mis], yerr=h[mis], color=COL[UP], marker="o", ms=4.5, mec="white", capsize=2, elinewidth=0.8, label="Upgraded")
    b = d[(d.case == "table values")].groupby("method").weighted_qoe.mean()
    ax[1].axhline(b["Best fixed priority, mission"], color=COL[BF], lw=1.4, ls=(0, (4, 2)), label="Best fixed rule, correct classes")
    ax[1].set_xticks(range(4), ["0", "20", "50", "100"])
    ax[1].set(title="(b) Wrong class information", xlabel="UAVs with a random class, %", ylabel="Weighted QoE")
    ax[1].set_ylim(41.4, 45.4)
    ax[1].legend(loc="upper right")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig_sensitivity")


if __name__ == "__main__":
    import sys
    for f in (fig_main, fig_steps, fig_limit, fig_training, fig_scenarios, fig_long, fig_price, fig_sensitivity):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]:
            f()
            print(f.__name__, "done")
