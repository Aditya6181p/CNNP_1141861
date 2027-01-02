"""STEP 7: figures, LaTeX tables and the number macros of the paper. Everything is read from results/*.csv, nothing is typed by hand."""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import channel
import logbook as log
import step4_upgraded as up
from settings import DATA, MODELS, OUT, ROOT, RUNS, World, seeds
from step5_tune import BASELINES, JOINT, LADDER, PLAIN
from step6_compare import ABLATION, BASE, CEIL, CONDITIONS, FULL, OLD, RULE

FIG, PAPER = OUT / "figures", ROOT / "paper"
BLUE, GREY, DARK, ORANGE = "#1f6fd0", "#a9b1ba", "#5d6b7a", "#e0702a"
INK = "#1d2733"
LOADS = ["20 UAVs, 10 MHz", "30 UAVs, 10 MHz", "40 UAVs, 10 MHz", "20 UAVs, 5 MHz"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b8c1ca",
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": "#e6ebf0", "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})
STEPS = [BASE, "best fixed exponent", "+ RB limit", "+ update within the TTI", "+ safe MCS", "+ forecast", "+ price", "+ weights", FULL]
LABEL = {BASE: "Reference (DQN) [1]", "best fixed exponent": "Reference rule, fixed exponent", "+ RB limit": "+ RB limit per UAV", "+ update within the TTI": "+ averages updated in the TTI", "+ safe MCS": "+ safe MCS choice",
         "+ forecast": "+ per-RB forecast", "+ price": "+ outage price", "+ weights": "+ weights", FULL: "Joint allocation (proposed)",
         "full without safe MCS": "Without safe MCS", "full without forecast": "Without forecast", "full without price": "Without price", "full without weights": "Without weights", "fast mode": "Without swap pass"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{e}", bbox_inches="tight")
        fig.savefig(PAPER / "figures" / f"{name}.{e}", bbox_inches="tight")
    plt.close(fig)
    log.action(f"figure {name} written")


def get(s, part, case, ref=BASE):
    g = s[(s.part == part) & (s.case == case) & (s.reference_model == ref)]
    return g.set_index(["model", "metric"])


def fig_reproduction():
    d = pd.read_csv(OUT / "reproduction.csv")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.35), sharey=True)
    col = {"DQN": ORANGE, "PF": DARK, "Best-CQI": "#7d6bc4", "RR": "#1f9e83"}
    for a, (f, x) in zip(ax, (("Fig. 9", "Resource blocks (20 UAVs)"), ("Fig. 10", "UAVs (52 RBs)"))):
        for n, c in col.items():
            g = d[(d.figure == f) & (d.scheduler == n)]
            v = [int(k.split()[0]) for k in g.x]
            a.plot(v, g.published, color=c, lw=1.3)
            a.plot(v, g.reproduced, color=c, lw=0, marker="o", ms=4, mec="white", mew=0.6, label=n)
        a.set_xlabel(x)
        a.set_xticks(v)
    ax[0].set_ylabel("Total video quality")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5, handletextpad=0.1, columnspacing=1.2)
    save(fig, "fig_reproduction")


def fig_video():
    d = pd.read_csv(DATA / "video_rate_quality.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    col = {"street crossing": ORANGE, "Songdo traffic": "#7d6bc4", "savanna": "#1f9e83", "river": BLUE}
    name = {"street crossing": "Street crossing", "Songdo traffic": "Urban intersection", "savanna": "Savanna", "river": "River, vegetation"}
    for c in col:
        for i, (_, g) in enumerate(d[d["clip"] == c].groupby("view")):
            ax.plot(g.measured_mbps, np.minimum(g.vmaf, 100), color=col[c], lw=1, marker="o", ms=2.2, alpha=0.85, label=name[c] if i == 0 else None)
    ax.set_xscale("log")
    ax.set_xticks([0.33, 0.66, 1.65, 3.3, 9.9], ["0.33", "0.66", "1.65", "3.3", "9.9"])
    ax.minorticks_off()
    ax.set(xlabel="Bitrate (Mbps)", ylabel="VMAF", ylim=(0, 103))
    ax.legend(fontsize=6.8, loc="lower right", frameon=True, framealpha=0.95, edgecolor="none", borderpad=0.2)
    save(fig, "fig_video")


def forecast_check():
    """Forecast error by interference level: last sounding, forecast trained at one level (previous version), forecast trained at several."""
    f = OUT / "forecast_error.csv"
    if not f.exists():
        import engine as E
        rows = []
        for iot in (2, 5, 8, 10, 12):
            for s in seeds("test_final", 8, offset=1000):
                e = channel.tr36777(World(iot_db=float(iot)), 400, s)
                X, y, last = up._collect(e.true, e.seen, e.age, e.pref, 8, 40)
                r = dict(iot=iot, seed=s, last=float(np.sqrt(np.mean((last - y) ** 2))))
                for run in RUNS:
                    for name, p in (("one level", f"previous_{run}.pkl"), ("several levels", f"upgraded_{run}.pkl")):
                        net = pickle.load(open(MODELS / p, "rb"))["net"]
                        mu = np.concatenate([E.forecast(net, X[a:a + 1040], last[a:a + 1040].reshape(20, 52))[0].ravel() for a in range(0, len(y), 1040)])
                        rows.append({**r, "run": run, "model": name, "error": float(np.sqrt(np.mean((mu - y) ** 2)))})
        pd.DataFrame(rows).to_csv(f, index=False)
    return pd.read_csv(f)


def fig_forecast():
    d = forecast_check()
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.95))
    g = d.groupby("iot")["last"].mean()
    ax[0].plot(g.index, g, color=GREY, marker="s", ms=3.5, label="Last sounding")
    for n, c, m in (("one level", ORANGE, "^"), ("several levels", BLUE, "o")):
        g = d[d.model == n].groupby("iot").error.mean()
        ax[0].plot(g.index, g, color=c, marker=m, ms=3.5, label=f"Trained: {n}")
    ax[0].set(xlabel="Interference (dB)", ylabel="RMSE (bit/s/Hz)", title="(a)", ylim=(0, None))
    ax[0].legend(fontsize=6.3, loc="lower left", handlelength=1.3, borderpad=0)
    ax[1].plot([0, 0.75], [0, 0.75], color="#b5b5b5", lw=0.9, ls=(0, (3, 3)))
    for r in RUNS:
        b = pickle.load(open(MODELS / f"forecast_{r}.pkl", "rb"))["bins"]
        ax[1].plot(b["predicted"], b["actual"], color=BLUE, marker="o", ms=2.8, lw=0.9, alpha=0.6)
    ax[1].set(xlabel="Predicted BLER", ylabel="Actual BLER", title="(b)")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_forecast")


def fig_ablation(s):
    fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.2), sharey=True, gridspec_kw=dict(width_ratios=(1.25, 1, 1)))
    y = np.arange(len(STEPS))[::-1]
    for row, case in zip(ax, ABLATION):
        g = get(s, "load", case)
        for a, (k, t, n) in zip(row, (("quality", "quality", 1), ("stall", "stalls (%)", 1), ("bler", "BLER (%)", 1))):
            v = np.array([g.loc[(m, k), "mean"] for m in STEPS])
            h = np.array([g.loc[(m, k), "half"] for m in STEPS])
            col = [ORANGE if m == BASE else BLUE if m == FULL else GREY for m in STEPS]
            a.barh(y, v, 0.68, color=col, xerr=h, error_kw=dict(elinewidth=0.8, ecolor=INK, capsize=1.5))
            for i, b, e in zip(y, v, h):
                a.text(b + e + 0.012 * v.max(), i, f"{b:.{n}f}", va="center", fontsize=7)
            a.set_xlim(0, v.max() * 1.17)
            a.set_title(f"{case.replace(', 10 MHz', '')}: {t}")
            a.grid(axis="y", visible=False)
        row[0].set_yticks(y, [LABEL[m] for m in STEPS])
    fig.tight_layout()
    save(fig, "fig_ablation")


def fig_baselines(s):
    names = [BASE, "Proportional fair + tools", "Max-weight + tools", "Round robin + tools", "Deadline first + tools", FULL]
    short = ["Reference [1]", "PF + tools", "Max-weight + tools", "Round robin + tools", "Deadline first + tools", "Proposed"]
    col = [ORANGE, "#5d6b7a", "#8f9aa6", "#b9c1c9", "#dde2e7", BLUE]
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.25))
    for a, (k, t) in zip(ax, (("quality", "(a) Total video quality"), ("vmaf", "(b) VMAF of the played video"), ("stall", "(c) Stalled playback (%)"))):
        for j, (m, c, l) in enumerate(zip(names, col, short)):
            v = [get(s, "load", x).loc[(m, k)] for x in LOADS]
            a.bar(np.arange(4) + (j - 2.5) * 0.14, [q["mean"] for q in v], 0.135, color=c, label=l, yerr=[q["half"] for q in v] if m != BASE and k != "stall" else None, error_kw=dict(elinewidth=0.6, ecolor=INK))
        a.set_xticks(range(4), ["20 UAVs\n10 MHz", "30 UAVs\n10 MHz", "40 UAVs\n10 MHz", "20 UAVs\n5 MHz"], fontsize=7)
        a.set_title(t)
        a.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=7, columnspacing=1.0, handlelength=1.1)
    save(fig, "fig_baselines")


# ---------------------------------------------------------------------------------------------------------- tables and macros
def pm(r, n, sign=True):
    return f"${r['diff']:+.{n}f}\\pm{r['half']:.{n}f}$"


DIG = dict(quality=1, weighted=1, worst_uav=2, vmaf=1, stall=2, delay=0, bitrate=1, bler=1, gap=1, jain=3)
NAME = dict(quality="Total video quality", weighted="Mission-weighted quality", worst_uav="Quality of the worst UAV", vmaf="VMAF of the played video", stall="Stalled playback (\\%)", delay="Mean video delay (ms)",
            bitrate="Delivered bitrate (Mbps)", bler="Block error rate (\\%)", gap="UAV-TTIs without data (\\%)", jain="Jain index")


def tables(s):
    out = []
    for k, t in NAME.items():
        c = [t]
        for case in LOADS:
            r = get(s, "load", case).loc[(FULL, k)]
            c += [f"{r['reference']:.{DIG[k]}f}", f"{r['mean']:.{DIG[k]}f}", f"{r['half']:.{DIG[k]}f}"]
        out.append(" & ".join(c))
    (PAPER / "tab_main.tex").write_text("\\\\\n".join(out) + "\n")
    out = []
    for m in STEPS:
        c = [LABEL[m].replace(" [1]", "").replace("[1]", "")]
        for case in ABLATION:
            g = get(s, "load", case)
            q = g.loc[(m, "quality")]
            c += [f"{q['mean']:.2f}", "--" if m == BASE else pm(q, 2), *[f"{g.loc[(m, k), 'mean']:.{n}f}" for k, n in (("stall", 2), ("bler", 1), ("gap", 1))]]
        out.append(" & ".join(c))
    (PAPER / "tab_ladder.tex").write_text("\\\\\n".join(out) + "\n")
    out, g = [], get(s, "load", ABLATION[0], FULL)
    for m in [FULL, "fast mode", *[k for k in JOINT if k != FULL]]:
        c = [LABEL[m].replace("Joint allocation (proposed)", "Full scheduler")]
        for k, n in (("quality", 2), ("weighted", 2), ("stall", 2), ("bler", 1)):
            r = g.loc[(m, k)]
            c.append(f"{r['mean']:.{n}f}" if m == FULL else pm(r, n))
        out.append(" & ".join(c))
    (PAPER / "tab_removal.tex").write_text("\\\\\n".join(out) + "\n")
    t = OUT / "timing.csv"
    if t.exists():
        t = pd.read_csv(t).set_index(["uavs", "rbs", "mode"])
        (PAPER / "tab_time.tex").write_text("\\\\\n".join(f"{k} UAVs, {n} RBs & " + " & ".join(f"{t.loc[(k, n, m), c]:.2f}" for m in ("full", "no swap pass") for c in ("median_ms", "p99_ms")) for k, n in ((20, 52), (40, 52), (20, 106))) + "\n")
    out = []
    pairs = [(BASE, None), ("Proportional fair", "Proportional fair + tools"), ("Max-weight", "Max-weight + tools"), ("Round robin", "Round robin + tools"), ("Deadline first", "Deadline first + tools"), (FULL, None)]
    for a, b in pairs:
        for m, lab in ((a, {BASE: "Reference \\cite{mao}", FULL: "Proposed", "Deadline first": "Deadline first \\cite{smec}"}.get(a, a)), (b, "\\quad with basic tools")):
            if m is None:
                continue
            c = [lab]
            for case in LOADS:
                g = get(s, "load", case)
                c += [f"{g.loc[(m, k), 'mean']:.{n}f}" for k, n in (("quality", 1), ("vmaf", 1), ("stall", 1))]
            out.append(" & ".join(c))
    (PAPER / "tab_baselines.tex").write_text("\\\\\n".join(out) + "\n")
    out = []
    for case in CONDITIONS:
        g = get(s, "condition", case)
        q, v, st, b = (g.loc[(FULL, k)] for k in ("quality", "vmaf", "stall", "bler"))
        out.append(" & ".join([case[0].upper() + case[1:].replace("%", "\\%"), f"{q['reference']:.1f}", f"{q['mean']:.1f}", pm(q, 2), pm(v, 1), pm(st, 2), f"{b['reference']:.1f}", f"{b['mean']:.1f}"]))
    (PAPER / "tab_conditions.tex").write_text("\\\\\n".join(out) + "\n")


CASE = {"20": ("load", LOADS[0]), "30": ("load", LOADS[1]), "40": ("load", LOADS[2]), "5": ("load", LOADS[3]), "c:free": ("condition", "error-free channel of the base paper"), "c:int": ("condition", "interference +5 dB")}
MODEL = dict(ref=BASE, full=FULL, lim="+ RB limit", upd="+ update within the TTI", mcs="+ safe MCS", fc="+ forecast", price="+ price", w=RULE, fast="fast mode", nomcs="full without safe MCS", nofc="full without forecast",
             noprice="full without price", now="full without weights", rrt="Round robin + tools", old=OLD, ceil=CEIL, exp="best fixed exponent")


def fill(s):
    """text/*.tex -> sections/*.tex. Every [[case|model|metric|what|digits]] is replaced by the number from summary.csv."""
    import re

    def one(m):
        case, model, metric, what, n = m.group(1).split("|")
        if what == "maxsd":
            b = s[(s.part == "load") & (s.reference_model == BASE) & (s.model == MODEL[model]) & (s.metric == metric)]
            return f"{b.run_sd.max():.{n}f}"
        g, f = get(s, *CASE[case]), get(s, *CASE[case], FULL)
        v = lambda x, k="mean": g.loc[(MODEL[x], metric), k]
        gain = v("full") - v("ref")
        if what in ("step", "absstep"):
            a, b = model.split("-")
            r = v(a) - v(b)
            r = abs(r) if what == "absstep" else r
        else:
            r = {"mean": lambda: v(model), "diff": lambda: v(model, "diff"), "half": lambda: v(model, "half"), "rel": lambda: 100 * (v(model) / v("ref") - 1), "relexp": lambda: 100 * (v(model) / v("exp") - 1), "share": lambda: 100 * (v(model) - v("ref")) / gain,
                 "restshare": lambda: 100 * (v("full") - v(model)) / gain, "adv": lambda: -f.loc[(MODEL[model], metric), "diff"], "negadv": lambda: f.loc[(MODEL[model], metric), "diff"], "advh": lambda: f.loc[(MODEL[model], metric), "half"]}[what]()
        t = f"{r:.{n}f}"
        return f"${t}$" if t.startswith("-") else t

    (PAPER / "sections").mkdir(exist_ok=True)
    d = pd.read_csv(DATA / "video_rate_quality.csv")
    v = d[d.target_mbps == 1.65].vmaf
    err = pd.read_csv(DATA / "video_fit.csv").paper_error.mean()
    for p in sorted((PAPER / "text").glob("*.tex")):
        t = re.sub(r"\[\[([^\]]+)\]\]", one, p.read_text())
        t = t.replace("VIDLOW", f"{v.min():.0f}").replace("VIDHIGH", f"{v.max():.0f}").replace("PAPERERR", f"{err:.2f}")
        (PAPER / "sections" / p.name).write_text(t)


def main():
    log.step(7, "Figures and tables of the paper")
    s = pd.read_csv(OUT / "summary.csv")
    fig_reproduction()
    fig_video()
    fig_forecast()
    fig_ablation(s)
    fig_baselines(s)
    tables(s)
    fill(s)
    log.result("tables written to paper/tab_*.tex")
    return True


if __name__ == "__main__":
    main()
