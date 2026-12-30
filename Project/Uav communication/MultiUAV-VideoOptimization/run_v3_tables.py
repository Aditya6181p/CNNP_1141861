"""Statistics and LaTeX tables from results/upgrade_v3/*.csv: python run_v3_tables.py"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from run_v3_eval import OUT, SCEN, STEPS, WITHOUT

PAPER = Path(__file__).resolve().parent / "paper"
UP = "Upgraded v3"
MAIN = {"Best-CQI": "Best-CQI", "PF": "PF", "DQN (base paper)": "Base-paper DQN \\cite{mao}", "Round Robin": "Round robin", "PF, updated per RB": "PF, updated per RB",
        "PF + limit": "PF, 4-RB limit", "PF per RB + limit": "PF, per RB, 4-RB limit", "M-LWDF": "M-LWDF \\cite{mlwdf}", "EXP/PF": "EXP/PF \\cite{exppf}", "MaxWeight": "Max-Weight \\cite{maxweight}",
        "Best fixed priority": "Best fixed priority", "Best fixed priority, mission": "\\quad with mission weights", "PF + C3": "PF + C3", "PF + C3, mission": "\\quad with mission weights",
        "PF per RB + C3": "PF, per RB + C3", "DQN + C3": "DQN + C3", "Previous PPO": "Earlier C1--C5 (PPO)", UP: "\\textbf{Upgraded (this work)}"}
COLS = [("quality", 2, 1), ("weighted_qoe", 2, 1), ("outage", 1, -1), ("outage_worst", 1, -1), ("p5", 2, 1), ("jain", 3, 1), ("bler", 1, -1), ("goodput", 1, 1), ("aoi", 2, -1)]


def seed_mean(d, m, k):
    return d[d.method == m].groupby("seed")[k].mean()


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def paired(d, a, b, k):
    x = (seed_mean(d, a, k) - seed_mean(d, b, k)).dropna()
    return x.mean(), ci(x), stats.ttest_1samp(x, 0).pvalue


def write(name, rows):
    PAPER.mkdir(exist_ok=True)
    (PAPER / name).write_text(" \\\\\n".join(rows) + "\n", encoding="utf-8")


def main():
    d = pd.read_csv(OUT / "main.csv")
    mu = d.groupby(["method", "seed"]).mean(numeric_only=True).groupby("method").mean()
    rows = []
    for m, label in MAIN.items():
        cells = []
        for k, p, s in COLS:
            v = f"{mu.loc[m, k]:.{p}f}"
            best = mu.loc[list(MAIN), k].max() if s > 0 else mu.loc[list(MAIN), k].min()
            if k in ("quality", "weighted_qoe", "outage"):
                v += f" $\\pm$ {ci(seed_mean(d, m, k)):.{p}f}"
            cells.append(f"\\textbf{{{v}}}" if f"{mu.loc[m, k]:.{p}f}" == f"{best:.{p}f}" else v)
        rows.append(" & ".join([label, *cells]))
    write("tab_main.tex", rows)
    names = {"2 + C2 forecast": "+ C2 forecast", "3 + joint MCS choice": "+ joint MCS choice", "4 + C1 allocation rule": "+ C1 allocation rule", "5 + C4 outage price": "+ C4 outage price", UP: "+ C4 mission weights (\\textbf{full})"}
    abl = [("Best fixed priority", "Best fixed priority")] + [(k, names[k]) for k in [*list(STEPS)[1:], UP]] + [None] + [(k, k[0].upper() + k[1:].replace("%", "\\%")) for k in WITHOUT] + [None] + [
        (UP + " + learned policy", "With learned policy"), (UP + " + C3", "With C3 repair"), ("Upgraded v2", "Previous version"), ("perfect channel knowledge", "Perfect channel knowledge")]
    rows = []
    for a in abl:
        if a is None:
            rows[-1] += " \\\\\\midrule"
            continue
        m, n = a
        rows.append(f"{n} & {mu.quality[m]:.2f} & {mu.weighted_qoe[m]:.2f} & {mu.outage[m]:.1f} & {mu.outage_worst[m]:.1f} & {mu.bler[m]:.1f}")
    txt = " \\\\\n".join(rows).replace("\\midrule \\\\", "\\midrule")
    (PAPER / "tab_abl.tex").write_text(txt + "\n", encoding="utf-8")
    s = pd.read_csv(OUT / "scenarios.csv").groupby(["scenario", "method"])[["outage", "quality"]].mean()
    write("tab_scen.tex", [f"{sc} & " + " & ".join(f"{s.outage[sc, m]:.1f} / {s.quality[sc, m]:.2f}" for m in ("PF, updated per RB", "Best fixed priority", "PF + C3", UP)) for sc in SCEN])

    out = []
    keys = ("quality", "weighted_qoe", "outage", "outage_worst", "bler", "jain", "p5", "goodput", "aoi")
    for part in ("main", "rings", "confirm"):
        x = pd.read_csv(OUT / f"{part}.csv")
        for b in [m for m in x.method.unique() if m != UP]:
            out += [(part, b, k, *paired(x, UP, b, k)) for k in keys]
    t = pd.DataFrame(out, columns=["part", "against", "metric", "difference", "ci95", "p"])
    h = (t.sort_values("p").p * (len(t) - np.arange(len(t)))).cummax().clip(upper=1)
    t["p_holm"] = h
    t.to_csv(OUT / "paired_tests.csv", index=False)
    print(t[(t.part == "main") & t.against.isin(["PF + C3", "PF + C3, mission", "Best fixed priority", "Best fixed priority, mission", "MaxWeight", "Previous PPO", "Upgraded v2", UP + " + learned policy", UP + " + C3", "without OLLA",
          "without retransmission credit", "without C2 forecast", "without C1 allocation rule", "without joint MCS choice", "without C4 outage price", "without C4 mission weights"])].drop(columns=["part"]).round(4).to_string())
    print("comparisons", len(t))
    c = t[(t.part == "confirm") & t.metric.isin(["quality", "weighted_qoe", "outage", "bler"])]
    print("confirmation on untouched seeds, upgraded minus baseline:\n", c.pivot(index="against", columns="metric", values="difference").round(2).to_string())
    print(pd.read_csv(OUT / "confirm.csv").groupby("method")[list(keys)].mean().round(3).to_string())
    print("largest Holm p, confirmation:", c.p_holm.max())
    r = d[d.method == UP].groupby("run")[list(keys)].mean()
    print("spread over the five training runs (min, max):\n", r.agg(["min", "max"]).round(3).to_string())
    print("share of placements where the upgraded method is better than PF + C3:", {k: float(((seed_mean(d, UP, k) - seed_mean(d, "PF + C3", k)) * g > 0).mean()) for k, g in (("quality", 1), ("weighted_qoe", 1), ("outage", -1))})
    (PAPER / "figures").mkdir(exist_ok=True)
    for f in (OUT / "figures").glob("*.pdf"):
        shutil.copy(f, PAPER / "figures")


if __name__ == "__main__":
    main()
