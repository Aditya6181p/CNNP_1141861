"""Rebuild the LaTeX tables of the paper from the CSV files, and copy the figures next to main.tex."""
from pathlib import Path
import shutil

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT, PAPER = ROOT / "results" / "upgrade_v2", ROOT / "paper"
NEW = "Upgraded (C1-C5)"
MAIN = {"Best-CQI": "Best-CQI", "Proportional Fair (PF)": "PF", "Round Robin (RR)": "Round robin", "Base Paper (DQN)": "Base-paper DQN \\cite{mao}",
        "PF + limit": "PF + 4-RB limit", "DQN + limit": "DQN + 4-RB limit", "RR + C3 Repair": "RR + C3", "DQN + C3 Repair": "DQN + C3", "PF + C3 Repair": "PF + C3",
        "Previous (Attention-PPO)": "Previous C1--C5 (PPO)", NEW: "\\textbf{Upgraded (this work)}", f"{NEW}|reliable": "Upgraded, 3\\% BLER target"}
COLS = [("quality", 2, 1), ("weighted_qoe", 2, 1), ("outage", 1, -1), ("outage_worst", 1, -1), ("p5", 2, 1), ("jain", 3, 1), ("min_rate_met", 1, 1), ("bler", 1, -1), ("aoi", 2, -1), ("over_limit", 1, 0)]
ABL = [("", "Full method"), ("|no_c1", "Without C1 (argmax seed)"), ("|no_policy", "C1, fixed priorities"), ("|averaged", "C1, outputs averaged"), ("|scalar", "C1, shared output"),
       ("|no_c2", "Without C2"), ("|no_c4", "Without C4"), ("|no_c3", "Without C3 repair"), ("|no_olla", "Without OLLA (C5)"), ("|class_weights", "PF + C3, class weights"), ("|oracle", "Oracle channel")]


def write(name, lines):
    (PAPER / name).write_text(" \\\\\n".join(lines) + "\n", encoding="utf-8")


def main():
    d = pd.read_csv(OUT / "raw_runs.csv")
    m = d[d.exp == "main"].groupby("method").mean(numeric_only=True)
    ms = pd.read_csv(OUT / "timing.csv").set_index("method").ms_per_tti
    ms[f"{NEW}|reliable"] = ms[NEW]
    rows = []
    for k, label in MAIN.items():
        cells = []
        for c, p, sign in COLS:
            v = f"{m.loc[k, c]:.{p}f}"
            best = m.loc[list(MAIN), c].max() if sign > 0 else m.loc[list(MAIN), c].min()
            cells.append(f"\\textbf{{{v}}}" if sign and v == f"{best:.{p}f}" else v)
        rows.append(" & ".join([label, *cells, f"{ms[k]:.2f}"]))
    write("tab_main.tex", rows)
    write("tab_abl.tex", [f"{n} & {m.quality[NEW + k]:.2f} & {m.weighted_qoe[NEW + k]:.2f} & {m.outage[NEW + k]:.1f} & {m.outage_worst[NEW + k]:.1f} & {m.bler[NEW + k]:.1f}" for k, n in ABL])
    r = pd.read_csv(OUT / "t8_reproduction.csv")
    r = r[r.sweep == "bandwidth"]
    write("tab_repro.tex", [f"{a} & " + " & ".join(f"{g.published.iloc[0]:.1f} / " + ("--" if pd.isna(g.ours.iloc[0]) else f"{g.ours.iloc[0]:.1f}") for _, g in r[r.method == k].groupby("x"))
                            for k, a in (("Proposed / DQN", "DQN \\cite{mao}"), ("Proportional Fair (PF)", "PF"), ("Round Robin (RR)", "Round robin"), ("Best-CQI", "Best-CQI"))])
    (PAPER / "figures").mkdir(exist_ok=True)
    for f in (OUT / "figures").glob("*.pdf"):
        shutil.copy(f, PAPER / "figures")
    print("tables and figures updated in", PAPER)


if __name__ == "__main__":
    main()
