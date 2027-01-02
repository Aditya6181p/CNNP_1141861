"""STEP 6: the comparison on test seeds that no earlier step has used.

6a  four load cases: base paper, four other schedulers (as published and with our basic tools), upgraded model
6b  ablation by adding parts, for 20 and 40 UAVs, and by removing parts from the full model
6c  changed conditions, no retraining

How the intervals are calculated: every placement is played with all five training runs; the five results are averaged, so a placement
counts once. The table shows the mean difference to the reference over placements and its 95 % Student-t interval (paired, because both
schedulers see the same channel and the same random numbers). `run_sd` is the spread of the mean over the five training runs.
"""
import json
import pickle
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

import channel
import logbook as log
import step3_base_paper as base
import step4_upgraded as up
from metrics import summary
from settings import DATA, MISSION, OUT, ROOT, RUNS, World, seeds
from step2_video import VIEWS
from step5_tune import BASELINES, JOINT, LADDER, PLAIN

BASE, FULL, RULE, CEIL, OLD = "Base paper", "joint allocation (full)", "+ weights", "base rule, best exponent per case", "previous version"
CONDITIONS = {
    "RB groups of 4": dict(unit=4), "UAV speed 3 m/s": dict(speed=3.0), "UAV speed 30 m/s": dict(speed=30.0), "error-free channel of the base paper": None,
    "UAV positions of the base paper": dict(rings=True), "sounding every 10 ms": dict(srs_period=10), "interference +5 dB": dict(iot_db=10.0),
}
ABLATION = ("20 UAVs, 10 MHz", "40 UAVs, 10 MHz")
METRICS = ["quality", "weighted", "worst_uav", "vmaf", "stall", "delay", "bitrate", "bler", "gap", "jain"]


def names_for(part, case, i):
    if part == "condition":
        return [RULE, FULL] + ([OLD] if case == "interference +5 dB" else [])
    n = [*PLAIN, *BASELINES, RULE, FULL]
    if case in ABLATION:
        n += [k for k in LADDER if k != RULE] + [OLD, "full without price"]
        if i < 20 and case == ABLATION[0]:
            n += [k for k in JOINT if k not in (FULL, "full without price")] + ["fast mode"]
    return n


def _job(a):
    part, case, i, seed, T, runs = a
    var = json.loads((DATA / "variants.json").read_text())
    unit, ideal, dqn = 1, False, base.MAIN
    if part == "load":
        w, dqn = World(**base.CASES[case]), case
    else:
        ideal = CONDITIONS[case] is None
        w = replace(World(), **(CONDITIONS[case] or {}))
        unit = w.unit
    if ideal:
        b = json.loads((DATA / "calibration.json").read_text())
        ep = channel.base_paper(20, 52, T, seed, qmax=b["qmax"], p_rb=b["p_rb"], p_all=b["p_all"])
    else:
        ep = channel.tr36777(w, T, seed)
    rng = np.random.default_rng(seed + 1)
    mission, view = rng.choice(MISSION, w.K), rng.integers(0, VIEWS, w.K)
    rows = []

    def add(name, run, out):
        rows.append(dict(part=part, case=case, model=name, run=run, seed=seed, **summary(out[0], out[1], out[2], mission=mission, view=view)))

    for r in runs:
        b = base.load("paper" if ideal else "tr", dqn, r)
        add(BASE, r, base.play(ep, -1.0, b["floor"], b["net"], ideal, unit, seed))
    if part == "load":
        c = json.loads((DATA / "base_best_fixed.json").read_text())[case]
        add(CEIL, 0, base.play(ep, c["alpha"], c["floor"], None, ideal, unit, seed))
    models = {r: up.load(r) for r in runs}
    for n in names_for(part, case, i):
        kw = var[FULL if n == "fast mode" else n]["setting"] if n != OLD else {}
        if n == "fast mode":
            kw = {**kw, "sweep": False}
        learned = n == OLD or kw["safe"] or kw["use_net"]   # otherwise nothing in the scheduler was trained: one run is enough
        for r in runs if learned else runs[:1]:
            m = models[r] if n != OLD else pickle.load(open(ROOT / "models" / f"previous_{r}.pkl", "rb"))
            add(n, r, up.play(ep, m, mission, unit=unit, seed=seed, ideal=ideal, **kw))
    return rows


def table(d, ref, metrics=METRICS):
    """Mean, run-to-run spread and paired difference to `ref` with a 95 % interval, for every model."""
    m = d.groupby(["model", "seed"])[metrics].mean()
    runs = d.groupby(["model", "run"])[metrics].mean().groupby("model").std()
    rows = []
    for n in d.model.unique():
        x = m.loc[n]
        z = (x - m.loc[ref].loc[x.index])
        h = stats.t.ppf(0.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
        for k in metrics:
            rows.append(dict(model=n, metric=k, n=len(z), mean=x[k].mean(), run_sd=runs.loc[n, k], reference=m.loc[ref].loc[x.index][k].mean(), diff=z[k].mean(), half=h[k], better=float((z[k] > 0).mean())))
    return pd.DataFrame(rows)


def main(workers=2, quick=False):
    log.step(6, "Comparison, ablation and changed conditions on fresh test seeds")
    n, few, T, runs = (3, 2, 3000, RUNS[:1]) if quick else (40, 20, 5000, RUNS)
    f = OUT / ("raw_quick.csv" if quick else "raw.csv")
    jobs = [("load", c, i, s, T, runs) for i in range(n) for j, c in enumerate(base.CASES) for s in seeds("test_final", 1, offset=100 * j + i)]
    jobs += [("condition", c, i, s, T, runs) for i in range(few) for j, c in enumerate(CONDITIONS) for s in seeds("test_final", 1, offset=500 + 50 * j + i)]
    if f.exists():
        seen = set(map(tuple, pd.read_csv(f, usecols=["part", "case", "seed"]).drop_duplicates().values))
        jobs = [j for j in jobs if (j[0], j[1], j[3]) not in seen]
    log.action(f"{len(jobs)} episodes of {T / 1000:.0f} s left to play")
    t = time.time()
    with Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(_job, jobs)):
            pd.DataFrame(r).to_csv(f, mode="a", index=False, header=not f.exists())
            if (i + 1) % max(len(jobs) // 20, 1) == 0:
                log.action(f"{i + 1}/{len(jobs)} episodes after {time.time() - t:.0f} s")
    return report(pd.read_csv(f), quick)


def report(d, quick=False):
    tail, ok = "_quick" if quick else "", True
    res = []
    for (part, case), g in d.groupby(["part", "case"], sort=False):
        res.append(table(g, BASE).assign(part=part, case=case, reference_model=BASE))
        res.append(table(g[g.seed.isin(g[g.model == FULL].seed.unique())], FULL).assign(part=part, case=case, reference_model=FULL))
    s = pd.concat(res)
    s.to_csv(OUT / f"summary{tail}.csv", index=False)
    b = s[s.reference_model == BASE]
    for (part, case), g in b.groupby(["part", "case"], sort=False):
        log.table(g.pivot(index="model", columns="metric", values="mean")[METRICS].loc[g.model.unique()].round(2), f"{part}: {case}")
        q = g[(g.model == FULL) & (g.metric == "quality")].iloc[0]
        ok &= log.check(f"{case}: higher quality than the base paper", q["diff"] - (0 if quick else q.half) > 0, f"{q.reference:.2f} -> {q['mean']:.2f}, difference {q['diff']:+.2f} +- {q.half:.2f}")
        a, c = (g[(g.model == FULL) & (g.metric == k)].iloc[0] for k in ("bler", "stall"))
        log.check(f"{case}: no more block errors than the base paper", a["diff"] <= 0, f"{a.reference:.1f} % -> {a['mean']:.1f} %")
        log.check(f"{case}: no more stalls than the base paper", c["diff"] <= 0, f"{c.reference:.2f} % -> {c['mean']:.2f} %")
    return ok


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        report(pd.read_csv(OUT / "raw.csv"))
    else:
        main(quick="--quick" in sys.argv)
