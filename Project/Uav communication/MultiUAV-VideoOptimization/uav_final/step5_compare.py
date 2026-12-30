"""STEP 5: base paper against upgraded model. Only these two are compared.

5a  four load cases on the realistic channel (test seeds, never used before),
5b  changed conditions, including the base paper's own error-free channel,
5c  what each contribution brings (ablation of the upgraded model),
5d  fairness check: how much of the gain remains if the base rule receives our other tools too?
Every number is a mean over placements; both models see the same channels and the same random numbers.
"""
import json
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
from settings import DATA, MISSION, OUT, RUNS, World, seeds
from step2_video import VIEWS

BASE, UP = "Base paper", "Upgraded"
CEILING = "Base paper, best fixed exponent"  # not a third competitor: a check that weak DQN training does not explain the gain
CONDITIONS = {
    "UAV speed 3 m/s": dict(speed=3.0), "UAV speed 30 m/s": dict(speed=30.0), "sounding every 10 ms": dict(srs_period=10), "stronger interference (+5 dB)": dict(iot_db=10.0),
    "base-paper positions (400 to 1600 m)": dict(rings=True), "RB groups of 4 (NR type 0)": dict(unit=4),
}
PARTS = {  # contribution 1, 2 and 3 removed one at a time
    "Upgraded (full)": {},
    "1: without joint allocation (best per-RB rule instead)": dict(rule=1),
    "1: without the safe MCS choice": dict(safe=False),
    "2: without the channel forecast": dict(use_net=False),
    "3: without the outage price": dict(price=0.0),
    "3: without the stall guard": dict(guard=0.0),
    "3: without mission weights": dict(eta=0.0),
}
SHOW = {"quality": ("Video quality (sum, Eq. 18)", 1, 2), "weighted": ("Mission-weighted quality", 1, 2), "worst_uav": ("Quality of the worst UAV", 1, 2), "vmaf": ("VMAF of the played video", 1, 1),
        "stall": ("Stalled playback (%)", -1, 2), "delay": ("Mean video delay (ms)", -1, 0), "bitrate": ("Delivered bitrate (Mbps)", 1, 1), "bler": ("Block errors (%)", -1, 1), "gap": ("TTIs without delivery (%)", -1, 1), "jain": ("Jain fairness", 1, 3)}


def one(ep, seed, unit, ideal, runs, case, extra=()):
    """Both models on one episode."""
    K = ep.true.shape[1]
    rng = np.random.default_rng(seed + 1)
    mission, view = rng.choice(MISSION, K), rng.integers(0, VIEWS, K)
    rows = []
    for r in runs:
        b = base.load("paper" if ideal else "tr", case, r)
        R, X, B, _, _ = base.play(ep, -1.0, b["floor"], b["net"], ideal, unit, seed)
        rows.append(dict(model=BASE, run=r, seed=seed, **summary(R, X, B, mission=mission, view=view)))
        if not ideal and r == runs[0]:
            c = json.loads((DATA / "base_best_fixed.json").read_text())[case]
            R, X, B, _, _ = base.play(ep, c["alpha"], c["floor"], None, ideal, unit, seed)
            rows.append(dict(model=CEILING, run=0, seed=seed, **summary(R, X, B, mission=mission, view=view)))
        m = up.load(r)
        for name, kw in (extra or (("Upgraded", {}),)):
            R, X, B, _, _ = up.play(ep, m, mission, unit=unit, seed=seed, ideal=ideal, **kw)
            rows.append(dict(model=name, run=r, seed=seed, **summary(R, X, B, mission=mission, view=view)))
    return rows


def _job(a):
    part, name, seed, T, runs = a
    unit, ideal, case, extra = 1, False, base.MAIN, ()
    if part == "load":
        case = name
        ep = channel.tr36777(World(**base.CASES[name]), T, seed)
    elif part == "condition" and name == "base-paper channel (error-free)":
        b = json.loads((DATA / "calibration.json").read_text())
        ep, ideal = channel.base_paper(20, 52, T, seed, qmax=b["qmax"], p_rb=b["p_rb"], p_all=b["p_all"]), True
    elif part == "condition":
        w = replace(World(), **CONDITIONS[name])
        unit = w.unit
        ep = channel.tr36777(w, T, seed)
    else:
        rule = json.loads((DATA / "fair_rule.json").read_text())
        ep = channel.tr36777(World(), T, seed)
        extra = [(n, {**kw, **(rule if kw.get("rule") else {})}) for n, kw in PARTS.items()] + [("Upgraded, fast mode", dict(sweep=False))]
    return [dict(part=part, case=name, **r) for r in one(ep, seed, unit, ideal, runs, case, extra)]


# ------------------------------------------------------------------------------------------------------ 5d fairness rule
def _fair(a):
    m = up.load(1)
    out = []
    for i, w in enumerate((World(), World(K=40), World(N=25))):
        for s in seeds("tune", 3, offset=200 + 10 * i):
            ep = channel.tr36777(w, 2500, s)
            ms = np.random.default_rng(s).choice(MISSION, w.K)
            R, X, B, _, _ = up.play(ep, m, ms, rule=1, **a)
            out.append(up.objective(summary(R, X, B, mission=ms), w.K))
    return float(np.mean(out)), a


def tune_fair_rule(workers=2):
    """The per-RB rule of the base paper with OUR forecast, outage price, stall guard, RB limit and MCS choice, tuned like our model."""
    f = DATA / "fair_rule.json"
    if f.exists():
        return
    grid = [dict(r_alpha=a, r_bonus=b, share=s, guard=g) for a in (0.5, 0.75, 1.0, 1.5) for b in (0.0, 0.5, 2.0, 5.0) for s in (1.5, 3.0) for g in (0.0, 0.25)]
    with Pool(workers) as p:
        best = max(p.map(_fair, grid, chunksize=2), key=lambda v: v[0])
    f.write_text(json.dumps(best[1]))
    log.action(f"5d: strengthened per-RB rule tuned over {len(grid)} settings: {best[1]}, objective {best[0]:.2f}")


# --------------------------------------------------------------------------------------------------------------- report
def compare(d, a=UP, b=BASE):
    """Paired difference over placements after averaging the training runs, with a 95 % interval."""
    m = d.groupby(["model", "seed"]).mean(numeric_only=True)
    rows = []
    for k, (label, sign, digits) in SHOW.items():
        if k not in m:
            continue
        x, y = m.loc[a, k], m.loc[b, k]
        z = x - y
        h = stats.t.ppf(0.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
        rows.append({"metric": label, b: round(y.mean(), digits), a: round(x.mean(), digits), "difference": f"{z.mean():+.{digits}f} (+-{h:.{digits}f})", "better in": f"{100 * (z * sign > 0).mean():.0f} %",
                     "p": f"{stats.ttest_1samp(z, 0).pvalue:.0e}" if z.std() > 0 else "-"})
    return pd.DataFrame(rows).set_index("metric")


def main(workers=2, quick=False):
    log.step(5, "Base paper against upgraded model")
    OUT.mkdir(exist_ok=True)
    log.issue("a per-millisecond outage says little about buffered video, so the main metrics are now quality, played VMAF, stall time and delay")
    tune_fair_rule(workers)
    n, T, runs = (4, 3000, RUNS[:1]) if quick else (40, 5000, RUNS)
    few = 4 if quick else 20
    jobs = [("load", c, s, T, runs) for i, c in enumerate(base.CASES) for s in seeds("test", n, offset=100 * i)]
    names = [*CONDITIONS, "base-paper channel (error-free)"]
    jobs += [("condition", c, s, T, runs[:3]) for i, c in enumerate(names) for s in (seeds("test_paper", few, offset=500) if "error-free" in c else seeds("test", few, offset=400 + 50 * i))]
    jobs += [("ablation", base.MAIN, s, T, runs[:3]) for s in seeds("test", few, offset=0)]
    log.action(f"{len(jobs)} episodes of {T / 1000:.0f} s; both models get the same channel, link, retransmissions and random numbers")
    rows, t = [], time.time()
    with Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(_job, jobs)):
            rows += r
            if (i + 1) % max(len(jobs) // 10, 1) == 0:
                log.action(f"{i + 1}/{len(jobs)} episodes done after {time.time() - t:.0f} s")
    d = pd.DataFrame(rows)
    d.to_csv(OUT / ("comparison_quick.csv" if quick else "comparison.csv"), index=False)
    return report(d, quick)


def report(d, quick=False):
    ok = True
    load = d[d.part == "load"]
    for c in base.CASES:
        t = compare(load[load.case == c])
        t.to_csv(OUT / f"table_{c.replace(' ', '').replace(',', '_')}{'_quick' if quick else ''}.csv")
        log.table(t, f"5a: {c}")
        m = load[load.case == c].groupby("model").mean(numeric_only=True)
        ok &= log.check(f"{c}: higher quality than the base paper", m.quality[UP] > m.quality[BASE], f"{m.quality[BASE]:.1f} -> {m.quality[UP]:.1f} ({100 * (m.quality[UP] / m.quality[BASE] - 1):+.1f} %)")
        log.check(f"{c}: the gain is not due to weak DQN training", m.quality[UP] > m.quality[CEILING], f"even the best fixed exponent of the base rule reaches only {m.quality[CEILING]:.1f} (stall {m.stall[CEILING]:.2f} %)")
        ok &= log.check(f"{c}: less stalled playback", m.stall[UP] < m.stall[BASE], f"{m.stall[BASE]:.2f} % -> {m.stall[UP]:.2f} %")
    c = d[(d.part == "condition") & d.model.isin([BASE, UP])].groupby(["case", "model"])[["quality", "vmaf", "stall", "bler", "gap"]].mean().unstack().round(2)
    log.table(c, "5b: changed conditions, no retraining")
    for name in c.index:
        ok &= log.check(f"{name}: higher quality than the base paper", c.loc[name, ("quality", UP)] > c.loc[name, ("quality", BASE)], f"{c.loc[name, ('quality', BASE)]:.1f} -> {c.loc[name, ('quality', UP)]:.1f}")
    a = d[d.part == "ablation"].groupby("model")[["quality", "weighted", "worst_uav", "vmaf", "stall", "bler", "gap", "bitrate"]].mean().round(2)
    log.table(a.loc[[BASE, *PARTS, "Upgraded, fast mode"]], "5c: what each part brings (same placements for all rows)")
    full, fair, b = a.loc["Upgraded (full)"], a.loc["1: without joint allocation (best per-RB rule instead)"], a.loc[BASE]
    log.result(f"5d: fairness check: with our forecast, price, guard, RB limit and MCS choice the per-RB rule reaches quality {fair.quality:.2f} and stall {fair.stall:.2f} %; "
               f"the joint allocation adds {full.quality - fair.quality:+.2f} quality and {full.stall - fair.stall:+.2f} points of stall. Total gain over the base paper: {full.quality - b.quality:+.2f}")
    for n in list(PARTS)[1:]:
        dq, ds = full.quality - a.quality[n], full.stall - a.stall[n]
        dg, db = full.gap - a.gap[n], full.bler - a.bler[n]
        dw = full.weighted - a.weighted[n]
        log.log("KEPT", f"{n}: the full model has quality {dq:+.2f}, weighted quality {dw:+.2f}, stall {ds:+.2f}, block errors {db:+.1f}, gaps {dg:+.1f} against it")
    return ok


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        report(pd.read_csv(OUT / "comparison.csv"))
    else:
        main(quick="--quick" in sys.argv)
