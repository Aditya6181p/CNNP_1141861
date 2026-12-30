"""Runs the whole system from step 0 to step 9 and records everything in logs.txt.

    python run_all.py --quick      check with the trained models: small comparison, simulation     (a few minutes)
    python run_all.py              full comparison with the trained models                          (about 1-2 hours)
    python run_all.py --retrain    delete the trained models first and train everything again       (several hours)
    python run_all.py --steps 5 6  only some steps
"""
import argparse
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import platform
import time

import logbook as log


def history():
    """Step 0: what was tried before, what failed and what worked. Facts from earlier versions of this project and from building this one."""
    log.step(0, "Record of failures and successes that led to this version")
    log.log("HISTORY", "--- earlier versions ---")
    for kind, text in (
        ("FAILED", "attention-PPO and SAC that learn one priority per UAV: no gain over a simple rule, because reweighting a per-RB rule cannot see the bitrate ladder"),
        ("FAILED", "wideband LSTM/GRU channel predictor: it shifts all RBs of a UAV together, so it cannot tell which RB is better"),
        ("FAILED", "learned policy on top of the new allocator (515 and 42 parameters, 5 runs): same quality at equal outage, only another point on the same curve"),
        ("FAILED", "repair step C3 behind the new allocator: quality 0.75 lower; it is no longer part of the system"),
        ("SUCCESS", "allocation by expected delivered bitrate, and choosing the safest MCS that carries the same bitrate (block errors roughly halved)"),
        ("ISSUE", "old simulator: motion 25 times faster than fading, invented content classes, one training seed range overlapping the test seeds"),
    ):
        log.log(kind, text)
    log.log("HISTORY", "--- while building this version ---")
    for kind, text in (
        ("FAILED", "first version of the new channel: the line-of-sight state flickered every millisecond near the threshold; found by the Doppler check of step 1, fixed by interpolating over 10 m of flight"),
        ("FAILED", "first forecast network (own soundings only, error 0.784 on the channel of that day): fewer block errors, but no better quality"),
        ("SUCCESS", "adding the interference seen by all other UAVs, which is fresher: error 0.742, block errors below 6 %"),
        ("FAILED", "forecast without a stall guard: weak UAVs got less service and their video froze more often"),
        ("SUCCESS", "stall guard (more weight when the recent bitrate nears the lowest video rate): stalls on the tuning seeds from 2.2 % to 0.8 %"),
        ("SUCCESS", "testing only the 4 most promising swaps per RB: improvement pass about 5 times faster, same quality"),
        ("FAILED", "the base paper's quality constants (0.976, 143.2) on real drone video: mean error 0.41 of 3.08, so played video is scored with measured VMAF curves"),
    ):
        log.log(kind, text)


def step8_speed():
    """Decision time of the upgraded model on this computer."""
    import numpy as np
    import channel
    import engine as E
    import step3_base_paper as base
    import step4_upgraded as up
    from settings import World, seeds
    log.step(8, "Computation time on this computer")
    log.issue("a decision took 1.13 ms, the interval is 1 ms")
    log.fix("compiled forecast and allocator, lookup tables, and a short list of swap partners")
    rows = {}
    for K, N in ((20, 52), (40, 52), (20, 106)):
        w = World(K=K, N=N)
        ep = channel.tr36777(w, 400, seeds("demo", 1)[0])
        m = up.load(1)
        o = {**up.DEFAULT, **m["setting"]}
        hist, com, fresh, new = np.zeros((K, E.HIST, N), np.float32), np.zeros((E.LAGS, N)), np.zeros(K, np.int64), np.ones(K, bool)
        prev = np.random.default_rng(0).uniform(4, 20, (400, K))
        for sweep in (True, False):
            t = []
            for i in range(400):
                a = time.perf_counter()
                E.receive(i, hist, com, fresh, ep.seen[i], ep.age, new)
                E.upgraded_decide(m["net"], hist, ep.age[i], ep.pref[i], com, fresh, 0, 1, np.ones(K), prev[i], np.zeros(K), np.full(K, o["price"]), o["late"], o["z"],
                                  max(int(np.clip(np.ceil(o["share"] * N / K), 4, 12)), 1), sweep, 0.33, 30, m["fit"], True, 1)
                t.append(1e3 * (time.perf_counter() - a))
            rows[K, N, sweep] = np.median(t[100:]), np.percentile(t[100:], 99)
            log.result(f"{K} UAVs, {N} RBs, {'full' if sweep else 'fast'} mode: median {rows[K, N, sweep][0]:.2f} ms, 99th percentile {rows[K, N, sweep][1]:.2f} ms")
    med, p99 = rows[20, 52, True]
    log.check("full mode decides within 1 ms (20 UAVs, 52 RBs, median)", med < 1, f"{med:.2f} ms")
    log.check("full mode decides within 1 ms in 99 % of the TTIs", p99 < 1, f"{p99:.2f} ms")
    if p99 >= 1:
        log.note("do not claim real-time operation on this computer without a native implementation; report the numbers above")
    return True


def step9_summary():
    """What worked, what did not, why the upgraded model wins and what could improve it further."""
    import pandas as pd
    from settings import OUT
    from step5_compare import BASE, PARTS
    lines = log.PATH.read_text(encoding="utf-8").splitlines()
    start = max(i for i, x in enumerate(lines) if "] START " in x or i == 0)
    now = [x for x in lines[start:] if "] SUCCESS " in x or "] FAILED " in x]
    now = [x for x in now if not any(h in x for h in HISTORY)]
    good, bad = [x for x in now if "] SUCCESS " in x], [x for x in now if "] FAILED " in x]
    log.step(9, "Summary: what succeeded, what failed, why the upgraded model wins")
    log.result(f"checks in this run: {len(good)} succeeded, {len(bad)} failed")
    for x in bad:
        log.log("OPEN", x.split("] FAILED")[1].strip())
    f = OUT / "comparison.csv"
    d = pd.read_csv(f if f.exists() else OUT / "comparison_quick.csv")
    a = d[d.part == "ablation"].groupby("model")[["quality", "stall", "bler", "gap"]].mean()
    b, u, r = a.loc[BASE], a.loc["Upgraded (full)"], a.loc["1: without joint allocation (best per-RB rule instead)"]
    log.log("WHY", f"base paper: {b.gap:.0f} % of the UAVs get nothing in a TTI, because the channel is nearly flat and one weight per UAV gives most RBs to a few UAVs")
    log.log("WHY", f"RB limit, updated weights, forecast, safe MCS, price and guard on the same per-RB rule: quality {b.quality:.1f} -> {r.quality:.1f}, stalls {b.stall:.1f} -> {r.stall:.1f} %. This is the largest step")
    log.log("WHY", f"joint choice of RBs, bitrate and MCS: quality {r.quality:.1f} -> {u.quality:.1f}, block errors {r.bler:.1f} -> {u.bler:.1f} %")
    log.log("WEAK", f"the outage price changes gaps ({a.gap['3: without the outage price']:.0f} -> {u.gap:.0f} %) and block errors, but not quality or stalls: claim it for delay-critical use only")
    log.log("WEAK", "with 5 dB more interference than in training, block errors are higher than in the base paper: train the forecast with several interference levels")
    log.log("NEXT", "more footage of your own UAVs (measure_video.py), several interference levels in training, a C++ or GPU version for 40 UAVs and 106 RBs, spatial multiplexing at the base station")
    return True


HISTORY = ("attention-PPO", "wideband LSTM", "learned policy on top", "repair step C3", "allocation by expected delivered", "first version of the new channel", "first forecast network", "adding the interference seen",
           "forecast without a stall guard", "stall guard (more weight", "testing only the 4", "the base paper's quality constants (0.976")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--steps", type=int, nargs="*")
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = p.parse_args()
    import numba
    import numpy
    import step1_channel
    import step2_video
    import step3_base_paper
    import step4_upgraded
    import step5_compare
    import step6_figures
    import simulate
    from settings import DATA, MODELS, OUT
    OUT.mkdir(exist_ok=True)
    log.log("START", f"python {platform.python_version()}, numpy {numpy.__version__}, numba {numba.__version__}, {platform.system()}, {os.cpu_count()} cores, {a.workers} workers, {'quick' if a.quick else 'full'} run")
    if a.retrain:
        for f in [*MODELS.glob("*.pkl"), DATA / "settings.json", DATA / "fair_rule.json"]:
            f.unlink(missing_ok=True)
        log.action("trained models deleted; everything is trained again")
    steps = {
        0: history,
        1: step1_channel.main,
        2: step2_video.main,
        3: lambda: step3_base_paper.main(a.workers, a.quick),
        4: lambda: step4_upgraded.main(a.workers, a.quick),
        5: lambda: step5_compare.main(a.workers, a.quick),
        6: step6_figures.main,
        7: simulate.main,
        8: step8_speed,
        9: step9_summary,
    }
    failed = []
    for i, f in steps.items():
        if a.steps is None or i in a.steps:
            t = time.time()
            if f() is False:
                failed.append(i)
            log.log("DONE", f"step {i} finished in {time.time() - t:.0f} s")
    log.log("END", "finished" + ("" if not failed else f"; steps with a failed key check: {failed}") + "; all FAILED checks of this run are listed under OPEN in step 9")


if __name__ == "__main__":
    main()
