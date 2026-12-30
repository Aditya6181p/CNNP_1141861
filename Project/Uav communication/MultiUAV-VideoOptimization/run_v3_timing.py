"""Computation time per TTI on this machine: python run_v3_timing.py   (close other programs first)"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import platform
from time import perf_counter

import numpy as np
import pandas as pd

import run_upgrade_eval as v2
from run_v3_eval import OUT, RUNS, episode, load, make_config
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.upgrade.fastsim import run
from uav_opt.upgrade.online import OnlineScheduler


def main():
    import torch
    torch.set_num_threads(1)
    cfg = make_config()
    ep, th, bt, ms = episode(cfg, "random", 5001, T=300)
    net = load("predictor", RUNS[0])
    rows = []
    for name, f in {
        "PF": lambda: v2.run("Proportional Fair (PF)", ep, cfg, 42), "PF + C3": lambda: v2.run("PF + C3 Repair", ep, cfg, 42), "DQN (base paper)": lambda: v2.run("Base Paper (DQN)", ep, cfg, 42),
        "Previous PPO": lambda: v2.run("Previous (Attention-PPO)", ep, cfg, 42), "Upgraded v2": lambda: v2.run(v2.NEW, ep, cfg, 42),
        "Upgraded v3": lambda: evaluate_scheduler(ep, v2.NEW, cfg, controller=OnlineScheduler(cfg, net)),
        "Upgraded v3, fast mode": lambda: evaluate_scheduler(ep, v2.NEW, cfg, controller=OnlineScheduler(cfg, net, sweeps=0)),
    }.items():
        f()
        r = [f() for _ in range(3)]
        rows.append(dict(what="scheduler and link step in the evaluation loop", method=name, K=20, N=52, ms=min(x["ms_per_tti"] for x in r), p99=min(x["p99_ms_per_tti"] for x in r)))
    for K, N in ((10, 52), (20, 25), (20, 52), (40, 52), (20, 106), (40, 106)):
        ep, th, bt, ms = episode(cfg, "random", 5001, K=K, N=N, T=200)
        R = run(ep, th, bt, ms, forecast=net.predict_episode(ep))["R"]
        for name, kw in (("Upgraded v3", {}), ("Upgraded v3, fast mode", dict(sweeps=0))):
            s, t = OnlineScheduler(cfg, net, **kw), []
            for i in range(600):
                j = 20 + i % 180
                t0 = perf_counter()
                s.decide(ep, j, R, 0, np.zeros(K), th, 0.33, 30)
                t.append(1e3 * (perf_counter() - t0))
            rows.append(dict(what="decision only", method=name, K=K, N=N, ms=np.median(t[100:]), p99=np.percentile(t[100:], 99)))
    d = pd.DataFrame(rows)
    d["machine"] = platform.processor() or platform.machine()
    d.to_csv(OUT / "timing.csv", index=False)
    print(d.drop(columns="machine").round(3).to_string(index=False))
    m = d[(d.what == "decision only") & (d.K == 20) & (d.N == 52)].set_index("method").ms
    print("\nOne TTI is 1 ms. Decision time for 20 UAVs and 52 RBs:", ", ".join(f"{k} {v:.2f} ms ({'within' if v < 1 else 'above'} one TTI)" for k, v in m.items()))


if __name__ == "__main__":
    main()
