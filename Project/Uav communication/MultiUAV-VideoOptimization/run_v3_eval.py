"""Evaluate the v3 scheduler against tuned baselines on fresh random placements and long runs.

    python run_v3_eval.py                  everything (about 1-2 h)
    python run_v3_eval.py --only main      one part: main, confirm, rings, long, scenarios, limit, price, sensitivity
    python run_v3_eval.py --quick          10 % of the episodes, for a check

Seeds: policy training 200000+, predictor training 20042-60197, tuning/validation 5001-5032, test 40001+, confirmation 80001-80100.
The predictor of run 20056 was trained on seeds 40056-40183, which overlap 45 of the 100 main test seeds. It scores the same on both parts
(see docs/upgrade_v3.md); the confirmation part has no overlap with anything.
Baseline settings were chosen on seeds 5001-5008 out of 680 combinations; the grid is in docs/upgrade_v3.md.
"""
import argparse
import os
import pickle
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd

from run_v3_train import OUT as CKPT, RUNS, make_config
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.upgrade.controller import mission_weights
from uav_opt.upgrade.fastsim import run
from uav_opt.upgrade.worlds import make_world

OUT = CKPT.parent
NO = 999
PF1 = dict(rule="pf", alpha=1.0, eta=0.0, use_theta=False)
BEST = dict(rule="pf", alpha=0.7, eta=0.0, per_rb=True, max_rb=4)
BASELINES = {
    "Best-CQI": dict(rule="bestcqi", eta=0.0, max_rb=NO),
    "Round Robin": dict(rule="rr"),
    "PF": dict(PF1, max_rb=NO),
    "PF, updated per RB": dict(PF1, per_rb=True, max_rb=NO),
    "PF + limit": dict(PF1, max_rb=4),
    "PF per RB + limit": dict(PF1, per_rb=True, max_rb=4),
    "M-LWDF": dict(rule="mlwdf", alpha=0.7, eta=0.0, per_rb=True, max_rb=4),
    "EXP/PF": dict(rule="exppf", alpha=0.7, eta=0.0, per_rb=True, max_rb=4),
    "MaxWeight": dict(rule="maxweight", eta=0.0, per_rb=True, max_rb=3, arrival=2.0),
    "Best fixed priority": BEST,
    "Best fixed priority, mission": dict(BEST, eta=0.5),
}
SLOW = ("PF + C3", "PF + C3, mission", "PF per RB + C3", "DQN (base paper)", "DQN + C3", "Previous PPO", "Upgraded v2", "Upgraded v3 + C3")
# Steps from the best classical rule to the full method (whose last step, C4 mission weights, is 'Upgraded v3' itself), then leave-one-out.
STEPS = {
    "1 best fixed priority": (False, BEST),
    "2 + C2 forecast": (True, dict(BEST, mcs=False, risk=0.0)),
    "3 + joint MCS choice": (True, BEST),
    "4 + C1 allocation rule": (True, dict(price=0.0, eta=0.0)),
    "5 + C4 outage price": (True, dict(eta=0.0)),
}
WITHOUT = {
    "without C1 allocation rule": (True, dict(BEST, eta=0.5)),
    "without C2 forecast": (False, {}),
    "without joint MCS choice": (True, dict(mcs=False)),
    "without C4 outage price": (True, dict(price=0.0)),
    "without C4 mission weights": (True, dict(eta=0.0)),
    "without retransmission credit": (True, dict(credit=False)),
    "without OLLA": (True, dict(olla=False)),
    "with 3 % OLLA target": (True, dict(target=0.03)),
    "fast mode (no improvement pass)": (True, dict(sweeps=0)),
}
SCEN = {
    "default": {}, "fast fading (Jakes)": dict(world="random_jakes"), "3GPP UMa-AV": dict(world="random_umaav"), "10 UAVs": dict(K=10), "30 UAVs": dict(K=30),
    "5 MHz (25 RB)": dict(N=25), "CQI delay 5 ms": dict(cqi_delay_ttis=5), "no CQI delay": dict(cqi_delay_ttis=0), "CQI noise x2": dict(cqi_est_error_std=0.9),
    "30 m/s": dict(uav_speed_mps=30.0),
}
_cache = {}


def load(kind, seed, folder=CKPT):
    if (kind, seed) not in _cache:
        with open(folder / f"{kind}_{seed}.pkl", "rb") as fh:
            _cache[kind, seed] = pickle.load(fh)[0]
    return _cache[kind, seed]


def keep(r):
    return {k: v for k, v in r.items() if k not in "RBXM"}


def slow(name, ep, cfg, seed):
    """Schedulers with the C3 layer or neural networks of earlier versions, through the original evaluation loop."""
    import run_upgrade_eval as v2
    from uav_opt.upgrade.online import OnlineScheduler
    if name == "PF per RB + C3":
        ctl = v2.SequentialPF()
        r = evaluate_scheduler(ep, v2.NEW, cfg, controller=ctl)
    elif name == "Upgraded v3 + C3":
        r = evaluate_scheduler(ep, v2.NEW, cfg, controller=OnlineScheduler(cfg, load("predictor", seed), use_c3=True))
    else:
        old = {"PF + C3": "PF + C3 Repair", "PF + C3, mission": v2.NEW + "|class_weights", "DQN (base paper)": "Base Paper (DQN)", "DQN + C3": "DQN + C3 Repair",
               "Previous PPO": "Previous (Attention-PPO)", "Upgraded v2": v2.NEW}[name]
        r = v2.run(old, ep, cfg, seed or RUNS[0])
    ms = mission_weights(ep.theta_k, cfg)
    q = r["Q_tk"][20:]
    out = r["outage_rate"]
    return dict(quality=r["Q_t"][20:].mean(), weighted_qoe=float((q * ms).sum(axis=1).mean() / ms.mean()), outage=100 * out.mean(), outage_worst=100 * out.max(),
                bler=100 * r["bler_hist"][20:].mean(), jain=r["jains_fi"], p5=r["p5_quality"], goodput=r["R_v_sum"][20:].mean(), aoi=r["aoi_mean_ms"],
                rb_used=int(r["x_hist"][20:].sum(axis=2).max()), q_high=r["q_high"], q_low=r["q_low"])


def episode(cfg, world, seed, K=20, N=52, T=1000):
    ep = make_world(world, cfg).generate(K=K, N=N, T=T, seed=seed)
    return ep, ep.theta_k, ep.beta_k, mission_weights(ep.theta_k, cfg)


def job(task):
    import torch
    torch.set_num_threads(1)
    part, seed = task
    cfg = make_config()
    rows = []

    def add(method, r, tr=0, **tag):
        rows.append(dict(part=part, method=method, seed=seed, run=tr, **tag, **keep(r)))

    if part in ("main", "rings", "long"):
        T = 10000 if part == "long" else 1000
        ep, th, bt, ms = episode(cfg, "rings" if part == "rings" else "random", seed, T=T)
        for name, o in BASELINES.items():
            add(name, run(ep, th, bt, ms, **o))
        runs = RUNS[:2] if part == "long" else RUNS
        if part == "long":  # half-second averages, to see whether anything drifts over ten seconds
            for name in ("PF, updated per RB", "Best fixed priority", "Upgraded v3"):
                o = dict(BASELINES[name]) if name in BASELINES else dict(forecast=load("predictor", RUNS[0]).predict_episode(ep))
                R = run(ep, th, bt, ms, **o)["R"]
                for i in range(20):
                    rows.append(dict(part="trace", method=name, seed=seed, run=0, half_second=i, outage=100 * (R[500 * i:500 * (i + 1)] <= 0.01).mean(), goodput=R[500 * i:500 * (i + 1)].sum(axis=1).mean()))
        for tr in runs:
            fc = load("predictor", tr).predict_episode(ep)
            add("Upgraded v3", run(ep, th, bt, ms, forecast=fc), tr)
            add("Upgraded v3 + learned policy", run(ep, th, bt, ms, forecast=fc, policy=load("policy", tr)), tr)
            for name, (c2, o) in {**STEPS, **(WITHOUT if part == "main" else {})}.items():
                if c2:
                    add(name, run(ep, th, bt, ms, forecast=fc, **o), tr)
                elif tr == runs[0]:
                    add(name, run(ep, th, bt, ms, **o))
        if part == "main":
            from uav_opt.tables import CQI_SE_TABLE
            true = CQI_SE_TABLE[ep.cqi_true].astype(np.float32)
            add("perfect channel knowledge", run(ep, th, bt, ms, forecast=(true, np.full_like(true, 0.02))))
        for name in SLOW if part != "long" else SLOW[:1]:
            for tr in RUNS[:3] if name in SLOW[3:] else (0,):
                add(name, slow(name, ep, cfg, tr), tr)
    elif part == "confirm":  # frozen design, seeds that no training, tuning or design step has used
        ep, th, bt, ms = episode(cfg, "random", seed)
        for name, o in BASELINES.items():
            add(name, run(ep, th, bt, ms, **o))
        for name in SLOW[:2]:
            add(name, slow(name, ep, cfg, 0))
        for tr in RUNS:
            fc = load("predictor", tr).predict_episode(ep)
            add("Upgraded v3", run(ep, th, bt, ms, forecast=fc), tr)
            add("fast mode (no improvement pass)", run(ep, th, bt, ms, forecast=fc, sweeps=0), tr)
    elif part == "scenarios":
        for sc, o in SCEN.items():
            o = dict(o)
            world, K, N = o.pop("world", "random"), o.pop("K", 20), o.pop("N", 52)
            ep, th, bt, ms = episode(replace(cfg, **o), world, seed, K=K, N=N, T=600)
            for name in ("PF, updated per RB", "Best fixed priority", "MaxWeight"):
                b = dict(BASELINES[name])
                if b["max_rb"] == 4:
                    b["max_rb"] = 0  # scale the limit with N / K, as the upgraded method does
                add(name, run(ep, th, bt, ms, **b), scenario=sc)
            add("PF + C3", slow("PF + C3", ep, replace(cfg, **o), 0), scenario=sc)
            for tr in RUNS:
                fc = load("predictor", tr).predict_episode(ep)
                add("Upgraded v3", run(ep, th, bt, ms, forecast=fc), tr, scenario=sc)
                add("Upgraded v3 + learned policy", run(ep, th, bt, ms, forecast=fc, policy=load("policy", tr)), tr, scenario=sc)
    elif part == "limit":
        ep, th, bt, ms = episode(cfg, "random", seed)
        fc = load("predictor", RUNS[0]).predict_episode(ep)
        for lim in (2, 3, 4, 5, 6, 8, 12, NO):
            add("PF", run(ep, th, bt, ms, **dict(PF1, max_rb=lim)), limit=lim)
            add("PF, updated per RB", run(ep, th, bt, ms, **dict(PF1, per_rb=True, max_rb=lim)), limit=lim)
            add("Best fixed priority", run(ep, th, bt, ms, **dict(BEST, max_rb=lim)), limit=lim)
            add("Upgraded v3", run(ep, th, bt, ms, forecast=fc, max_rb=min(lim, 52)), RUNS[0], limit=lim)
    elif part == "price":
        ep, th, bt, ms = episode(cfg, "random", seed)
        fc = load("predictor", RUNS[0]).predict_episode(ep)
        for pr in (0.0, 0.01, 0.02, 0.04, 0.065, 0.1, 0.15, 0.25):
            add("Upgraded v3", run(ep, th, bt, ms, forecast=fc, price=pr), RUNS[0], price=pr)
        for e in (0.0, 0.25, 0.5, 0.75, 1.0):
            add("Upgraded v3, mission exponent", run(ep, th, bt, ms, forecast=fc, eta=e), RUNS[0], price=e)
        for a_ in (0.4, 0.6, 0.7, 0.85, 1.0, 1.3, 1.6, 2.0):
            add("Fixed priority, per RB + limit", run(ep, th, bt, ms, **dict(BEST, alpha=a_)), price=a_)
    elif part == "sensitivity":
        # The class table is an assumption. Each episode draws other values; the scheduler knows them, ignores them, or gets them wrong.
        ep, *_ = episode(cfg, "random", seed, T=600)
        fc = load("predictor", RUNS[0]).predict_episode(ep)
        rng = np.random.default_rng(seed)
        th0, bt0 = ep.theta_k, ep.beta_k
        cls = rng.integers(0, 3, 20)
        t3, b3 = rng.uniform(0.6, 1.4, 3), np.exp(rng.uniform(np.log(60), np.log(300), 3))
        m3 = rng.uniform(0.5, 2.5, 3)
        lo, hi = np.array([1.150, 0.976, 0.850]), np.array([105.0, 143.2, 180.0])
        cases = {
            "table values": (th0, bt0, mission_weights(th0, cfg)),
            "theta, beta random": (t3[cls], b3[cls], np.ones(20)),
            "mission weights independent of class": (th0, bt0, m3[cls]),
            "all random": (t3[cls], b3[cls], m3[rng.permutation(3)][cls]),
            "one class only": (np.full(20, 0.976), np.full(20, 143.2), np.ones(20)),
            "class order reversed": (lo[np.arange(20) % 3], hi[np.arange(20) % 3], mission_weights(th0, cfg)),
        }
        for c, (th, bt, ms) in cases.items():
            add("Best fixed priority", run(ep, th, bt, ms, **BEST), case=c)
            add("Best fixed priority, mission", run(ep, th, bt, ms, **dict(BEST, eta=0.5)), case=c)
            add("Upgraded v3", run(ep, th, bt, ms, forecast=fc), RUNS[0], case=c)
        th, bt, ms = cases["table values"]
        wrong = rng.permutation(20)
        for frac in (0.2, 0.5, 1.0):
            flip = rng.random(20) < frac
            add("Upgraded v3", run(ep, np.where(flip, th[wrong], th), bt, np.where(flip, ms[wrong], ms), forecast=fc, score=(th, bt, ms)),
                RUNS[0], case=f"{int(100 * frac)} % of classes misreported")
    return rows


PARTS = {"main": (40001, 100), "confirm": (80001, 100), "rings": (41001, 20), "long": (42001, 6), "scenarios": (43001, 30), "limit": (44001, 40), "price": (44101, 40), "sensitivity": (45001, 60)}

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--only", choices=list(PARTS), nargs="*")
    a.add_argument("--quick", action="store_true")
    a.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a = a.parse_args()
    with Pool(a.workers) as p:
        for part in a.only or PARTS:
            s0, n = PARTS[part]
            n = max(2, n // 10) if a.quick else n
            t = time.time()
            rows = []
            path = OUT / (f"{part}_quick.csv" if a.quick else f"{part}.csv")
            for i, r in enumerate(p.imap_unordered(job, [(part, s) for s in range(s0, s0 + n)])):
                rows += r
                if (i + 1) % max(1, n // 5) == 0:
                    print(f"{part}: {i + 1}/{n} episodes, {time.time() - t:.0f} s", flush=True)
                    pd.DataFrame(rows).to_csv(path.with_suffix(".partial.csv"), index=False)
            d = pd.DataFrame(rows).sort_values(["method", "seed", "run"])
            d.to_csv(path, index=False)
            path.with_suffix(".partial.csv").unlink(missing_ok=True)
            keys = [c for c in ("scenario", "case", "limit", "price") if c in d] + ["method"]
            print(d[d.part == part].groupby(keys)[["quality", "weighted_qoe", "outage", "bler", "jain", "p5", "goodput", "aoi"]].mean().round(2).to_string(), flush=True)
