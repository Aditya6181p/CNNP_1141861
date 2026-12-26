"""Evaluate the upgraded C1/C2/C4 against the baselines and earlier models. Writes CSV files to results/upgrade_final/.

    python run_upgrade_eval.py --workers 2

Baselines (DQN, Attention-PPO + GRU) are the checkpoints already trained in results/upgraded_c1_c2_c4/ckpt.
Test channel seeds are the project's ten; `fresh` repeats the headline comparison on twenty seeds never used anywhere else.
"""
import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy import stats

from run_upgrade_train import OUT as CKPT, SEEDS, VARIANTS, config
from uav_opt.agents.predictor import predict_cqi_with_uncertainty
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.tables import CQI_SE_TABLE
from uav_opt.upgrade.controller import UpgradedController, UpgradeOptions

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "upgrade_final"
OLD = ROOT / "results" / "upgraded_c1_c2_c4" / "ckpt"
TEST = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
FRESH = tuple(range(20001, 20021))
BASE = ("Best-CQI", "Round Robin (RR)", "Proportional Fair (PF)", "Base Paper (DQN)", "RR + C3 Repair", "PF + C3 Repair", "DQN + C3 Repair", "Previous (Attention-PPO)")
NEW = "Upgraded (C1-C5)"
_cache = {}


class FixedAlpha:
    """Constant exponent for every UAV, fed through the earlier architecture (per-RB argmax seed + C3)."""

    def __init__(self, a):
        self.a = a

    def act_with_priority(self, state, deterministic=True):
        k = len(state)
        return np.full(k, self.a), np.ones(k), None, None, None


def load(kind, seed):
    if (kind, seed) not in _cache:
        path = OLD / f"bank_{seed}.pkl" if kind == "bank" else CKPT / f"{kind}_{seed}.pkl"
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        _cache[kind, seed] = obj if kind == "bank" else obj[0]
    return _cache[kind, seed]


def run(name, ep, cfg, tr):
    """Run one named method. Names after '|' are ablations of the upgraded method."""
    if name in ("Base Paper (DQN)", "DQN + C3 Repair"):
        mode = name if name.startswith("Base") else "Ablation: DQN + C3 Repair"
        return evaluate_scheduler(ep, mode, cfg, dqn_agent=load("bank", tr)["dqn"])
    if name == "Previous (Attention-PPO)":
        b = load("bank", tr)
        return evaluate_scheduler(ep, "Proposed (C1-C5)", cfg, ppo_agent=b["ppo_attn"], predictor=b["gru"])
    if name.startswith("alpha="):
        return evaluate_scheduler(ep, "Ablation: PPO + C3 (No LSTM)", cfg, ppo_agent=FixedAlpha(float(name[6:])))
    if not name.startswith(NEW):
        return evaluate_scheduler(ep, name, cfg)
    var = name.partition("|")[2]
    kind, opt = "full", UpgradeOptions()
    if var == "scalar":
        kind, opt = "scalar", VARIANTS["scalar"]
    elif var == "no_policy":
        opt = UpgradeOptions(use_policy=False)
    elif var == "no_c1":
        opt = UpgradeOptions(use_c1_allocator=False, use_policy=False)
    elif var == "no_c2":
        kind, opt = "no_c2", VARIANTS["no_c2"]
    elif var == "no_c4":
        kind, opt = "no_c4", VARIANTS["no_c4"]
    elif var == "no_c3":
        cfg = replace(cfg, enable_repair=False)
    elif var == "no_olla":
        cfg = replace(cfg, olla_enabled=False)
    elif var.startswith("price="):
        opt = UpgradeOptions(base_price=float(var[6:]))
    elif var.startswith("mission="):
        opt = UpgradeOptions(mission_power=float(var[8:]))
    ctl = UpgradedController(cfg, load("predictor", tr), load(kind, tr), opt)
    return evaluate_scheduler(ep, NEW, cfg, controller=ctl)


def row(r, **tag):
    w = 20
    q = r["Q_tk"][w:]
    mcs, rv = r["R_mcs_sum"][w:].mean(), r["R_v_sum"][w:].mean()
    return dict(tag, quality=r["Q_t"][w:].mean(), weighted_qoe=r["weighted_qoe"], q_high=r["q_high"], q_med=r["q_med"], q_low=r["q_low"],
                outage=100 * r["outage_rate"].mean(), outage_worst=100 * r["outage_rate"].max(), outage_high=r["outage_high_pct"],
                jain=r["jains_fi"], p5=r["p5_quality"], goodput=rv, mcs_rate=mcs, spec_eff=100 * rv / max(mcs, 1e-9),
                bler=100 * r["bler_hist"][w:].mean(), aoi=r["aoi_mean_ms"], aoi_p95=r["aoi_p95_ms"], latency_p95=r["p95_latency_ms"],
                q_std=r["Q_t"][w:].std(), switches=r["switches_per_sec_seg"], low_q=100 * (q < 1.0).mean(), ms=r["ms_per_tti"])


def job(task):
    import torch
    torch.set_num_threads(1)
    exp, names, over, K, N, seed, tr, tag = task
    cfg = replace(config(), **over)
    ep = LAWNChannelSimulator(cfg).generate(K=K, N=N, T=300, seed=seed)
    return [row(run(n, ep, cfg, tr), exp=exp, method=n, seed=seed, train_seed=tr, **tag) for n in names]


def predictor_job(task):
    import torch
    torch.set_num_threads(1)
    d, seed, tr = task
    cfg = replace(config(), cqi_delay_ttis=d)
    ep = LAWNChannelSimulator(cfg).generate(K=20, N=52, T=200, seed=seed)
    true, obs = CQI_SE_TABLE[ep.cqi_true][8:], CQI_SE_TABLE[ep.cqi_obs][8:]
    mu, sg = load("predictor", tr).predict_episode(ep)
    mu, sg = mu[8:], sg[8:]
    f, _ = predict_cqi_with_uncertainty(load("bank", tr)["gru"], ep, 8)
    shift = f[:, :, 0] - ep.cqi_obs.mean(axis=2)
    old = np.interp(np.clip(ep.cqi_obs + shift[:, :, None], 1, 15), np.arange(16.0), CQI_SE_TABLE)[8:]
    out = []
    for name, p in (("Last report", obs), ("Previous GRU (wideband shift)", old), ("Upgraded per-RB network", mu)):
        out.append(dict(delay=d, seed=seed, train_seed=tr, method=name, rmse=np.sqrt(((p - true) ** 2).mean()), mae=np.abs(p - true).mean()))
    z = (true - mu) / sg
    out[-1].update({f"cov{int(c * 100)}": (np.abs(z) <= stats.norm.ppf(0.5 + c / 2)).mean() for c in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)})
    return out


def tasks():
    t = []
    full = BASE + (NEW,)
    abl = tuple(f"{NEW}|{v}" for v in ("scalar", "no_policy", "no_c1", "no_c2", "no_c4", "no_c3", "no_olla"))
    for tr in SEEDS:
        t += [("main", full + abl, {}, 20, 52, s, tr, {}) for s in TEST]
        t += [("fresh", ("Base Paper (DQN)", "PF + C3 Repair", "Previous (Attention-PPO)", NEW), {}, 20, 52, s, tr, {}) for s in FRESH]
    few = ("Proportional Fair (PF)", "Base Paper (DQN)", "PF + C3 Repair", "Previous (Attention-PPO)", NEW)
    for tr in SEEDS:
        for s in TEST[:6]:
            t += [("delay", few + (f"{NEW}|no_c2",), {"cqi_delay_ttis": d}, 20, 52, s, tr, {"x": d}) for d in (0, 1, 2, 4, 6)]
            t += [("fleet", few, {}, k, 52, s, tr, {"x": k}) for k in (8, 12, 16, 24, 32, 40)]
            t += [("bandwidth", few, {}, 20, n, s, tr, {"x": n}) for n in (25, 79, 106)]
            t += [("step", few, {"bitrate_step_mbps": b}, 20, 52, s, tr, {"x": b}) for b in (0.5, 1.0)]
            t.append(("price", tuple(f"{NEW}|price={p}" for p in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)), {}, 20, 52, s, tr, {}))
            if tr == SEEDS[0]:
                t.append(("alpha", tuple(f"alpha={a}" for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)), {}, 20, 52, s, tr, {}))
            t.append(("mission", tuple(f"{NEW}|mission={p}" for p in (0.0, 0.25, 0.5, 0.75, 1.0)), {}, 20, 52, s, tr, {}))
    return t


def paired(df, a, b, metric):
    """Paired difference a - b over channel seeds, after averaging the training runs."""
    p = df[df.method.isin([a, b])].groupby(["seed", "method"])[metric].mean().unstack()
    d = (p[a] - p[b]).to_numpy()
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(A=a, B=b, metric=metric, n=len(d), mean_A=p[a].mean(), mean_B=p[b].mean(), diff=d.mean(), ci_low=d.mean() - h, ci_high=d.mean() + h, p=stats.ttest_1samp(d, 0).pvalue)


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(job, tasks(), chunksize=2) for r in rs]
        prow = [r for rs in ex.map(predictor_job, [(d, s, tr) for d in (0, 1, 2, 4, 6) for s in TEST[:5] for tr in SEEDS]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "raw_runs.csv", index=False)
    pd.DataFrame(prow).to_csv(OUT / "c2_prediction.csv", index=False)
    met = ["quality", "weighted_qoe", "outage", "outage_worst", "low_q", "goodput", "bler", "jain", "p5", "aoi", "spec_eff"]
    sig = []
    m = df[df.exp == "main"]
    for b in BASE[1:]:
        sig += [dict(paired(m, NEW, b, k), exp="main") for k in met]
    for v in ("scalar", "no_policy", "no_c1", "no_c2", "no_c4", "no_c3", "no_olla"):
        sig += [dict(paired(m, NEW, f"{NEW}|{v}", k), exp="ablation") for k in met]
    f = df[df.exp == "fresh"]
    for b in ("Base Paper (DQN)", "PF + C3 Repair", "Previous (Attention-PPO)"):
        sig += [dict(paired(f, NEW, b, k), exp="fresh") for k in met]
    s = pd.DataFrame(sig)
    order = s.p.fillna(1).to_numpy().argsort()
    adj = np.maximum.accumulate(s.p.fillna(1).to_numpy()[order] * np.arange(len(s), 0, -1))
    s.loc[s.index[order], "p_holm"] = np.minimum(adj, 1.0)
    s.to_csv(OUT / "paired_tests.csv", index=False)
    summ = df[df.exp.isin(["main", "fresh"])].groupby(["exp", "method"], sort=False)[met + ["q_high", "q_med", "q_low", "outage_high", "aoi_p95", "q_std"]].mean()
    summ.to_csv(OUT / "summary.csv")
    # Timing alone in one process, after a warm-up run
    ep = LAWNChannelSimulator(config()).generate(K=20, N=52, T=300, seed=42)
    tm = []
    for n in BASE + (NEW,):
        run(n, ep, config(), 42)
        tm.append(dict(method=n, ms_per_tti=np.median([run(n, ep, config(), 42)["ms_per_tti"] for _ in range(5)])))
    pd.DataFrame(tm).to_csv(OUT / "timing.csv", index=False)
    # Traces for the time-series and CDF figures
    tr = {}
    for n in ("Base Paper (DQN)", "PF + C3 Repair", "Previous (Attention-PPO)", NEW):
        rs = [run(n, LAWNChannelSimulator(config()).generate(K=20, N=52, T=300, seed=s), config(), 42) for s in TEST]
        tr[n + "/Q"] = np.stack([r["Q_tk"] for r in rs]).astype(np.float32)
        tr[n + "/R"] = np.stack([r["R_v_hist"] for r in rs]).astype(np.float32)
    np.savez_compressed(OUT / "traces.npz", **tr)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    main(ap.parse_args().workers)
