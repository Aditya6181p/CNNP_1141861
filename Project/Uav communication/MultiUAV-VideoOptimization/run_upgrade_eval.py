"""Evaluate the upgraded C1/C2/C4 against the baselines and earlier models. Writes CSV files to results/upgrade_v2/.

    python run_upgrade_eval.py --workers 2

The Attention-PPO + GRU baseline is the checkpoint already trained in results/upgraded_c1_c2_c4/ckpt.
Test channel seeds are the project's ten; `fresh` repeats the headline comparison on twenty seeds used nowhere else.
The last block of experiments answers the review tasks T1-T8.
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
from uav_opt.upgrade.channels import VariantChannel
from uav_opt.upgrade.controller import UpgradedController, UpgradeOptions

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "upgrade_v2"
OLD = ROOT / "results" / "upgraded_c1_c2_c4" / "ckpt"
TEST = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
FRESH = tuple(range(30001, 30021))
BASE = ("Best-CQI", "Round Robin (RR)", "Proportional Fair (PF)", "Base Paper (DQN)", "PF + limit", "DQN + limit",
        "RR + C3 Repair", "PF + C3 Repair", "DQN + C3 Repair", "Previous (Attention-PPO)")
NEW = "Upgraded (C1-C5)"
_cache = {}


class SequentialPF:
    """PF whose average is updated after every RB inside the TTI, so one UAV cannot take the whole band on a stale weight."""

    max_rb = 10 ** 9

    def decide(self, ep, t, R_hist, n_ret, olla_db, theta, step, smax, harq=None):
        se = CQI_SE_TABLE[ep.cqi_obs[t][:, n_ret:]]
        K, N = se.shape
        load = R_hist[max(0, t - 9):t].sum(axis=0) + 0.3
        owner = np.empty(N, int)
        for n in range(N):
            k = owner[n] = int(np.argmax(se[:, n] / load))
            load[k] += 0.18 * se[k, n]
        self.last = {"alpha": np.ones(K)}
        return ep.cqi_obs[t][:, n_ret:], np.ones(K), owner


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


def run(name, ep, cfg, tr, jakes=False):
    """Run one named method. Names after '|' are variants of the upgraded method."""
    if name == "PF + C3, 3% BLER target":
        return evaluate_scheduler(ep, "PF + C3 Repair", replace(cfg, olla_target_bler=0.03))
    if name == "Base Paper (DQN)":
        return evaluate_scheduler(ep, name, cfg, dqn_agent=load("dqn", tr))
    if name in ("DQN + C3 Repair", "DQN + limit"):
        return evaluate_scheduler(ep, "Ablation: DQN + C3 Repair", replace(cfg, enable_repair=name.endswith("Repair")), dqn_agent=load("dqn_c3", tr))
    if name == "PF + limit":
        return evaluate_scheduler(ep, "PF + Filter (No Repair)", cfg)
    if name == "PF, updated per RB":
        return evaluate_scheduler(ep, NEW, replace(cfg, enable_repair=False), controller=SequentialPF())
    if name == "Previous (Attention-PPO)":
        b = load("bank", tr)
        return evaluate_scheduler(ep, "Proposed (C1-C5)", cfg, ppo_agent=b["ppo_attn"], predictor=b["gru"])
    if name.startswith("alpha="):
        return evaluate_scheduler(ep, "Ablation: PPO + C3 (No LSTM)", cfg, ppo_agent=FixedAlpha(float(name[6:])))
    if not name.startswith(NEW):
        return evaluate_scheduler(ep, name, cfg)
    var = name.partition("|")[2]
    kind, kw, cache = "full", {}, None
    pred = load("predictor_jakes" if jakes else "predictor", tr)
    if var in ("scalar", "no_c2", "no_c4"):
        kind, kw = var, dict(vars(VARIANTS[var]))
    elif var == "averaged":                       # T1: full policy, outputs replaced by their fleet mean
        kw = dict(per_uav=False)
    elif var == "no_policy":
        kw = dict(use_policy=False)
    elif var == "no_c1":
        kw = dict(use_c1_allocator=False, use_policy=False)
    elif var == "class_weights":                  # PF + C3 given the same class weights as C4, nothing else new
        kw = dict(use_c1_allocator=False, use_policy=False, use_predictor=False)
    elif var == "no_policy_no_c2":
        kw = dict(use_policy=False, use_predictor=False)
    elif var in ("aware", "blind"):               # T5: theta only, no mission weights, fixed priorities
        kw = dict(use_policy=False, mission_power=0.0, use_content=var == "aware")
    elif var == "oracle":                         # T4: the true channel in place of the forecast
        cache = (CQI_SE_TABLE[ep.cqi_true], np.full(ep.cqi_true.shape, 0.02))
    elif var == "no_c3":
        cfg = replace(cfg, enable_repair=False)
    elif var == "reliable":                       # optional profile: only the C5 setting olla_target_bler changes, 10 % -> 3 %
        cfg = replace(cfg, olla_target_bler=0.03)
    elif var == "no_olla":
        cfg = replace(cfg, olla_enabled=False)
    elif "=" in var:
        key, val = var.split("=")
        kw = {{"price": "base_price", "mission": "mission_power", "online": "online_price"}[key]: float(val)}
    ctl = UpgradedController(cfg, pred, load(kind, tr), UpgradeOptions(**kw))
    ctl.cache = cache
    return evaluate_scheduler(ep, NEW, cfg, controller=ctl)


def row(r, theta=None, **tag):
    w = 20
    used = r["x_hist"][w:].sum(axis=2)
    if theta is not None:  # T2: share of UAV-TTIs whose ten-TTI mean rate meets the class minimum (2 / 1 / 0.5 Mbps)
        need = np.where(theta > 1.05, 2.0, np.where(theta < 0.9, 0.5, 1.0))
        c = np.cumsum(np.vstack([np.zeros((1, used.shape[1])), r["R_v_hist"]]), axis=0)
        tag["min_rate_met"] = 100 * ((c[10:] - c[:-10])[w - 9:] / 10 >= need - 1e-9).mean()
    q = r["Q_tk"][w:]
    mcs, rv = r["R_mcs_sum"][w:].mean(), r["R_v_sum"][w:].mean()
    tag.update(max_rb=used.max(), over_limit=100 * (used > 4).mean(), top_share=100 * (r["x_hist"][w:].sum(axis=2).max(axis=1) / np.maximum(used.sum(axis=1), 1)).mean())
    return dict(tag, quality=r["Q_t"][w:].mean(), weighted_qoe=r["weighted_qoe"], q_high=r["q_high"], q_med=r["q_med"], q_low=r["q_low"],
                outage=100 * r["outage_rate"].mean(), outage_worst=100 * r["outage_rate"].max(), outage_high=r["outage_high_pct"],
                jain=r["jains_fi"], p5=r["p5_quality"], goodput=rv, mcs_rate=mcs, spec_eff=100 * rv / max(mcs, 1e-9),
                bler=100 * r["bler_hist"][w:].mean(), aoi=r["aoi_mean_ms"], aoi_p95=r["aoi_p95_ms"], latency_p95=r["p95_latency_ms"],
                q_std=r["Q_t"][w:].std(), switches=r["switches_per_sec_seg"], low_q=100 * (q < 1.0).mean(), ms=r["ms_per_tti"])


def job(task):
    import torch
    torch.set_num_threads(1)
    exp, names, over, K, N, seed, tr, tag = task
    over = dict(over)
    chan = over.pop("channel", {})
    cfg = replace(config(), **over)
    ep = VariantChannel(cfg, **chan).generate(K=K, N=N, T=300, seed=seed)
    return [row(run(n, ep, cfg, tr, jakes=chan.get("fading") == "jakes"), theta=ep.theta_k, exp=exp, method=n, seed=seed, train_seed=tr, **tag) for n in names]


def policy_job(task):
    """T1: how different are the learned priorities between UAVs?"""
    seed, tr = task
    cfg = config()
    ep = LAWNChannelSimulator(cfg).generate(K=20, N=52, T=300, seed=seed)
    ctl = UpgradedController(cfg, load("predictor", tr), load("full", tr))
    log, inner = [], ctl.decide

    def decide(*a, **k):
        out = inner(*a, **k)
        log.append(np.stack([ctl.last["alpha"], ctl.last["price"], ctl.last["risk"]]))
        return out

    ctl.decide = decide
    evaluate_scheduler(ep, NEW, cfg, controller=ctl)
    x = np.stack(log)[20:]
    rows = [dict(seed=seed, train_seed=tr, output=n, mean=x[:, i].mean(), std_between_uavs=x[:, i].std(axis=1).mean(), std_over_time=x[:, i].std(axis=0).mean(),
                 **{f"ring{g + 1}": x[:, i, 5 * g:5 * g + 5].mean() for g in range(4)}) for i, n in enumerate(("alpha", "price", "risk"))]
    b = load("bank", tr)
    r = evaluate_scheduler(ep, "Proposed (C1-C5)", cfg, ppo_agent=b["ppo_attn"], predictor=b["gru"])["alpha_hist"][20:]
    rows.append(dict(seed=seed, train_seed=tr, output="alpha (previous PPO)", mean=r.mean(), std_between_uavs=r.std(axis=1).mean(), std_over_time=r.std(axis=0).mean(),
                     **{f"ring{g + 1}": r[:, 5 * g:5 * g + 5].mean() for g in range(4)}))
    return rows


def predictor_job(task):
    import torch
    torch.set_num_threads(1)
    d, seed, tr, fading = task
    cfg = replace(config(), cqi_delay_ttis=d)
    ep = VariantChannel(cfg, fading=fading).generate(K=20, N=52, T=200, seed=seed)
    true, obs = CQI_SE_TABLE[ep.cqi_true][8:], CQI_SE_TABLE[ep.cqi_obs][8:]
    mu, sg = load("predictor_jakes" if fading == "jakes" else "predictor", tr).predict_episode(ep)
    mu, sg = mu[8:], sg[8:]
    f, _ = predict_cqi_with_uncertainty(load("bank", tr)["gru"], ep, 8)
    shift = f[:, :, 0] - ep.cqi_obs.mean(axis=2)
    old = np.interp(np.clip(ep.cqi_obs + shift[:, :, None], 1, 15), np.arange(16.0), CQI_SE_TABLE)[8:]
    out = []
    for name, p in (("Last report", obs), ("Previous GRU (wideband shift)", old), ("Upgraded per-RB network", mu)):
        out.append(dict(channel=fading, delay=d, seed=seed, train_seed=tr, method=name, rmse=np.sqrt(((p - true) ** 2).mean()), mae=np.abs(p - true).mean()))
    z = (true - mu) / sg
    out[-1].update({f"cov{int(c * 100)}": (np.abs(z) <= stats.norm.ppf(0.5 + c / 2)).mean() for c in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)})
    return out


def tasks():
    t = []
    full = BASE + (NEW,)
    abl = tuple(f"{NEW}|{v}" for v in ("averaged", "scalar", "no_policy", "no_c1", "no_c2", "no_c4", "no_c3", "no_olla", "class_weights", "oracle", "reliable")) + ("PF + C3, 3% BLER target",)
    for tr in SEEDS:
        t += [("main", full + abl, {}, 20, 52, s, tr, {}) for s in TEST]
        t += [("fresh", ("Base Paper (DQN)", "PF + C3 Repair", "Previous (Attention-PPO)", NEW, f"{NEW}|reliable", "PF + C3, 3% BLER target"), {}, 20, 52, s, tr, {}) for s in FRESH]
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
    phys = ("Round Robin (RR)", "Proportional Fair (PF)", "PF, updated per RB", "PF + limit", "RR + C3 Repair", "PF + C3 Repair", "Previous (Attention-PPO)", NEW)
    for tr in SEEDS:
        for s in TEST[:6]:
            t.append(("fast_fading", few + (f"{NEW}|no_c2", f"{NEW}|no_policy", f"{NEW}|no_policy_no_c2"), {"channel": {"fading": "jakes"}}, 20, 52, s, tr, {}))
            t.append(("umaav", phys, {"channel": {"pathloss": "umaav"}}, 20, 52, s, tr, {}))
            t.append(("c5_order", ("PF, updated per RB",), {}, 20, 52, s, tr, {}))
            t += [("content", (f"{NEW}|aware", f"{NEW}|blind"), {"content_hetero": h}, 20, 52, s, tr, {"x": h}) for h in (0.0, 1.0, 2.0, 3.0)]
            t += [("bler_target", ("PF + C3 Repair", NEW), {"olla_target_bler": b}, 20, 52, s, tr, {"x": b}) for b in (0.02, 0.03, 0.05, 0.1, 0.2)]
            t += [("online", (NEW, f"{NEW}|online=0.3"), {}, k, 52, s, tr, {"x": k}) for k in (12, 20, 32)]
    return t


def reproduction():
    """T8: error-free channel of the base paper, bars of its Figs. 9 and 12 (read off the plots, about +-0.3) against ours."""
    from uav_opt.channel_paper import PaperChannelSimulator
    paper = {("bandwidth", 25): (32.9, 29.2, 20.8, 24.2), ("bandwidth", 52): (39.2, 35.1, 25.2, 34.0), ("bandwidth", 79): (42.9, 38.0, 27.8, 39.7), ("bandwidth", 106): (44.6, 40.4, 29.6, 42.4),
             ("step", 0.33): (39.2, 35.1, 25.2, 34.0), ("step", 0.5): (38.8, 34.9, 24.1, 32.0), ("step", 1.0): (37.4, 34.3, 22.0, 20.7)}
    rows = []
    for (sweep, x), vals in paper.items():
        cfg = replace(config(), scenario="paper", content_aware=False, bitrate_step_mbps=x if sweep == "step" else 0.33)
        eps = [PaperChannelSimulator(cfg).generate(K=20, N=int(x) if sweep == "bandwidth" else 52, T=300, seed=s) for s in TEST]
        rows.append(dict(sweep=sweep, x=x, method="Proposed / DQN", published=vals[0], ours=43.13 if x in (52, 0.33) else np.nan))  # DQN value: phase1_log.txt
        for m, v in zip(("Proportional Fair (PF)", "Best-CQI", "Round Robin (RR)"), vals[1:]):
            rows.append(dict(sweep=sweep, x=x, method=m, published=v, ours=np.mean([evaluate_scheduler(e, m, cfg)["Q_t"][20:].mean() for e in eps])))
    return pd.DataFrame(rows)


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
        prow = [r for rs in ex.map(predictor_job, [(d, s, tr, f) for f in ("ar1", "jakes") for d in (0, 1, 2, 4, 6) for s in TEST[:5] for tr in SEEDS]) for r in rs]
        pol = [r for rs in ex.map(policy_job, [(s, tr) for s in TEST for tr in SEEDS]) for r in rs]
    pd.DataFrame(pol).to_csv(OUT / "t1_policy_outputs.csv", index=False)
    reproduction().to_csv(OUT / "t8_reproduction.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "raw_runs.csv", index=False)
    pd.DataFrame(prow).to_csv(OUT / "c2_prediction.csv", index=False)
    met = ["quality", "weighted_qoe", "outage", "outage_worst", "low_q", "goodput", "bler", "jain", "p5", "aoi", "spec_eff", "min_rate_met"]
    sig = []
    m = df[df.exp == "main"]
    for b in BASE[1:]:
        sig += [dict(paired(m, NEW, b, k), exp="main") for k in met]
    for v in ("averaged", "scalar", "no_policy", "no_c1", "no_c2", "no_c4", "no_c3", "no_olla", "class_weights", "oracle", "reliable"):
        sig += [dict(paired(m, NEW, f"{NEW}|{v}", k), exp="ablation") for k in met]
    f = df[df.exp == "fresh"]
    for b in ("Base Paper (DQN)", "PF + C3 Repair", "Previous (Attention-PPO)"):
        sig += [dict(paired(f, NEW, b, k), exp="fresh") for k in met]
    for e, x in (("main", m), ("fresh", f)):
        sig += [dict(paired(x, f"{NEW}|reliable", "PF + C3, 3% BLER target", k), exp=e) for k in met]
    s = pd.DataFrame(sig)
    order = s.p.fillna(1).to_numpy().argsort()
    adj = np.maximum.accumulate(s.p.fillna(1).to_numpy()[order] * np.arange(len(s), 0, -1))
    s.loc[s.index[order], "p_holm"] = np.minimum(adj, 1.0)
    s.to_csv(OUT / "paired_tests.csv", index=False)
    summ = df[df.exp.isin(["main", "fresh", "fast_fading", "umaav", "c5_order"])].groupby(["exp", "method"], sort=False)[met + ["max_rb", "over_limit", "top_share", "q_high", "q_med", "q_low", "outage_high", "aoi_p95", "q_std"]].mean()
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
