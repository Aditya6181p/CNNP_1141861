"""C1 learning, robust version: evolution strategies on the compiled loop over randomised worlds.

Each training episode draws placement (rings or random), channel (default, Jakes fading, 3GPP UMa-AV path loss), fleet size,
bandwidth, CQI delay, speed and mission weights. Validation uses fixed held-out seeds from the same mixture.
Seeds: training 200000+, validation 5001-5032. Test seeds are never used here.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from uav_opt.config import SimConfig
from uav_opt.upgrade.controller import mission_weights
from uav_opt.upgrade.fastsim import run
from uav_opt.upgrade.kernels import N_LINEAR, N_PARAMS, POLICY_HID, POLICY_IN
from uav_opt.upgrade.worlds import WORLDS, make_world

OUTAGE_COST = 0.08  # objective units per percentage point of outage


def objective(r: Dict, K: int, content: bool = True) -> float:
    """Fleet quality and mission-weighted quality in equal parts, scaled to 20 UAVs, minus the outage cost."""
    q = (0.5 * r["quality"] + 0.5 * r["weighted_qoe"]) if content else r["quality"]
    return q * 20.0 / K - (OUTAGE_COST * r["outage"] if content else 0.0)


def draw(cfg: SimConfig, rng, i: int, T: int, seed: int):
    K = 20 if rng.random() < 0.4 else int(rng.choice([8, 12, 16, 24, 28]))
    N = 52 if rng.random() < 0.6 else int(rng.choice([25, 38, 79]))
    c = replace(cfg, cqi_delay_ttis=int(rng.choice([1, 2, 2, 2, 4])), uav_speed_mps=float(rng.choice([5, 12, 12, 20])))
    ep = make_world(WORLDS[i % 4], c).generate(K=K, N=N, T=T, seed=seed)
    ms = mission_weights(ep.theta_k, cfg)
    if rng.random() < 0.5:  # class weights are an operator setting, so the policy must not depend on 0.7/1/2
        ms = np.where(ms < 1, rng.uniform(0.4, 1.0), np.where(ms > 1, rng.uniform(1.0, 3.0), 1.0))
    return ep, ms


def rollout(vec, item, **kw) -> float:
    ep, ms, fc = item
    return objective(run(ep, ep.theta_k, ep.beta_k, ms, forecast=fc, policy=vec, **kw), ep.cqi_true.shape[1])


def validation(cfg, predictor, T=300, n=32):
    """Fixed held-out episodes from the same mixture as training."""
    rng = np.random.default_rng(5001)
    out = []
    for i in range(n):
        ep, ms = draw(cfg, rng, i, T, 5001 + i)
        out.append((ep, ms, predictor.predict_episode(ep) if predictor else None))
    return out


def train(cfg: SimConfig, predictor, seed: int, generations: int = 60, pairs: int = 16, eps_per_gen: int = 6, pool: int = 120, T: int = 150,
          sigma: float = 0.12, lr: float = 0.012, val_every: int = 5, log: bool = False, linear: bool = True, **kw) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    rng = np.random.default_rng(seed)
    items = []
    for i in range(pool):
        ep, ms = draw(cfg, rng, i, T, 200000 + 1000 * (seed % 97) + i)
        items.append((ep, ms, predictor.predict_episode(ep) if predictor else None))
    val = validation(cfg, predictor)
    d = 2 * POLICY_IN * POLICY_HID
    vec = np.zeros(N_LINEAR if linear else N_PARAMS)  # the linear policy starts exactly at the fixed settings
    if not linear:
        vec[:d] = rng.normal(0.0, 1.0 / np.sqrt(2 * POLICY_IN), d)
    m, v = np.zeros_like(vec), np.zeros_like(vec)
    best, best_vec, hist = -np.inf, vec.copy(), []
    for g in range(generations + 1):
        if g % val_every == 0 or g == generations:
            s = float(np.mean([rollout(vec, it, **kw) for it in val]))
            hist.append({"generation": g, "val_objective": s})
            if log:
                print(seed, g, round(s, 4), flush=True)
            if s > best:
                best, best_vec = s, vec.copy()
        if g == generations:
            break
        batch = [items[i] for i in rng.choice(pool, eps_per_gen, replace=False)]
        noise = rng.normal(size=(pairs, len(vec)))
        diff = np.array([np.mean([rollout(vec + sigma * e, it, **kw) - rollout(vec - sigma * e, it, **kw) for it in batch]) for e in noise])
        grad = (diff[:, None] * noise).mean(axis=0) / (2 * sigma)
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad ** 2
        vec = vec + lr * (1.0 - 0.8 * g / generations) * (m / (1 - 0.9 ** (g + 1))) / (np.sqrt(v / (1 - 0.99 ** (g + 1))) + 1e-8)
    return best_vec, hist
