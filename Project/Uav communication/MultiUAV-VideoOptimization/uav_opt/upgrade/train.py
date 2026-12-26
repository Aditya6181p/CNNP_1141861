"""C1 learning: direct policy search for the per-UAV (alpha, outage price, risk) network.

Antithetic evolution strategies with Adam. Every rollout runs through `evaluate_scheduler`, i.e. the evaluation
loop itself with HARQ, OLLA and the unmodified C3 layer, so there is no gap between training and test dynamics
(the earlier PPO loop trained without HARQ retransmissions).
Training channel seeds start at 100000 and validation seeds at 5001; the test seeds are never touched here.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.upgrade.controller import N_PARAMS, POLICY_HID, POLICY_IN, UpgradedController, UpgradeOptions
from uav_opt.upgrade.predictor import PerRBPredictor

OUTAGE_COST = 8.0  # objective units per unit fleet outage ratio
VAL_SEEDS = tuple(range(5001, 5009))


def objective(res: Dict[str, Any], opt: UpgradeOptions, warm: int = 20) -> float:
    """20-UAV-normalised QoE minus the outage cost. Without C4 the objective is plain quality, as in the base paper."""
    K = res["Q_tk"].shape[1]
    q = float(res["Q_t"][warm:].mean()) * 20.0 / K
    if opt.use_content:
        q = 0.5 * q + 0.5 * float(res["weighted_qoe"]) * 20.0 / K
    return q - (OUTAGE_COST * float(res["outage_rate"].mean()) if opt.use_outage_price else 0.0)


def make_episodes(cfg: SimConfig, predictor: Optional[PerRBPredictor], n: int, T: int, seed: int, rng) -> List[Tuple]:
    eps = []
    for i in range(n):
        base = rng.random() < 0.5
        K = 20 if base else int(rng.choice([8, 12, 16, 24]))
        N = 52 if base else int(rng.choice([25, 52, 79]))
        c = replace(cfg, cqi_delay_ttis=2 if base else int(rng.choice([1, 2, 4])), uav_speed_mps=12.0 if base else float(rng.choice([5, 12, 20])))
        ep = LAWNChannelSimulator(c).generate(K=K, N=N, T=T, seed=seed + i)
        eps.append((c, ep, predictor.predict_episode(ep) if predictor is not None else None))
    return eps


def rollout(vec, opt, item, predictor) -> float:
    c, ep, cache = item
    ctl = UpgradedController(c, predictor, vec, opt)
    ctl.cache = cache
    return objective(evaluate_scheduler(ep, "Upgraded (C1-C5)", c, controller=ctl), opt)


def train_policy(cfg: SimConfig, predictor, opt: UpgradeOptions, seed: int = 42, generations: int = 45, pairs: int = 12,
                 eps_per_gen: int = 2, pool: int = 48, sigma: float = 0.10, lr: float = 0.04, T: int = 120, val_every: int = 5,
                 log: bool = False) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    rng = np.random.default_rng(seed)
    pred = predictor if opt.use_predictor else None
    train = make_episodes(cfg, pred, pool, T, 100000 + 1000 * (seed % 97), rng)
    val = [(cfg, ep, pred.predict_episode(ep) if pred is not None else None)
           for ep in (LAWNChannelSimulator(cfg).generate(K=20, N=52, T=220, seed=s) for s in VAL_SEEDS)]
    d = 2 * POLICY_IN * POLICY_HID
    vec = np.zeros(N_PARAMS)
    vec[:d] = rng.normal(0.0, 1.0 / np.sqrt(2 * POLICY_IN), d)
    m = np.zeros_like(vec)
    v = np.zeros_like(vec)
    hist: List[Dict[str, float]] = []
    best, best_vec = -np.inf, vec.copy()
    for g in range(generations + 1):
        if g % val_every == 0 or g == generations:
            s = float(np.mean([rollout(vec, opt, it, predictor) for it in val]))
            hist.append({"generation": g, "val_objective": s})
            if log:
                print(seed, g, round(s, 4), flush=True)
            if s > best:
                best, best_vec = s, vec.copy()
        if g == generations:
            break
        items = [train[i] for i in rng.choice(pool, eps_per_gen, replace=False)]
        noise = rng.normal(size=(pairs, len(vec)))
        diff = np.array([np.mean([rollout(vec + sigma * e, opt, it, predictor) - rollout(vec - sigma * e, opt, it, predictor) for it in items]) for e in noise])
        grad = (diff[:, None] * noise).mean(axis=0) / (2 * sigma)
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad ** 2
        vec = vec + lr * (1.0 - 0.7 * g / generations) * (m / (1 - 0.9 ** (g + 1))) / (np.sqrt(v / (1 - 0.99 ** (g + 1))) + 1e-8)
    return best_vec, hist
