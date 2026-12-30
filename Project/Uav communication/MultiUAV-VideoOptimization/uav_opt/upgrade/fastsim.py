"""Fast episode-level evaluation on top of the compiled loop in kernels.py, plus the metric definitions.

`simulate` repeats `evaluate_scheduler` for schedulers without the C3 repair; test_upgrade.py checks both give the same rates.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from uav_opt.upgrade.kernels import N_PARAMS, RULES, SE_TAB, WINDOW, simulate


def metrics(R, B, X, theta, beta, mission, warm: int = 20) -> Dict[str, float]:
    """Same definitions as evaluate_scheduler, normalised so that 'quality' is the fleet sum."""
    T, K = R.shape
    c = np.vstack([np.zeros((1, K)), np.cumsum(R, axis=0)])
    i = np.arange(T)
    lo = np.maximum(0, i - WINDOW + 1)
    rbar = (c[i + 1] - c[lo]) / (i + 1 - lo)[:, None]
    q = np.where(rbar > 1e-9, np.maximum(theta * np.log10(beta * np.maximum(rbar, 1e-9)), 0.0), 0.0)[warm:]
    out = (R <= 0.01)[warm:]
    age = np.zeros(K)
    tot = 0.0
    for row in (R <= 0.01):
        age = np.where(row, age + 1.0, 0.0)
        tot += age.mean()
    m = q.mean(axis=0)
    return dict(quality=q.sum(axis=1).mean(), weighted_qoe=float((q * mission).sum(axis=1).mean() / mission.mean()), outage=100 * out.mean(),
                outage_worst=100 * out.mean(axis=0).max(), bler=100 * float(B[warm:].mean()), jain=float(m.sum() ** 2 / (K * (m ** 2).sum())),
                p5=float(np.percentile(m, 5)), goodput=float(R[warm:].sum(axis=1).mean()), aoi=tot / T, rb_used=int(X[warm:].max()),
                q_high=float(m[mission == mission.max()].mean()), q_low=float(m[mission == mission.min()].mean()))


# Fixed settings of the upgraded method, chosen on training seeds. alpha/price/risk are the point the learned policy adjusts.
DEFAULT = dict(rule="upgraded", policy=None, per_uav=True, alpha=1.0, price=0.065, risk=-1.5, eta=0.5, harq_value=0.15, c2=True, round_cqi=False,
               credit=True, max_rb=0, sweeps=1, per_rb=False, arrival=1.0, olla=True, target=0.10, step=0.33, smax=30, pref=4.0, seed=42,
               use_theta=True, mcs=True, fill=True, cal=0.0, pend=1.0, blend=0.0)


def run(ep, theta, beta, mission, forecast=None, score=None, **kw) -> Dict[str, np.ndarray]:
    """Simulate one scheduler on one episode. `mission` holds the class weights used for scoring and, if eta > 0, for scheduling.
    `score` = (theta, beta, mission) used for scoring when the scheduler is given wrong content parameters."""
    o = {**DEFAULT, **kw}
    T, K, N = ep.cqi_true.shape
    if forecast is None:
        o["c2"] = False
        if o["rule"] == "upgraded":
            forecast = (SE_TAB[ep.cqi_obs].astype(np.float32), np.zeros(ep.cqi_obs.shape, np.float32))
        else:
            forecast = (np.zeros((1, 1, 1), np.float32),) * 2
    cap = o["max_rb"] or int(np.clip(math.ceil(1.5 * N / K), 4, 12))
    vec = np.zeros(N_PARAMS) if o["policy"] is None else np.asarray(o["policy"], float)
    R, B, X, M = simulate(RULES[o["rule"]], ep.cqi_obs, ep.cqi_true, forecast[0], forecast[1], ep.distances_2d,
                          theta.astype(float) if o["use_theta"] else np.full(K, 0.976), mission.astype(float), vec, o["policy"] is not None, o["per_uav"],
                          float(o["alpha"]), float(o["price"]), float(o["risk"]), float(o["eta"]), float(o["harq_value"]), bool(o["c2"]), bool(o["round_cqi"]),
                          bool(o["credit"]), int(cap), int(o["sweeps"]), bool(o["per_rb"]), float(o["arrival"]), float(o["step"]), int(o["smax"]), float(o["pref"]),
                          bool(o["olla"]), float(o["target"]), 2 if (o["mcs"] and o["c2"]) else int(o["c2"]), bool(o["fill"]), float(o["cal"]), float(o["pend"]), float(o["blend"]), np.random.default_rng(o["seed"] + 99), np.random.default_rng(o["seed"]))
    return dict(R=R, B=B, X=X, M=M, **metrics(R, B, X, *(score or (theta, beta, mission))))
