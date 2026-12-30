"""The v3 scheduler as it runs online: one `decide` call per TTI. Uses the same compiled kernel as fastsim.py.

Differences from controller.py (v2): the MCS is chosen jointly with the RBs and the video rate, blocks waiting for a
retransmission count as expected service, and C3 is an optional stage because it adds nothing on top of this allocation.
"""

from __future__ import annotations

import math

import numpy as np

from uav_opt.upgrade.controller import mission_weights
from uav_opt.upgrade.fastsim import DEFAULT
from uav_opt.upgrade.kernels import FAIL_LOSS, MCS, N_PARAMS, SE_TAB, WINDOW, decide_core, plan_mcs
from uav_opt.upgrade.predictor import features_at


class OnlineScheduler:
    direct = True  # evaluate_scheduler passes the returned planning SE straight to link.py

    def __init__(self, cfg, predictor, policy=None, use_c3: bool = False, mission=None, **kw):
        self.cfg, self.predictor, self.policy, self.use_c3, self.mission = cfg, predictor, policy, use_c3, mission
        self.o = {**DEFAULT, **kw}
        self.last = {}
        self.max_rb = 0

    def pending(self, harq, t, K):
        miss, due = np.ones(K), np.zeros(K)
        if harq is not None and self.o["credit"]:
            for k, q in enumerate(harq.queues):
                for due_t, retx, rate, *_ in q:
                    ok = 1.0 - FAIL_LOSS * harq.chase_gain ** retx
                    if due_t == t:
                        miss[k] *= 1.0 - ok
                        due[k] += ok * rate
                    else:
                        due[k] += self.o["pend"] * ok * rate
        return miss, due

    def decide(self, ep, t, R_hist, n_ret, olla_db, theta, step, smax, harq=None):
        """Return (planning SE (K, N_eff), weights (K,), owner (N_eff,)) for TTI t from past information only."""
        o, K = self.o, len(theta)
        self.max_rb = cap = o["max_rb"] or int(np.clip(math.ceil(1.5 * ep.cqi_obs.shape[2] / K), 4, 12))
        if self.predictor is not None:
            mu, sg = self.predictor.predict(features_at(ep, t))
        else:
            mu = SE_TAB[ep.cqi_obs[t]]
            sg = np.zeros_like(mu)
        mu, sg = np.ascontiguousarray(mu[:, n_ret:], dtype=float), np.ascontiguousarray(sg[:, n_ret:], dtype=float)
        lo = max(0, t - WINDOW + 1)
        prev = R_hist[lo:t].sum(axis=0) + 0.3
        expiring = R_hist[lo].copy() if t - lo >= WINDOW - 1 else np.zeros(K)
        served = R_hist[max(0, t - 6):t] > 0.01
        zero = np.where(served.any(axis=0), np.argmax(served[::-1], axis=0), served.shape[0]).astype(float) if t > 0 else np.zeros(K)
        miss, due = self.pending(harq, t, K)
        c2 = self.predictor is not None
        mode = 2 if (c2 and o["mcs"]) else int(c2)
        off = np.asarray(olla_db, dtype=float)
        ms = mission_weights(theta, self.cfg) if self.mission is None else self.mission
        vec = np.zeros(N_PARAMS) if self.policy is None else self.policy
        owner, plan, alpha, price, risk, _ = decide_core(
            mu, sg, prev, expiring, zero, miss, due, off, ep.distances_2d[t].astype(float), theta.astype(float), ms.astype(float), vec, self.policy is not None,
            o["per_uav"], float(o["alpha"]), float(o["price"]), float(o["risk"]), float(o["eta"]), float(o["harq_value"]), c2, self.use_c3, int(cap),
            int(o["sweeps"]), float(step), int(smax), float(o["pref"]), 1 if self.use_c3 and c2 else mode, np.zeros(K), bool(o["fill"]))
        self.last = {"alpha": alpha, "price": price, "risk": risk}
        w = theta * ms ** o["eta"]
        self._ctx = (mu, sg, (10.0 ** (0.1 * off), w.astype(float), prev + due, alpha, price * miss, float((prev + due).mean()), float(o["harq_value"]), mode, float(step), int(smax),
                              MCS, 1.5, float(o["pref"]), 0.18, np.zeros(K)))
        return plan, w * WINDOW / prev, owner

    def finish(self, owner, plan):
        """Optional C3 path: C3 has changed the owners, so choose the MCS again for the final allocation."""
        mu, sg, ctx = self._ctx
        plan = plan.copy()
        plan_mcs(owner, plan, mu, sg, ctx, int(max(np.bincount(owner[owner >= 0], minlength=len(plan)).max(), 1)))
        return plan
