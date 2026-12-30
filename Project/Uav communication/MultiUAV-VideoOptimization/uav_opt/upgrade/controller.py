"""Per-TTI controller joining C2 (forecast), C4 (content, mission and outage price) and C1 (learned priorities)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from uav_opt.channel_a2g import ChannelEpisode
from uav_opt.config import SimConfig
from uav_opt.tables import CQI_SE_TABLE
from uav_opt.upgrade.allocator import FAIL_LOSS, MCS, allocate, njit
from uav_opt.upgrade.predictor import PerRBPredictor, features_at

POLICY_IN = 14
POLICY_HID = 16
POLICY_OUT = 3
N_PARAMS = 2 * POLICY_IN * POLICY_HID + POLICY_HID + POLICY_HID * POLICY_OUT + POLICY_OUT


@dataclass
class UpgradeOptions:
    """Switches used by the ablation study. Defaults are the full method."""

    use_c1_allocator: bool = True     # False: base-paper style per-RB weighted argmax (scalar alpha = 1) seeds C3
    use_policy: bool = True           # False: fixed alpha = 1, fixed outage price and risk level
    per_uav: bool = True              # False: fleet-averaged (scalar) policy outputs
    use_predictor: bool = True        # C2
    use_content: bool = True          # C4: scheduler sees theta_k and mission weights
    use_outage_price: bool = True     # C4: Lagrangian price on zero-rate TTIs
    mission_power: float = 0.5        # C4: exponent on the mission weight (0 = quality only)
    base_price: float = 0.03          # price in quality units per served TTI
    base_risk: float = -0.4           # planning level mu - risk * sigma
    harq_value: float = 0.5
    window_floor: float = 0.3         # Mbps-TTI added to the window sum
    sweeps: int = 1
    harq_credit: bool = True          # C1: count retransmissions due now as service that needs no new block
    online_price: float = 0.0         # C4: step of the online outage-price update (0 = fixed price)
    outage_target: float = 0.10


def mission_weights(theta: np.ndarray, cfg: SimConfig) -> np.ndarray:
    return np.where(theta > 1.05, cfg.mission_weight_high, np.where(theta < 0.90, cfg.mission_weight_low, cfg.mission_weight_med))


@njit(cache=True, fastmath=True)
def policy_forward(vec, feats, per_uav):
    """Permutation-equivariant shared network: own features + fleet mean -> (alpha, price, risk) adjustments in (-1, 1)."""
    K, F = feats.shape
    H, O_ = POLICY_HID, POLICY_OUT
    d = 2 * F
    mean = np.zeros(F)
    for k in range(K):
        for i in range(F):
            mean[i] += feats[k, i] / K
    out = np.empty((K, O_))
    for k in range(K):
        z = vec[-O_:].copy()
        for h in range(H):
            a = vec[d * H + h]
            for i in range(F):
                a += feats[k, i] * vec[i * H + h] + mean[i] * vec[(F + i) * H + h]
            a = math.tanh(a)
            for o in range(O_):
                z[o] += a * vec[d * H + H + h * O_ + o]
        for o in range(O_):
            out[k, o] = math.tanh(z[o])
    if not per_uav:
        for o in range(O_):
            out[:, o] = out[:, o].mean()
    return out


@njit(cache=True)
def uav_features(mu, sg, prev, expiring, zero_run, olla_db, dist, theta, mission):
    K, N = mu.shape
    m = min(4, N)  # HARQ can leave fewer than four RBs
    X = np.empty((K, POLICY_IN))
    lp = np.log(prev)
    lt = np.empty(K)
    for k in range(K):
        lt[k] = math.log(max(np.sort(mu[k])[N - m:].mean(), 0.1))
    lpm, ltm = lp.mean(), lt.mean()
    for k in range(K):
        X[k] = np.array([lp[k] - lpm, lp[k] - 2.0, expiring[k] / prev[k], min(zero_run[k], 6) / 3.0, lt[k] - ltm, lt[k],
                         mu[k].mean() / 3.0, sg[k].mean() * 2.0 - 1.0, olla_db[k] / 2.0, dist[k] / 800.0 - 1.25,
                         (theta[k] - 0.976) * 6.0, math.log(mission[k]), N / K / 2.0 - 1.3, 1.0])
    return X


class UpgradedController:
    """Produces the inputs of the unmodified C3 layer: planning CQI, weights and the initial RB owners."""

    def __init__(self, cfg: SimConfig, predictor: Optional[PerRBPredictor], policy: Optional[np.ndarray], opt: Optional[UpgradeOptions] = None) -> None:
        self.cfg, self.predictor, self.policy = cfg, predictor, policy
        self.opt = opt or UpgradeOptions()
        self.cache: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.last: Dict[str, Any] = {}
        self.dual = 1.0
        self.max_rb = 0

    def use_c2(self) -> bool:
        return self.opt.use_predictor and self.predictor is not None

    @staticmethod
    def due_now(harq, t: int, K: int) -> Tuple[np.ndarray, np.ndarray]:
        """Chance that a due retransmission delivers now, and its expected rate. The BS knows its own HARQ queues,
        not the true error rate, so a nominal first-attempt error rate is used."""
        miss, rate = np.ones(K), np.zeros(K)
        for k, q in enumerate(harq.queues):
            for due, retx, r, _, _, _ in q:
                if due == t:
                    ok = 1.0 - FAIL_LOSS * harq.chase_gain ** retx
                    miss[k] *= 1.0 - ok
                    rate[k] += ok * r
        return miss, rate

    def forecast(self, ep: ChannelEpisode, t: int) -> Tuple[np.ndarray, np.ndarray]:
        if not self.use_c2():
            se = CQI_SE_TABLE[ep.cqi_obs[t]]
            return se, np.zeros_like(se)
        if self.cache is not None:
            return self.cache[0][t], self.cache[1][t]
        return self.predictor.predict(features_at(ep, t))

    def decide(self, ep: ChannelEpisode, t: int, R_hist: np.ndarray, n_ret: int, olla_db: np.ndarray, theta: np.ndarray, step: float, smax: int, harq=None):
        """Return (cqi_plan int (K, N_eff), weights (K,), owner (N_eff,)) for TTI t."""
        cfg, opt = self.cfg, self.opt
        c2 = self.use_c2()
        W = cfg.window_size_t0
        mu, sg = self.forecast(ep, t)
        mu, sg = mu[:, n_ret:], sg[:, n_ret:]
        K, N = mu.shape
        lo = max(0, t - W + 1)
        prev = R_hist[lo:t].sum(axis=0) + opt.window_floor
        th = theta if opt.use_content else np.full(K, cfg.theta_base)
        mis = mission_weights(th, cfg) if opt.use_content else np.ones(K)
        w = th * mis ** opt.mission_power
        alpha = np.ones(K)
        price = np.full(K, opt.base_price if opt.use_outage_price else 0.0)
        risk = np.full(K, opt.base_risk if c2 else 0.0)
        if opt.use_policy and self.policy is not None:
            served = R_hist[max(0, t - 6):t] > 0.01
            zero_run = np.where(served.any(axis=0), np.argmax(served[::-1], axis=0), served.shape[0]) if t > 0 else np.zeros(K)
            f = uav_features(np.ascontiguousarray(mu), np.ascontiguousarray(sg), prev, R_hist[lo].copy() if t - lo >= W - 1 else np.zeros(K), zero_run.astype(float), np.asarray(olla_db, dtype=float), ep.distances_2d[t], th.astype(float), mis.astype(float))
            z = policy_forward(self.policy, f, opt.per_uav)
            alpha = 1.0 + z[:, 0]
            price = price * np.exp(1.5 * z[:, 1])
            risk = risk + 0.6 * z[:, 2] if c2 else risk
        if opt.online_price > 0.0 and t > 0:
            self.dual = float(np.clip(self.dual * np.exp(opt.online_price * ((R_hist[t - 1] <= 0.01).mean() - opt.outage_target)), 0.2, 5.0))
            price = price * self.dual
        if opt.harq_credit and harq is not None and n_ret > 0:
            miss, rate = self.due_now(harq, t, K)
            price = price * miss
            prev = prev + rate
        self.last = {"alpha": alpha, "price": price, "risk": risk}

        se_plan = np.clip(mu - risk[:, None] * sg, CQI_SE_TABLE[1], CQI_SE_TABLE[15])
        cqi_plan = np.clip(np.rint(np.interp(se_plan, CQI_SE_TABLE[1:], np.arange(1.0, 16.0))), 1, 15).astype(int) if c2 else ep.cqi_obs[t][:, n_ret:]
        se_int = CQI_SE_TABLE[cqi_plan]
        c3_weights = (prev / W) ** (-1.0) * w
        if not opt.use_c1_allocator:
            return cqi_plan, c3_weights, None
        ctx = (10.0 ** (0.1 * np.asarray(olla_db, dtype=float)), w.astype(float), prev, alpha, price, float(prev.mean()),
               opt.harq_value, int(c2), float(step), int(smax), MCS, cfg.eesm_beta, float(cfg.power_ref_rbs), cfg.rb_bandwidth_mhz, np.zeros(K))
        max_rb = self.max_rb = int(np.clip(math.ceil(cfg.rb_cap_factor * ep.cqi_obs.shape[2] / K), 4, 12))
        owner = allocate(se_int, np.ascontiguousarray(mu), np.ascontiguousarray(sg), max_rb, opt.sweeps, ctx)
        idle = owner < 0
        if idle.any():
            count = np.bincount(owner[~idle], minlength=K)
            for n in np.flatnonzero(idle):
                k = int(np.argmax(np.where(count < max_rb, c3_weights * se_int[:, n], -1.0)))
                owner[n] = k
                count[k] += 1
        return cqi_plan, c3_weights, owner
