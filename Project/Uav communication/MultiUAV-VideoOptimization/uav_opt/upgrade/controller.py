"""Per-TTI controller joining C2 (forecast), C4 (content, mission and outage price) and C1 (learned priorities)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from uav_opt.channel_a2g import ChannelEpisode
from uav_opt.config import SimConfig
from uav_opt.tables import CQI_SE_TABLE
from uav_opt.upgrade.allocator import MCS, allocate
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
    sweeps: int = 2


def mission_weights(theta: np.ndarray, cfg: SimConfig) -> np.ndarray:
    return np.where(theta > 1.05, cfg.mission_weight_high, np.where(theta < 0.90, cfg.mission_weight_low, cfg.mission_weight_med))


def policy_forward(vec: np.ndarray, feats: np.ndarray, per_uav: bool) -> np.ndarray:
    """Permutation-equivariant shared network: own features + fleet mean -> (alpha, price, risk) adjustments in (-1, 1)."""
    d, h, o = 2 * POLICY_IN, POLICY_HID, POLICY_OUT
    W1 = vec[:d * h].reshape(d, h)
    b1 = vec[d * h:d * h + h]
    W2 = vec[d * h + h:d * h + h + h * o].reshape(h, o)
    b2 = vec[-o:]
    x = np.concatenate([feats, np.broadcast_to(feats.mean(axis=0), feats.shape)], axis=1)
    z = np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2)
    return z if per_uav else np.broadcast_to(z.mean(axis=0), z.shape)


class UpgradedController:
    """Produces the inputs of the unmodified C3 layer: planning CQI, weights and the initial RB owners."""

    def __init__(self, cfg: SimConfig, predictor: Optional[PerRBPredictor], policy: Optional[np.ndarray], opt: Optional[UpgradeOptions] = None) -> None:
        self.cfg, self.predictor, self.policy = cfg, predictor, policy
        self.opt = opt or UpgradeOptions()
        self.cache: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.last: Dict[str, Any] = {}

    def forecast(self, ep: ChannelEpisode, t: int) -> Tuple[np.ndarray, np.ndarray]:
        if not self.opt.use_predictor or self.predictor is None:
            se = CQI_SE_TABLE[ep.cqi_obs[t]]
            return se, np.zeros_like(se)
        if self.cache is not None:
            return self.cache[0][t], self.cache[1][t]
        return self.predictor.predict(features_at(ep, t))

    def _features(self, mu, sg, prev, expiring, zero_run, olla_db, dist, theta, mission, n_eff) -> np.ndarray:
        K = len(prev)
        m = min(4, mu.shape[1])  # HARQ can leave fewer than four RBs
        top = np.partition(mu, mu.shape[1] - m, axis=1)[:, -m:].mean(axis=1)
        lp = np.log(prev)
        lt = np.log(np.maximum(top, 0.1))
        return np.stack([
            lp - lp.mean(), lp - 2.0, expiring / prev, np.minimum(zero_run, 6) / 3.0, lt - lt.mean(), lt,
            mu.mean(axis=1) / 3.0, sg.mean(axis=1) * 2.0 - 1.0, olla_db / 2.0, dist / 800.0 - 1.25,
            (theta - 0.976) * 6.0, np.log(mission), np.full(K, n_eff / K / 2.0 - 1.3), np.full(K, 1.0)], axis=1)

    def decide(self, ep: ChannelEpisode, t: int, R_hist: np.ndarray, n_ret: int, olla_db: np.ndarray, theta: np.ndarray, step: float, smax: int):
        """Return (cqi_plan int (K, N_eff), weights (K,), owner (N_eff,)) for TTI t."""
        cfg, opt = self.cfg, self.opt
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
        risk = np.full(K, opt.base_risk if opt.use_predictor else 0.0)
        if opt.use_policy and self.policy is not None:
            served = R_hist[max(0, t - 6):t] > 0.01
            zero_run = np.where(served.any(axis=0), np.argmax(served[::-1], axis=0), served.shape[0]) if t > 0 else np.zeros(K)
            f = self._features(mu, sg, prev, R_hist[lo] if t - lo >= W - 1 else np.zeros(K), zero_run, olla_db, ep.distances_2d[t], th, mis, N)
            z = policy_forward(self.policy, f, opt.per_uav)
            alpha = 1.0 + z[:, 0]
            price = price * np.exp(1.5 * z[:, 1])
            risk = risk + 0.6 * z[:, 2] if opt.use_predictor else risk
        self.last = {"alpha": alpha, "price": price, "risk": risk}

        se_plan = np.clip(mu - risk[:, None] * sg, CQI_SE_TABLE[1], CQI_SE_TABLE[15])
        cqi_plan = np.clip(np.rint(np.interp(se_plan, CQI_SE_TABLE[1:], np.arange(1.0, 16.0))), 1, 15).astype(int) if opt.use_predictor else ep.cqi_obs[t][:, n_ret:]
        se_int = CQI_SE_TABLE[cqi_plan]
        c3_weights = (prev / W) ** (-1.0) * w
        if not opt.use_c1_allocator:
            return cqi_plan, c3_weights, None
        ctx = (10.0 ** (0.1 * np.asarray(olla_db, dtype=float)), w.astype(float), prev, alpha, price, float(prev.mean()),
               opt.harq_value, bool(opt.use_predictor), float(step), int(smax), MCS, cfg.eesm_beta, float(cfg.power_ref_rbs), cfg.rb_bandwidth_mhz)
        max_rb = int(np.clip(math.ceil(cfg.rb_cap_factor * ep.cqi_obs.shape[2] / K), 4, 12))
        owner = allocate(se_int, np.ascontiguousarray(mu), np.ascontiguousarray(sg), max_rb, opt.sweeps, ctx)
        idle = owner < 0
        if idle.any():
            owner[idle] = np.argmax(c3_weights[:, None] * se_int[:, idle], axis=0)
        return cqi_plan, c3_weights, owner
