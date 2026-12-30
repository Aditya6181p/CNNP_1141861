"""C2: per-RB, uncertainty-aware channel predictor.

The earlier C2 forecast one wide-band mean CQI per UAV and shifted all RBs by it. RB selection depends on the
frequency-selective part, which that shift cannot express. This network predicts, for every (UAV, RB), the mean and
standard deviation of the spectral efficiency at the transmission instant from the last H delayed noisy reports of
the RB and its neighbours.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Tuple

import numpy as np
import torch
from torch import nn

from uav_opt.channel_a2g import ChannelEpisode, LAWNChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.tables import CQI_SE_TABLE
from uav_opt.upgrade.kernels import njit

HISTORY, NEIGH = 8, 2
IN_DIM = HISTORY * (2 * NEIGH + 1) + HISTORY + 3
SE_MAX = float(CQI_SE_TABLE[-1])


def features_at(ep: ChannelEpisode, t: int) -> np.ndarray:
    """(K, N, IN_DIM) features from reports received up to TTI t only."""
    obs = ep.cqi_obs[np.maximum(t - np.arange(HISTORY), 0)]
    return _features(obs, CQI_SE_TABLE, ep.distances_2d[t], ep.cqi_delay)


@njit(cache=True)
def _features(obs, se_table, dist, delay):
    """obs: (HISTORY, K, N) reports, newest first."""
    H, K, N = obs.shape
    X = np.empty((K, N, IN_DIM), np.float32)
    for k in range(K):
        m = np.empty(H)
        for h in range(H):
            m[h] = obs[h, k].mean() / 5.0
        sd = obs[0, k].std() / 3.0
        for n in range(N):
            j = 0
            for h in range(H):
                for l in range(-NEIGH, NEIGH + 1):
                    X[k, n, j] = se_table[obs[h, k, min(max(n + l, 0), N - 1)]]
                    j += 1
            for h in range(H):
                X[k, n, j] = m[h]
                j += 1
            X[k, n, j] = sd
            X[k, n, j + 1] = dist[k] / 1600.0
            X[k, n, j + 2] = delay / 6.0
    return X


class PerRBPredictor(nn.Module):
    """Residual MLP: last report + correction, and a predictive standard deviation."""

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(IN_DIM, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))
        self._np = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.net(x)
        return x[..., NEIGH] + z[..., 0], nn.functional.softplus(z[..., 1]) + 0.02

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Single-precision NumPy inference, used online inside the TTI loop."""
        if self._np is None:
            self._np = [np.ascontiguousarray(v.detach().numpy().astype(np.float32)) for m in self.net if isinstance(m, nn.Linear) for v in (m.weight.T, m.bias)]
        w1, b1, w2, b2, w3, b3 = self._np
        h = X.reshape(-1, IN_DIM) @ w1
        h += b1
        h = np.maximum(h, 0.0, out=h) @ w2
        h += b2
        h = np.maximum(h, 0.0, out=h) @ w3
        h += b3
        h = h.reshape(*X.shape[:-1], 2)
        mu = np.clip(X[..., NEIGH] + h[..., 0], 0.05, SE_MAX)
        sg = np.log1p(np.exp(-np.abs(h[..., 1]))) + np.maximum(h[..., 1], 0.0) + 0.02
        return mu.astype(float), sg.astype(float)

    def predict_episode(self, ep: ChannelEpisode) -> Tuple[np.ndarray, np.ndarray]:
        T, K, N = ep.cqi_obs.shape
        mu, sg = np.empty((T, K, N), np.float32), np.empty((T, K, N), np.float32)
        for t in range(T):
            mu[t], sg[t] = self.predict(features_at(ep, t))
        return mu, sg


def train_per_rb_predictor(cfg: SimConfig, seed: int = 42, episodes: int = 48, epochs: int = 14,
                            simulator=LAWNChannelSimulator, width: int = 32) -> Tuple[PerRBPredictor, List[float]]:
    """Supervised training on simulator traces drawn across speed, altitude, CQI delay and report noise."""
    rng = np.random.default_rng(seed + 31337)
    torch.manual_seed(seed)
    xs, ys = [], []
    for i in range(episodes):
        c = replace(
            cfg,
            uav_speed_mps=float(rng.choice([5, 12, 20, 30])),
            cqi_delay_ttis=int(rng.choice([0, 1, 2, 2, 3, 4, 6])),
            cqi_est_error_std=float(rng.choice([0.0, 0.25, 0.45, 0.45, 0.75])),
            altitude_mean_m=float(rng.choice([60, 100, 140])),
        )
        ep = (simulator(c, i) if simulator is not LAWNChannelSimulator and getattr(simulator, "per_episode", False) else simulator(c)).generate(K=20, N=52, T=150, seed=seed + 20000 + i)
        for t in rng.choice(np.arange(HISTORY, 150), 30, replace=False):
            xs.append(features_at(ep, int(t)).reshape(-1, IN_DIM))
            ys.append(CQI_SE_TABLE[ep.cqi_true[t]].reshape(-1).astype(np.float32))
    X, Y = torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))
    net = PerRBPredictor(width)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    n, bs = len(X), 4096
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (n // bs))
    curve = []
    for _ in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(n // bs):
            j = perm[i * bs:(i + 1) * bs]
            m, s = net(X[j])
            err = m - Y[j]
            mse = (err ** 2).mean()
            nll = (torch.log(s) + 0.5 * (err.detach() / s) ** 2).mean()
            opt.zero_grad()
            (mse + 0.1 * nll).backward()
            opt.step()
            sched.step()
            tot += float(mse.detach())
        curve.append(tot / (n // bs))
    net.eval()
    return net, curve
