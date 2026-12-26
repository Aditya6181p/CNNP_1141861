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

HISTORY, NEIGH = 8, 2
IN_DIM = HISTORY * (2 * NEIGH + 1) + HISTORY + 3
SE_MAX = float(CQI_SE_TABLE[-1])


def features_at(ep: ChannelEpisode, t: int) -> np.ndarray:
    """(K, N, IN_DIM) features from reports received up to TTI t only."""
    K, N = ep.cqi_obs.shape[1:]
    X = np.empty((K, N, IN_DIM), dtype=np.float32)
    j = 0
    for h in range(HISTORY):
        se = CQI_SE_TABLE[ep.cqi_obs[max(t - h, 0)]]
        pad = np.concatenate([se[:, :1]] * NEIGH + [se] + [se[:, -1:]] * NEIGH, axis=1)
        for l in range(2 * NEIGH + 1):
            X[:, :, j] = pad[:, l:l + N]
            j += 1
    for h in range(HISTORY):
        X[:, :, j] = ep.cqi_obs[max(t - h, 0)].mean(axis=1)[:, None] / 5.0
        j += 1
    X[:, :, j] = ep.cqi_obs[t].std(axis=1)[:, None] / 3.0
    X[:, :, j + 1] = ep.distances_2d[t][:, None] / 1600.0
    X[:, :, j + 2] = ep.cqi_delay / 6.0
    return X


class PerRBPredictor(nn.Module):
    """Residual MLP: last report + correction, and a predictive standard deviation."""

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(IN_DIM, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 2))
        self._np = None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.net(x)
        return x[..., NEIGH] + z[..., 0], nn.functional.softplus(z[..., 1]) + 0.02

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """NumPy inference, used online inside the TTI loop."""
        if self._np is None:
            self._np = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in self.net if isinstance(m, nn.Linear)]
        h = X.reshape(-1, IN_DIM)
        for i, (w, b) in enumerate(self._np):
            h = h @ w + b
            if i < 2:
                np.maximum(h, 0.0, out=h)
        h = h.reshape(*X.shape[:-1], 2)
        mu = np.clip(X[..., NEIGH] + h[..., 0], 0.05, SE_MAX)
        return mu.astype(float), (np.logaddexp(0.0, h[..., 1]) + 0.02).astype(float)

    def predict_episode(self, ep: ChannelEpisode) -> Tuple[np.ndarray, np.ndarray]:
        out = [self.predict(features_at(ep, t)) for t in range(ep.cqi_obs.shape[0])]
        return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def train_per_rb_predictor(cfg: SimConfig, seed: int = 42, episodes: int = 48, epochs: int = 14) -> Tuple[PerRBPredictor, List[float]]:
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
        ep = LAWNChannelSimulator(c).generate(K=20, N=52, T=150, seed=seed + 20000 + i)
        for t in rng.choice(np.arange(HISTORY, 150), 30, replace=False):
            xs.append(features_at(ep, int(t)).reshape(-1, IN_DIM))
            ys.append(CQI_SE_TABLE[ep.cqi_true[t]].reshape(-1).astype(np.float32))
    X, Y = torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))
    net = PerRBPredictor()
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
