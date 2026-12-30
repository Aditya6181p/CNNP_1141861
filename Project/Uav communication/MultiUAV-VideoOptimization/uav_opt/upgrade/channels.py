"""Extra channel variants for robustness tests. The default C5 channel (channel_a2g.py) is not modified.

`fading="jakes"`   Doppler at its physical value, sum-of-sinusoids time correlation and a six-tap delay profile, so
                   fading is band-limited in time and correlated across neighbouring RBs. The C5 default instead uses a
                   first-order process with a scaled Doppler term.
`pathloss="umaav"` LoS probability, path loss and shadowing of 3GPP TR 36.777 UMa-AV for 22.5 m < h <= 100 m
                   (and LoS probability 1 above 100 m).
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from uav_opt.channel_a2g import ChannelEpisode, LAWNChannelSimulator
from uav_opt.tables import CQI_SINR_THRESHOLDS

TAPS, SINUSOIDS = 6, 16


class VariantChannel(LAWNChannelSimulator):
    def __init__(self, cfg, fading: str = "ar1", pathloss: str = "c5", delay_spread_ns: float = 300.0) -> None:
        super().__init__(cfg)
        self.fading, self.pathloss, self.delay_spread_ns = fading, pathloss, delay_spread_ns

    def generate(self, K=None, N=None, T=None, seed: int = 42, **kw) -> ChannelEpisode:
        ep = super().generate(K=K, N=N, T=T, seed=seed, **kw)
        if self.fading == "ar1" and self.pathloss == "c5":
            return ep
        cfg = self.cfg
        rng = np.random.default_rng(seed + 555_000)
        T, K, N = ep.cqi_true.shape
        d2, z = ep.distances_2d, ep.positions[:, :, 2]
        d3 = np.sqrt(d2 ** 2 + z ** 2)

        if self.pathloss == "umaav":
            h = np.clip(z, 22.5, 100.0)
            p1 = 4300.0 * np.log10(h) - 3800.0
            d1 = np.maximum(460.0 * np.log10(h) - 700.0, 18.0)
            p_los = np.where((d2 <= d1) | (z > 100.0), 1.0, d1 / d2 + np.exp(-d2 / p1) * (1.0 - d1 / d2))
            fc = cfg.carrier_freq_ghz
            los = 28.0 + 22.0 * np.log10(d3) + 20.0 * math.log10(fc)
            nlos = -17.5 + (46.0 - 7.0 * np.log10(h)) * np.log10(d3) + 20.0 * math.log10(40.0 * math.pi * fc / 3.0)
            u = self._ar1(rng, T, K, 0.995)
            is_los = _norm_cdf(u) < p_los
            pl = np.where(is_los, los, np.maximum(nlos, los))
            shadow = self._ar1(rng, T, K, 0.92) * np.where(is_los, 4.64 * np.exp(-0.0066 * h), 6.0)
            k_rice = np.where(is_los, 10 ** 0.9, 0.0)
        else:
            p_los, pl = ep.p_los, ep.pl_db
            shadow = self._ar1(rng, T, K, 0.92) * (p_los * 2.0 + (1.0 - p_los) * 4.0)
            k_rice = 2.5 * p_los

        fd = cfg.uav_speed_mps * cfg.carrier_freq_ghz * 1e9 / 3e8
        tt = np.arange(T) * cfg.tti_duration_ms * 1e-3
        if self.fading == "jakes":
            delays = np.linspace(0.0, 3.0, TAPS) * self.delay_spread_ns * 1e-9
            power = np.exp(-np.linspace(0.0, 3.0, TAPS))
            power /= power.sum()
            f_rb = np.arange(N) * cfg.rb_bandwidth_mhz * 1e6
            steer = np.exp(-2j * np.pi * delays[:, None] * f_rb[None, :]) * np.sqrt(power)[:, None]
            ang = rng.uniform(0, 2 * np.pi, (K, TAPS, SINUSOIDS))
            ph = rng.uniform(0, 2 * np.pi, (K, TAPS, SINUSOIDS))
            taps = np.empty((T, K, TAPS), complex)
            for k in range(K):
                taps[:, k] = np.exp(1j * (2 * np.pi * fd * np.cos(ang[k])[None] * tt[:, None, None] + ph[k][None])).sum(axis=2) / math.sqrt(SINUSOIDS)
            nl = taps @ steer
            direct = np.exp(1j * (2 * np.pi * fd * np.cos(rng.uniform(0, 2 * np.pi, K))[None] * tt[:, None] + rng.uniform(0, 2 * np.pi, K)[None]))[:, :, None]
        else:
            rho = float(np.clip(math.cos(2 * math.pi * fd * cfg.tti_duration_ms * 1e-3 * 0.25), 0.70, 0.96))
            g = (self._ar1(rng, T, K * N, rho) + 1j * self._ar1(rng, T, K * N, rho)).reshape(T, K, N) / math.sqrt(2)
            nl = 0.6 * g + 0.2 * np.roll(g, 1, axis=2) + 0.2 * np.roll(g, -1, axis=2)
            direct = 1.0
        kr = k_rice[:, :, None]
        gain = np.abs(np.sqrt(kr / (kr + 1)) * direct + np.sqrt(1 / (kr + 1)) * nl) ** 2
        p_rb = cfg.tx_power_dbm - (10 * math.log10(max(cfg.power_ref_rbs, 1.0)) if cfg.uplink_power_cap else 4.0)
        noise = -174.0 + 10 * math.log10(cfg.rb_bandwidth_mhz * 1e6) + cfg.noise_figure_db
        sinr = p_rb - pl[:, :, None] - shadow[:, :, None] + 10 * np.log10(np.maximum(gain, 1e-4)) - noise
        true = np.clip(1 + np.searchsorted(CQI_SINR_THRESHOLDS, sinr, side="right"), 1, 15).astype(int)
        src = np.maximum(np.arange(T) - ep.cqi_delay, 0)
        err = np.rint(rng.normal(0.0, cfg.cqi_est_error_std, true.shape)).astype(int) if cfg.cqi_est_error_std > 0 else 0
        return replace(ep, cqi_true=true, cqi_obs=np.clip(true[src] + err, 1, 15), sinr_db=sinr.mean(axis=2), pl_db=pl, p_los=p_los)

    @staticmethod
    def _ar1(rng, T: int, n: int, rho: float) -> np.ndarray:
        x = rng.normal(size=(T, n))
        for t in range(1, T):
            x[t] = rho * x[t - 1] + math.sqrt(1 - rho ** 2) * x[t]
        return x


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))
