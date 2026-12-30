"""Uplink channels.

`tr36777`     main channel: 3GPP TR 36.777 UMa-AV (LoS probability, path loss, shadowing), Rician/Rayleigh fading with the Doppler of
              the real UAV speed, open-loop uplink power control, other-cell interference and periodic sounding (SRS).
`base_paper`  the error-free CQI random walk of the base paper (Eq. 2), only used to reproduce its figures.

Both return an Episode with the same fields, so that both schedulers can run on both channels.
"""
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from settings import World

C0 = 299_792_458.0
THR = np.arange(-6.0, 20.1, 2.0)  # SINR (dB) at which the CQI index steps from 1 to 15


@dataclass
class Episode:
    true: np.ndarray      # (T, K, N) CQI index at transmission time
    seen: np.ndarray      # (T, K, N) CQI index the base station knows when it schedules TTI t
    age: np.ndarray       # (T, K)    age of that knowledge in TTIs
    pref: np.ndarray      # (T, K)    RBs that a UAV can serve at full power density
    dist: np.ndarray      # (T, K)    horizontal distance in m
    pos: np.ndarray       # (T, K, 2) for the simulation view
    los: np.ndarray       # (K,)      line of sight for most of the episode
    period: int
    doppler_hz: float
    sinr: np.ndarray = None  # (T, K, N) dB, kept only on request


@njit(cache=True, fastmath=True)
def _scatter(fd_w, ang, ph, steer_re, steer_im, amp, T, N):
    """Sum of sinusoids per tap (Jakes spectrum), then the delay profile across RBs. Unit mean power."""
    L, S = ang.shape
    re = np.zeros((T, N), np.float32)
    im = np.zeros((T, N), np.float32)
    for t in range(T):
        for l in range(L):
            a = b = 0.0
            for s in range(S):
                x = fd_w * math.cos(ang[l, s]) * t + ph[l, s]
                a += math.cos(x)
                b += math.sin(x)
            a *= amp[l]
            b *= amp[l]
            for n in range(N):
                re[t, n] += a * steer_re[l, n] - b * steer_im[l, n]
                im[t, n] += a * steer_im[l, n] + b * steer_re[l, n]
    return re, im


def _ar1(rng, T, shape, rho):
    x = rng.normal(size=(T, *shape)).astype(np.float32)
    _filter(x.reshape(T, -1), rho)
    return x


@njit(cache=True)
def _filter(x, rho):
    s = math.sqrt(1.0 - rho * rho)
    for t in range(1, x.shape[0]):
        for i in range(x.shape[1]):
            x[t, i] = rho * x[t - 1, i] + s * x[t, i]


def _smooth(x, width):
    """Moving average over `width` TTIs with the edge values repeated."""
    if width < 2:
        return x
    a = width // 2
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), np.repeat(x[:1], a, 0), x, np.repeat(x[-1:], width - a, 0)]), axis=0)
    return ((c[width:] - c[:-width]) / width)[:len(x)]


def los_probability(d2, h):
    """TR 36.777 Table B-1, UMa-AV, 22.5 m < h <= 100 m; 1 above 100 m."""
    p1 = 4300.0 * np.log10(h) - 3800.0
    d1 = np.maximum(460.0 * np.log10(h) - 700.0, 18.0)
    p = np.where(d2 <= d1, 1.0, d1 / d2 + np.exp(-d2 / p1) * (1.0 - d1 / d2))
    return np.where(h > 100.0, 1.0, p)


def path_loss(d3, h, fc, los):
    """TR 36.777 Table B-2, UMa-AV."""
    pl = 28.0 + 22.0 * np.log10(d3) + 20.0 * math.log10(fc)
    nl = -17.5 + (46.0 - 7.0 * np.log10(np.minimum(h, 100.0))) * np.log10(d3) + 20.0 * math.log10(40.0 * math.pi * fc / 3.0)
    return np.where(los, pl, np.maximum(nl, pl))


def bs_gain(elev):
    """Column of 8 elements, 10 degrees electrical downtilt, TR 38.901 element pattern (8 dBi). UAVs are seen by its side lobes."""
    deg = np.degrees(elev)
    element = 8.0 - np.minimum(12.0 * (deg / 65.0) ** 2, 30.0)
    psi = math.pi * (np.sin(elev) + math.sin(math.radians(10.0)))
    af = np.sin(4.0 * psi) ** 2 / np.maximum(8.0 * np.sin(psi / 2.0) ** 2, 1e-9)
    return element + 10.0 * np.log10(np.maximum(af, 1e-3))


def tr36777(w: World, T: int, seed: int, keep_sinr: bool = False) -> Episode:
    rng = np.random.default_rng(seed)
    K, N = w.K, w.N
    # 1. geometry: straight flight at the real speed, turned back at the cell border
    r = np.sqrt(rng.uniform(w.r_min ** 2, w.r_max ** 2, K)) if not w.rings else np.array([400.0, 800.0, 1200.0, 1600.0])[np.arange(K) * 4 // K]
    phi, head = rng.uniform(0, 2 * np.pi, (2, K))
    t = np.arange(T)[:, None] * 1e-3
    p0 = np.stack([r * np.cos(phi), r * np.sin(phi)], 1)
    v = w.speed * np.stack([np.cos(head), np.sin(head)], 1)
    out = np.hypot(*(p0 + v * T * 1e-3).T) > w.r_max + 50.0
    v[out] *= -1.0
    pos = p0[None] + v[None] * t[..., None]
    h = w.height + rng.uniform(-15.0, 15.0, K)
    d2 = np.hypot(pos[..., 0], pos[..., 1])
    d3 = np.hypot(d2, h - 25.0)
    # 2. large scale: LoS state and shadowing decorrelate over about 50 m of flight, not over one TTI
    rho = math.exp(-max(w.speed, 0.1) * 1e-3 / 50.0)
    #    The LoS variable is drawn every 10 m of flight and interpolated, so a building edge is crossed once and not many times per
    #    second; the loss changes over about 1 m of flight.
    knots = max(int(w.speed * T * 1e-3 / 10.0) + 2, 2)
    grid = _ar1(rng, knots, (K,), math.exp(-10.0 / 50.0))
    x = np.minimum(w.speed * t[:, 0] / 10.0, knots - 1.001)
    i = x.astype(int)
    u = grid[i] * (1 - (x - i))[:, None] + grid[i + 1] * (x - i)[:, None]
    los = 0.5 * (1.0 + _erf(u / math.sqrt(2.0))) < los_probability(d2, h)
    width = int(np.clip(1.0 / max(w.speed, 0.1) * 1e3, 1, T))
    mix = _smooth(los.astype(float), width)
    pl = mix * path_loss(d3, h, w.fc_ghz, True) + (1 - mix) * path_loss(d3, h, w.fc_ghz, False) + _ar1(rng, T, (K,), rho) * np.where(los, 4.64 * np.exp(-0.0066 * h), 6.0)
    pl = pl - bs_gain(np.arctan2(h - 25.0, d2))
    # 3. uplink power control: power density per RB, and how many RBs it can be kept for
    #    (follows the measured path loss with 20 ms delay)
    psd = np.minimum(w.p0_dbm + w.pl_alpha * pl[np.maximum(np.arange(T) - 20, 0)], w.p_max_dbm)
    pref = np.maximum(10.0 ** ((w.p_max_dbm - psd) / 10.0), 1.0)
    # 4. small-scale fading: K factor 15 dB with line of sight (TR 36.777 B.1.3), Rayleigh without; Doppler of the same speed
    fd = w.speed * w.fc_ghz * 1e9 / C0
    f_rb = np.arange(N) * 180e3
    gain = np.empty((T, K, N), np.float32)
    for k in range(K):
        ds = 93e-9 if los[:, k].mean() > 0.5 else 400e-9  # median delay spreads of TR 38.901 UMa at 3.5 GHz
        tau = np.linspace(0.0, 4.0, 10) * ds
        amp = np.exp(-tau / ds)
        amp = np.sqrt(amp / amp.sum() / 16.0)
        x = 2 * np.pi * np.outer(tau, f_rb)
        re, im = _scatter(2 * np.pi * fd * 1e-3, rng.uniform(0, 2 * np.pi, (10, 16)), rng.uniform(0, 2 * np.pi, (10, 16)), np.cos(x).astype(np.float32), -np.sin(x).astype(np.float32), amp, T, N)
        kr = (10 ** 1.5 * mix[:, k] ** 4)[:, None]  # the direct path fades out while the UAV passes a building edge
        a = 2 * np.pi * fd * 1e-3 * math.cos(rng.uniform(0, 2 * np.pi)) * np.arange(T)[:, None] + rng.uniform(0, 2 * np.pi)
        s, d = np.sqrt(1.0 / (kr + 1.0)), np.sqrt(kr / (kr + 1.0))
        gain[:, k] = (s * re + d * np.cos(a)) ** 2 + (s * im + d * np.sin(a)) ** 2
    # 5. interference from other cells: the same for all UAVs on one RB, changes with the neighbours' scheduling (about 10 TTIs)
    iot = w.iot_db + w.iot_std * _ar1(rng, T, (max(1, math.ceil(N / 4)),), 0.9)[:, np.arange(N) // 4]
    noise = -174.0 + 10 * math.log10(180e3) + w.noise_figure
    sinr = (psd - pl)[:, :, None] + 10 * np.log10(np.maximum(gain, 1e-5)) - (noise + iot)[:, None, :]
    # 6. what the base station knows: the last sounding that is at least srs_delay old, with estimation error
    err = rng.normal(size=(T, K, N)) * np.sqrt(0.25 + 3.14 / np.maximum(10 ** (sinr / 10), 0.1))
    off = rng.integers(0, w.srs_period, K)
    tt = np.arange(T)[:, None]
    src = tt - w.srs_delay
    src = np.maximum(src - (src - off) % w.srs_period, 0)
    kk = np.arange(K)[None]
    seen = (sinr + err)[src, kk]
    return Episode(_cqi(sinr), _cqi(seen), (tt - src).astype(np.int16), pref, d2, pos, los.mean(axis=0) > 0.5, w.srs_period, fd, sinr.astype(np.float32) if keep_sinr else None)


def _cqi(sinr):
    return np.clip(np.floor((sinr + 6.0) / 2.0).astype(np.int16) + 2, 1, 15).astype(np.int8)


def _erf(x):
    from scipy.special import erf
    return erf(x)


# ---------------------------------------------------------------------------------------------------------------------
# Base-paper channel. The step probabilities, the CQI ceiling per ring and the start value are not given in the paper;
# step3_base_paper.py calibrates them on the published curves of the three non-learning schedulers.
# ---------------------------------------------------------------------------------------------------------------------
PAPER = dict(qmax=(15, 11, 8, 5), p_rb=0.25, p_all=0.20)


@njit(cache=True)
def _walk(q, du, dc, qmax, p_rb, p_all):
    T, K, N = q.shape
    for t in range(1, T):
        for k in range(K):
            c = dc[t, k]
            a = -1 if c < p_all else (1 if c > 1 - p_all else 0)
            for n in range(N):
                b = du[t, k, n]
                v = q[t - 1, k, n] + a + (-1 if b < p_rb else (1 if b > 1 - p_rb else 0))
                q[t, k, n] = min(max(v, 1), qmax[k])


def base_paper(K: int, N: int, T: int, seed: int, qmax=None, p_rb=None, p_all=None) -> Episode:
    rng = np.random.default_rng(seed)
    ring = np.arange(K) * 4 // K
    top = np.asarray(qmax or PAPER["qmax"])[ring]
    q = np.empty((T, K, N), np.int8)
    q[0] = rng.integers(1, top[:, None] + 1, (K, N))
    _walk(q, rng.random((T, K, N), np.float32), rng.random((T, K), np.float32), top, PAPER["p_rb"] if p_rb is None else p_rb, PAPER["p_all"] if p_all is None else p_all)
    d = np.array([400.0, 800.0, 1200.0, 1600.0])[ring]
    ang = 2 * np.pi * np.arange(K) / K
    pos = np.broadcast_to(np.stack([d * np.cos(ang), d * np.sin(ang)], 1), (T, K, 2))
    return Episode(q, q, np.zeros((T, K), np.int16), np.full((T, K), 1e9), np.broadcast_to(d, (T, K)), pos, np.ones(K, bool), 1, 0.0)
