"""Metrics. Quality follows Eq. (16)-(18) of the base paper; the playback buffer answers issue 6."""
import math

import numpy as np
from numba import njit

from settings import BETA, LEVELS, STEP, T0, THETA

WARM = 20      # TTIs skipped at the start
SEGMENT = 500  # TTIs per encoder decision (0.5 s)


def quality(R, theta=None, beta=None):
    """Per-TTI, per-UAV video quality from the delivered bitrate (T, K)."""
    T, K = R.shape
    theta = np.full(K, THETA) if theta is None else theta
    beta = np.full(K, BETA) if beta is None else beta
    c = np.vstack([np.zeros((1, K)), np.cumsum(R, axis=0)])
    i = np.arange(T)
    lo = np.maximum(0, i - T0 + 1)
    avg = (c[i + 1] - c[lo]) / (i + 1 - lo)[:, None]
    return np.where(avg > 1e-9, np.maximum(theta * np.log10(beta * np.maximum(avg, 1e-9)), 0.0), 0.0)


@njit(cache=True)
def playback(R, startup, headroom, step, levels, settle=1000):
    """Live video with a playback buffer.

    Encoder: every 0.5 s it picks the highest ladder rate below `headroom` x the throughput of the last 0.5 s and writes video into the
    UAV's send queue. Link: the scheduler's delivered bits drain that queue. Player: starts `startup` TTIs behind live and shows every TTI of video once it has arrived; if the
    next piece is missing, the picture freezes (stall) until it arrives. Returns per UAV: stall share, mean and largest delay, encoded rate."""
    T, K = R.shape
    stall, delay, worst, coded = np.zeros(K), np.zeros(K), np.zeros(K), np.zeros(K)
    made = np.empty(T + 1)
    for k in range(K):
        rate = step
        made[0] = 0.0
        got = 0.0
        n_play = 0        # TTIs of video already shown
        n_stall = n_wait = n_code = 0
        lag = 0.0
        thr = 0.0
        for t in range(T):
            if t > 0 and t % SEGMENT_ == 0:
                lv = int(headroom * thr / SEGMENT_ / step + 1e-9)
                backlog = made[t] - got
                target = headroom * thr / SEGMENT_ - backlog / SEGMENT_   # drain what is queued within one segment
                lv = min(max(int(target / step + 1e-9), 1), levels)
                rate = lv * step
                thr = 0.0
            made[t + 1] = made[t] + rate
            thr += R[t, k]
            got = min(got + R[t, k], made[t + 1])
            if t >= settle:
                coded[k] += rate
                n_code += 1
            if t >= startup:
                shown = got >= made[n_play + 1] - 1e-9
                n_play += shown
                if t >= settle:  # the first second (encoder start-up) is not counted
                    n_wait += 1
                    n_stall += not shown
                    d = t + 1 - n_play
                    lag += d
                    worst[k] = max(worst[k], d)
        stall[k] = n_stall / max(n_wait, 1)
        delay[k] = lag / max(n_wait, 1)
        coded[k] /= max(n_code, 1)
    return stall, delay, worst, coded


SEGMENT_ = 500


def summary(R, X=None, B=None, theta=None, beta=None, mission=None, startup=200, view=None):
    """All numbers reported for one run."""
    T, K = R.shape
    q = quality(R, theta, beta)[WARM:]
    m = np.ones(K) if mission is None else mission
    per = q.mean(axis=0)
    out = dict(
        quality=q.sum(axis=1).mean(),
        weighted=float((q * m).sum(axis=1).mean() / m.mean()),
        quality_sd=q.sum(axis=1).std(),
        worst_uav=per.min(),
        jain=float(per.sum() ** 2 / (K * (per ** 2).sum() + 1e-12)),
        bitrate=R[WARM:].sum(axis=1).mean(),
        gap=100.0 * (R[WARM:] <= 0).mean(),
    )
    if B is not None and X is not None:
        used = X[WARM:] > 0
        out["bler"] = 100.0 * float(B[WARM:][used].mean())
    if T >= 2000:
        s, d, w, c = playback(R, startup, 0.85, STEP, LEVELS)
        out.update(stall=100.0 * s.mean(), stall_worst=100.0 * s.max(), delay=d.mean(), delay_worst=w.max(), encoded=c.sum())
        if view is not None:  # perceptual quality of the video that is actually shown; frozen time counts as 0
            from step2_video import vmaf
            out["vmaf"] = float((vmaf(c, view) * (1.0 - s)).mean())
    return out
