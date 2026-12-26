"""C1 allocation stage: priced per-UAV alpha-fair RB assignment that seeds the unmodified C3 repair.

The base paper turns one exponent alpha into a per-RB argmax. With the C3 share cap and repair behind it, that
argmax hardly depends on alpha any more, which is why the earlier per-UAV alpha gave no gain. Here each UAV's
exponent, outage price and risk level enter the utility of the *delivered ladder rate*, evaluated with the same
EESM + OLLA + MCS + ladder chain the link layer (C5) will apply, so the learned priorities change the allocation.
"""

from __future__ import annotations

import math

import numpy as np

from uav_opt.tables import MCS_SE_TABLE

try:
    from numba import njit
except ImportError:  # the code also runs (slowly) without numba
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

MCS = np.ascontiguousarray(MCS_SE_TABLE)
LN10 = math.log(10.0)
FAIL_LOSS = 0.55  # mean block error rate once the selected MCS exceeds the true capacity (logistic model in link.py)


@njit(cache=True, fastmath=True)
def build_tables(ctx, n_max):
    """Per-UAV lookup tables: MCS switching points on the mean EESM exponential, and the alpha-fair gain of each ladder level."""
    olla, w, prev, alpha, price, ref, harq_value, reliability, step, smax, mcs, eesm_beta, pref, rb_bw = ctx
    K = len(w)
    thr = np.empty((K, 28))
    gain = np.zeros((K, smax + 1))
    for k in range(K):
        for i in range(28):
            thr[k, i] = math.exp(-(2.0 ** (mcs[i] - 1e-9) - 1.0) / (olla[k] * eesm_beta))
        a = prev[k]
        e = 1.0 - alpha[k]
        for lv in range(1, smax + 1):
            x = (a + lv * step) / a
            g = math.log(x) if abs(e) < 1e-3 else (a / ref) ** e * (x ** e - 1.0) / e
            gain[k, lv] = w[k] * g / LN10
    level = np.zeros((n_max + 1, 28), np.int64)
    for n in range(1, n_max + 1):
        for i in range(28):
            level[n, i] = min(int(math.floor((mcs[i] * n * rb_bw + 1e-9) / step)), smax)
    return thr, gain, level


@njit(cache=True, fastmath=True)
def uav_utility(k, n, exp_sum, cap_sum, var_sum, thr, gain, level, mcs, price, harq_value, reliability, pref):
    """Expected utility of giving UAV k `n` RBs: P(success) * alpha-fair gain + P(success) * outage price."""
    if n == 0:
        return 0.0
    x = exp_sum / n
    if x > thr[k, 0]:
        return 0.0
    lo = 0
    hi = 27
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if x <= thr[k, mid]:
            lo = mid
        else:
            hi = mid - 1
    lv = level[n, lo]
    if lv <= 0:
        return 0.0
    ps = 1.0
    if reliability:
        cap = cap_sum
        if n > pref:  # uplink power is shared once more than pref RBs are used
            cap = n * math.log2(1.0 + pref / n * (2.0 ** (cap_sum / n) - 1.0))
        z = (cap - mcs[lo] * n) / (math.sqrt(var_sum * (1.0 + 0.25 * (n - 1))) + 1e-6)
        ps = 1.0 - FAIL_LOSS / (1.0 + math.exp(1.702 * z))  # logistic approximation of the Gaussian tail
    return (ps + harq_value * (1.0 - ps)) * gain[k, lv] + ps * price[k]


@njit(cache=True, fastmath=True)
def allocate(se, mu, sigma, max_rb, sweeps, ctx):
    """Greedy utility-per-RB bundles, then `sweeps` passes of single-RB moves and swaps. Returns owner (N,), -1 = idle."""
    K, N = se.shape
    eesm_beta = ctx[11]
    thr, gain, level = build_tables(ctx, max_rb)
    price, harq_value, reliability, mcs, pref = ctx[4], ctx[6], ctx[7], ctx[10], ctx[12]
    ex = np.exp(-(2.0 ** se - 1.0) / eesm_beta)
    va = sigma * sigma
    owner = -np.ones(N, np.int64)
    S = np.zeros(K); M = np.zeros(K); V = np.zeros(K); Q = np.zeros(K)
    C = np.zeros(K, np.int64)
    order = np.empty((K, N), np.int64)
    for k in range(K):
        order[k] = np.argsort(-se[k])
    dens = np.zeros(K)
    size = np.zeros(K, np.int64)
    dirty = np.ones(K, np.bool_)
    reach = np.zeros(K, np.int64)
    taken = np.empty(N, np.int64)
    left = N
    while left > 0:
        for k in range(K):
            if not dirty[k]:
                continue
            dirty[k] = False
            dens[k] = 0.0
            s = S[k]; a = M[k]; v = V[k]; m = 0
            for j in range(N):
                n = order[k, j]
                if owner[n] >= 0:
                    continue
                if C[k] + m >= max_rb or m >= 6:
                    break
                s += ex[k, n]; a += mu[k, n]; v += va[k, n]; m += 1
                reach[k] = j
                d = (uav_utility(k, C[k] + m, s, a, v, thr, gain, level, mcs, price, harq_value, reliability, pref) - Q[k]) / m
                if d > dens[k] + 1e-12:
                    dens[k] = d; size[k] = m
        k = np.argmax(dens)
        if dens[k] <= 1e-9:
            break
        m = 0
        for j in range(N):
            n = order[k, j]
            if owner[n] >= 0:
                continue
            owner[n] = k
            taken[m] = n
            S[k] += ex[k, n]; M[k] += mu[k, n]; V[k] += va[k, n]; C[k] += 1
            m += 1; left -= 1
            if m == size[k]:
                break
        Q[k] = uav_utility(k, C[k], S[k], M[k], V[k], thr, gain, level, mcs, price, harq_value, reliability, pref)
        dirty[k] = True
        for q in range(K):  # only UAVs that had looked at one of the taken RBs need a new bundle
            for i in range(m):
                if se[q, taken[i]] >= se[q, order[q, reach[q]]]:
                    dirty[q] = True
                    break

    for _ in range(sweeps):
        improved = False
        for n in range(N):
            a = owner[n]
            best = 1e-7; b_win = -1; n_win = -1; loss = 0.0
            if a >= 0:
                loss = uav_utility(a, C[a] - 1, S[a] - ex[a, n], M[a] - mu[a, n], V[a] - va[a, n], thr, gain, level, mcs, price, harq_value, reliability, pref) - Q[a]
            for b in range(K):
                if b == a or C[b] >= max_rb:
                    continue
                d = loss + uav_utility(b, C[b] + 1, S[b] + ex[b, n], M[b] + mu[b, n], V[b] + va[b, n], thr, gain, level, mcs, price, harq_value, reliability, pref) - Q[b]
                if d > best:
                    best = d; b_win = b; n_win = -1
            for n2 in range(N):
                b = owner[n2]
                if b == a or b < 0:
                    continue
                if ex[b, n] > ex[b, n2] and (a < 0 or ex[a, n2] > ex[a, n]):
                    continue
                d = 0.0
                if a >= 0:
                    d = uav_utility(a, C[a], S[a] - ex[a, n] + ex[a, n2], M[a] - mu[a, n] + mu[a, n2], V[a] - va[a, n] + va[a, n2], thr, gain, level, mcs, price, harq_value, reliability, pref) - Q[a]
                d += uav_utility(b, C[b], S[b] - ex[b, n2] + ex[b, n], M[b] - mu[b, n2] + mu[b, n], V[b] - va[b, n2] + va[b, n], thr, gain, level, mcs, price, harq_value, reliability, pref) - Q[b]
                if d > best:
                    best = d; b_win = b; n_win = n2
            if b_win < 0:
                continue
            improved = True
            b = b_win
            if a >= 0:
                S[a] -= ex[a, n]; M[a] -= mu[a, n]; V[a] -= va[a, n]; C[a] -= 1
            S[b] += ex[b, n]; M[b] += mu[b, n]; V[b] += va[b, n]; C[b] += 1
            owner[n] = b
            if n_win >= 0:
                S[b] -= ex[b, n_win]; M[b] -= mu[b, n_win]; V[b] -= va[b, n_win]; C[b] -= 1
                owner[n_win] = a
                if a >= 0:
                    S[a] += ex[a, n_win]; M[a] += mu[a, n_win]; V[a] += va[a, n_win]; C[a] += 1
            if a >= 0:
                Q[a] = uav_utility(a, C[a], S[a], M[a], V[a], thr, gain, level, mcs, price, harq_value, reliability, pref)
            Q[b] = uav_utility(b, C[b], S[b], M[b], V[b], thr, gain, level, mcs, price, harq_value, reliability, pref)
        if not improved:
            break
    return owner
