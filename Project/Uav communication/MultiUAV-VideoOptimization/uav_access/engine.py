"""All compiled code. Kept in ONE file on purpose: numba does not notice changes in functions imported from other files.

Order of the file
  A. link model shared by both schedulers (MCS, block errors, HARQ, outer-loop link adaptation)
  B. base paper: weighted RB rule (Eq. 20, 30), MCS and bitrate choice (Eq. 31, 33), DQN (Eq. 22-27, Algorithm 1)
  C. upgraded model: forecast network, success probability, joint RB / bitrate / MCS allocation
  D. simulation loops
"""
import math

import numpy as np
from numba import njit

SE = np.array([0.0, 0.1523, 0.3770, 0.8770, 1.4766, 1.9141, 2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547, 6.2266, 6.9141, 7.4063])  # TS 38.214 5.2.2.1-3
MCS = np.array([0.2344, 0.3066, 0.3770, 0.4902, 0.6016, 0.7402, 0.8770, 1.0273, 1.1758, 1.3262, 1.3281, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063, 2.5703, 2.7305, 3.0293,
                3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152, 5.3320, 5.5547])  # TS 38.214 6.1.4.1-1
B0 = 0.18        # MHz per RB
EESM = 1.5       # effective-SINR parameter
RTT, MAXTX, CHASE = 4, 3, 0.5   # HARQ: round trip in TTIs, retransmissions, error reduction per retransmission
WIN = 10         # quality window T0
QMAX = 24
TRY = 4          # swap partners tested exactly per RB
LN10 = math.log(10.0)


# ------------------------------------------------------------------------------------------------------------ A. link
@njit(cache=True)
def link(owner, plan, q_true, first, unit, pref, off, step, levels, ideal):
    """Send one TTI. Returns per UAV: RBs, MCS rate, ladder rate, block error probability."""
    K = len(pref)
    U = len(owner)
    cnt = np.zeros(K, np.int64)
    acc = np.zeros(K)
    for u in range(U):
        k = owner[u]
        if k >= 0:
            cnt[k] += unit
            acc[k] += plan[k, u] if ideal else math.exp(-max(2.0 ** plan[k, u] - 1.0, 0.0) / EESM)
    cap = np.zeros(K)
    for u in range(U):
        k = owner[u]
        if k >= 0:
            for n in range((first + u) * unit, (first + u + 1) * unit):
                s = SE[q_true[k, n]]
                if cnt[k] > pref[k]:
                    s = math.log2(1.0 + max(2.0 ** s - 1.0, 0.0) * pref[k] / cnt[k])
                cap[k] += s * B0
    rate, video, bler = np.zeros(K), np.zeros(K), np.zeros(K)
    for k in range(K):
        if cnt[k] == 0:
            continue
        x = acc[k] / (cnt[k] / unit)
        if ideal:       # base-paper channel: error-free, MCS below the mean spectral efficiency (Eq. 13, 31)
            se = x
        else:
            g = max(-EESM * math.log(min(max(x, 1e-12), 1.0)), 0.0)
            se = math.log2(1.0 + g * 10.0 ** (0.1 * off[k]))
        i = -1
        while i < 27 and MCS[i + 1] <= se + 1e-9:
            i += 1
        if i < 0:
            continue
        rate[k] = MCS[i] * cnt[k] * B0
        lv = min(int(math.floor((rate[k] + 1e-9) / step)), levels)
        video[k] = lv * step
        if not ideal:
            over = max(rate[k] - cap[k], 0.0) / max(cap[k], 0.05)
            if over > 1e-6:
                bler[k] = 1.0 / (1.0 + math.exp(-4.5 * (over - 0.15)))
    return cnt, rate, video, bler


@njit(cache=True)
def harq(t, video, bler, cnt, q, qn, R_t, u0, u1, off, target):
    """First transmissions and due retransmissions. q[k, i] = due TTI, transmissions so far, rate, bler, RBs."""
    K = len(video)
    for k in range(K):
        j = 0
        for i in range(qn[k]):
            e = q[k, i].copy()
            if e[0] == t:
                if u1[k] >= e[3] * CHASE ** e[1]:
                    R_t[k] += e[2]
                    continue
                if e[1] >= MAXTX:
                    continue
                e[0] = t + RTT
                e[1] += 1
            q[k, j] = e
            j += 1
        qn[k] = j
        if cnt[k] > 0 and target > 0:  # outer-loop link adaptation of the base station (10 % target)
            off[k] = min(max(off[k] + (-0.1 * (1 - target) / target if u0[k] < bler[k] else 0.1), -4.0), 3.0)
        if video[k] > 0:
            if u0[k] >= bler[k]:
                R_t[k] += video[k]
            elif j < QMAX:
                q[k, j, 0] = t + RTT
                q[k, j, 1] = 1
                q[k, j, 2] = video[k]
                q[k, j, 3] = bler[k]
                q[k, j, 4] = cnt[k]
                qn[k] = j + 1


@njit(cache=True)
def due_rbs(t, q, qn):
    s = 0
    for k in range(len(qn)):
        for i in range(qn[k]):
            if q[k, i, 0] == t:
                s += int(q[k, i, 4])
    return s


# ------------------------------------------------------------------------------------------------------ B. base paper
@njit(cache=True)
def base_rule(q_seen, first, unit, avg, alpha, floor):
    """Eq. (20) and (30): RB n goes to the UAV with the largest avg^-alpha * spectral efficiency."""
    K, N = q_seen.shape
    U = N // unit - first
    owner = np.empty(U, np.int64)
    plan = np.empty((K, U))
    w = np.empty(K)
    for k in range(K):
        w[k] = max(avg[k], floor) ** (-alpha)
        for u in range(U):
            s = 0.0
            for n in range((first + u) * unit, (first + u + 1) * unit):
                s += SE[q_seen[k, n]]
            plan[k, u] = s / unit
    for u in range(U):
        best = -1.0
        for k in range(K):
            v = w[k] * plan[k, u]
            if v > best:
                best = v
                owner[u] = k
    return owner, plan


@njit(cache=True, fastmath=True)
def dqn_forward(net, s):
    """Two hidden layers of 256 ReLU units (Table II, Section V-D). net = (W1, b1, W2, b2, W3, b3), float32."""
    a = np.dot(s, net[0]) + net[1]
    a = np.maximum(a, np.float32(0))
    b = np.dot(a, net[2]) + net[3]
    b = np.maximum(b, np.float32(0))
    return np.dot(b, net[4]) + net[5]


@njit(cache=True, fastmath=True)
def dqn_update(net, target, mom, var, S, A, Rw, S2, lr, gamma, i):
    """One Adam step on the loss of Eq. (26) with a target network."""
    n = len(A)
    h1 = np.dot(S, net[0]) + net[1]
    a1 = np.maximum(h1, np.float32(0))
    h2 = np.dot(a1, net[2]) + net[3]
    a2 = np.maximum(h2, np.float32(0))
    Q = np.dot(a2, net[4]) + net[5]
    Q2 = dqn_forward(target, S2)
    g3 = np.zeros_like(Q)
    loss = 0.0
    for j in range(n):
        d = Q[j, A[j]] - (Rw[j] + gamma * Q2[j].max())
        loss += d * d / n
        g3[j, A[j]] = min(max(d, -1.0), 1.0) / n
    g2 = np.dot(g3, net[4].T) * (h2 > 0)
    g1 = np.dot(g2.astype(np.float32), net[2].T) * (h1 > 0)
    grads = (np.dot(S.T, g1.astype(np.float32)), _sum0(g1), np.dot(a1.T, g2.astype(np.float32)), _sum0(g2), np.dot(a2.T, g3), _sum0(g3))
    c1 = 1.0 / (1.0 - 0.9 ** i)
    c2 = 1.0 / (1.0 - 0.999 ** i)
    for p in (0, 2, 4):
        _adam(net[p].ravel(), mom[p].ravel(), var[p].ravel(), grads_at(grads, p).ravel(), lr, c1, c2)
    for p in (1, 3, 5):
        _adam(net[p].ravel(), mom[p].ravel(), var[p].ravel(), grads_at(grads, p).ravel(), lr, c1, c2)
    return loss


@njit(cache=True)
def grads_at(g, p):
    if p == 0:
        return g[0].astype(np.float32)
    if p == 1:
        return g[1].astype(np.float32).reshape(1, -1)
    if p == 2:
        return g[2].astype(np.float32)
    if p == 3:
        return g[3].astype(np.float32).reshape(1, -1)
    if p == 4:
        return g[4].astype(np.float32)
    return g[5].astype(np.float32).reshape(1, -1)


@njit(cache=True, fastmath=True)
def _sum0(x):
    out = np.zeros(x.shape[1], np.float32)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            out[j] += x[i, j]
    return out


@njit(cache=True, fastmath=True)
def _adam(w, m, v, g, lr, c1, c2):
    for i in range(len(w)):
        m[i] = 0.9 * m[i] + 0.1 * g[i]
        v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i]
        w[i] -= lr * m[i] * c1 / (math.sqrt(v[i] * c2) + 1e-8)


GRID = np.arange(9) * 0.25   # priority exponents alpha the DQN can choose, 0 ... 2


@njit(cache=True)
def base_state(reward, rate, alpha, kmax):
    s = np.zeros((1, kmax + 2), np.float32)
    s[0, 0] = reward / 10.0
    for k in range(min(len(rate), kmax)):
        s[0, 1 + k] = rate[k] / 10.0
    s[0, kmax + 1] = alpha / 2.0
    return s


@njit(cache=True)
def quality_now(H, t, theta, beta):
    """Eq. (16)-(18) with the average over the last T0 TTIs."""
    lo = max(0, t - WIN + 1)
    q = 0.0
    for k in range(H.shape[1]):
        r = 0.0
        for i in range(lo, t + 1):
            r += H[i, k]
        r /= t + 1 - lo
        if r > 1e-9:
            q += max(theta[k] * math.log10(beta[k] * r), 0.0)
    return q


# ----------------------------------------------------------------------------------------------- C. upgraded scheduler
HIST, NEAR, LAGS, F_IN = 4, 2, 12, 4 * 5 + 4 + 5 + 5


@njit(cache=True)
def push_sounding(hist, q_seen, new, com):
    """hist[k, h, n]: last four soundings of every UAV as spectral efficiency, newest first.

    com[l, n]: common deviation on RB n seen l TTIs ago by all UAVs sounded in that TTI. Other-cell interference hits every UAV on an RB
    alike, so the freshest soundings of the OTHER UAVs tell how the interference of this UAV has changed since its own sounding."""
    K, N = q_seen.shape
    for l in range(LAGS - 1, 0, -1):
        com[l] = com[l - 1]
    m = 0
    dev = np.zeros(N)
    for k in range(K):
        if new[k]:
            m += 1
            a = 0.0
            for n in range(N):
                a += SE[q_seen[k, n]] / N
            for n in range(N):
                dev[n] += (SE[q_seen[k, n]] - a) / (0.5 + a)
    if m > 0:
        for n in range(N):
            g = n // 4 * 4   # interference changes per scheduling block of the neighbour cells (4 RBs)
            v = 0.0
            for i in range(g, min(g + 4, N)):
                v += dev[i] / m / (min(g + 4, N) - g)
            com[0, n] = v
    for k in range(K):
        if new[k]:
            for h in range(HIST - 1, 0, -1):
                hist[k, h] = hist[k, h - 1]
            for n in range(N):
                hist[k, 0, n] = SE[q_seen[k, n]]


@njit(cache=True)
def receive(t, hist, com, fresh, q_seen_t, age, new):
    """Soundings that become available in TTI t. fresh[k]: TTIs since the last one of UAV k arrived."""
    for k in range(len(new)):
        new[k] = t == 0 or age[t, k] <= age[t - 1, k]
        fresh[k] = 0 if new[k] else fresh[k] + 1
    for _ in range(HIST if t == 0 else 1):
        push_sounding(hist, q_seen_t, new, com)


@njit(cache=True, fastmath=True)
def forecast_inputs(hist, age, pref, com, fresh):
    """34 inputs per (UAV, RB): 4 soundings x 5 neighbouring RBs, 4 wideband means, spread, change, age, power headroom, trend, and five values of
    the interference shared by the fleet (now, 1, 2 and 3 TTIs earlier, and when this UAV was sounded)."""
    K, _, N = hist.shape
    X = np.empty((K * N, F_IN), np.float32)
    for k in range(K):
        mean = np.zeros(HIST)
        for h in range(HIST):
            for n in range(N):
                mean[h] += hist[k, h, n] / N
        sd = 0.0
        ch = 0.0
        for n in range(N):
            sd += (hist[k, 0, n] - mean[0]) ** 2 / N
            ch += (hist[k, 0, n] - hist[k, 1, n]) ** 2 / N
        sd = math.sqrt(sd)
        ch = math.sqrt(ch)
        for n in range(N):
            x = X[k * N + n]
            i = 0
            for h in range(HIST):
                for d in range(-NEAR, NEAR + 1):
                    x[i] = hist[k, h, min(max(n + d, 0), N - 1)] - mean[0]
                    i += 1
            for h in range(HIST):
                x[i] = mean[h] / 3.0
                i += 1
            x[i] = sd
            x[i + 1] = ch
            x[i + 2] = age[k] / 5.0 - 1.0
            x[i + 3] = min(math.log10(pref[k]), 2.0)
            x[i + 4] = mean[0] - mean[1]
            g = 0.5 + mean[0]
            for l in range(4):
                x[i + 5 + l] = com[l, n] * g
            x[i + 9] = com[min(fresh[k], LAGS - 1), n] * g
    return X


@njit(cache=True, fastmath=True)
def forecast(net, X, last):
    """Shared two-layer network: mean and standard deviation of the spectral efficiency of every RB at transmission time."""
    a = np.maximum(np.dot(X, net[0]) + net[1], np.float32(0))
    b = np.maximum(np.dot(a, net[2]) + net[3], np.float32(0))
    y = np.dot(b, net[4]) + net[5]
    K, N = last.shape
    mu = np.empty((K, N))
    sg = np.empty((K, N))
    for k in range(K):
        for n in range(N):
            mu[k, n] = min(max(last[k, n] + y[k * N + n, 0], SE[1]), SE[15])
            sg[k, n] = math.exp(min(max(y[k * N + n, 1], -3.5), 1.0))
    return mu, sg


@njit(cache=True, fastmath=True)
def tables(w, prev, off, step, levels, n_max, unit):
    """Lookup tables: EESM switching point of every MCS, quality gain of every ladder rate, ladder rate of (units, MCS)."""
    K = len(w)
    thr = np.empty((K, 28))
    gain = np.zeros((K, levels + 1))
    for k in range(K):
        o = 10.0 ** (0.1 * off[k]) * EESM
        for i in range(28):
            thr[k, i] = math.exp(-(2.0 ** (MCS[i] - 1e-9) - 1.0) / o)
        for v in range(1, levels + 1):
            gain[k, v] = w[k] * math.log(1.0 + v * step / prev[k]) / LN10
    lev = np.zeros((n_max + 1, 28), np.int64)
    for n in range(1, n_max + 1):
        for i in range(28):
            lev[n, i] = min(int(math.floor((MCS[i] * n * unit * B0 + 1e-9) / step)), levels)
    return thr, gain, lev


@njit(cache=True, fastmath=True)
def utility(k, n, ex, cap, var, thr, gain, lev, price, late, unit, pref, fit, safe):
    """Expected utility of UAV k on n units, for the best bitrate and MCS. Returns (utility, MCS, success probability).

    The ladder is coarser than the MCS table: several MCS carry the same bitrate. The lowest of them has the smallest error
    probability, so it is the one used (`safe`). `price` rewards a delivered block, `late` is the value left in a failed one."""
    if n == 0 or ex / n > thr[k, 0]:
        return 0.0, -1, 0.0
    x = ex / n
    i = 0
    hi = 27
    while i < hi:
        m = (i + hi + 1) >> 1
        if x <= thr[k, m]:
            i = m
        else:
            hi = m - 1
    v = lev[n, i]
    if v <= 0:
        return 0.0, -1, 0.0
    c = cap
    rb = n * unit
    if rb > pref[k]:
        c = n * math.log2(1.0 + pref[k] / rb * (2.0 ** (cap / n) - 1.0))
    sd = math.sqrt(var * (1.0 + fit[0] * (n - 1))) + 1e-6
    best, bi, bp = 0.0, -1, 0.0
    while v > 0:
        while safe and i > 0 and lev[n, i - 1] >= v:
            i -= 1
        z = (MCS[i] * n - c) / sd
        over = (max(z, 0.0) + fit[3]) * sd / c
        p = 1.0 - 1.0 / ((1.0 + math.exp(fit[2] * (fit[1] - z))) * (1.0 + math.exp(-4.5 * (over - 0.15))))
        if p >= fit[4]:   # reliability floor: a block that is likely to fail is not sent at all
            u = (p + late * (1.0 - p)) * gain[k, v] + p * price[k]
            if u <= best:
                break
            best, bi, bp = u, i, p
        if i == 0 or not safe:
            break
        i -= 1
        v = lev[n, i]
    return best, bi, bp


@njit(cache=True, fastmath=True)
def allocate(mu, sg, w, prev, off, price, late, z, n_max, sweep, step, levels, unit, pref, fit, safe, rp, aux, need, age_q):
    """Joint RB, bitrate and MCS choice. Phase 1: give the bundle of units with the largest utility gain per unit to its UAV until
    nothing gains. Phase 2: single-unit moves and swaps that raise the total. Returns (owner, planned SE, success probability)."""
    K, U = mu.shape
    thr, gain, lev = tables(w, prev, off, step, levels, n_max, unit)
    ex = np.empty((K, U))
    va = np.empty((K, U))
    order = np.empty((K, U), np.int64)
    for k in range(K):
        for u in range(U):
            s = min(max(mu[k, u] + z * sg[k, u], SE[1]), SE[15])
            ex[k, u] = math.exp(-(2.0 ** s - 1.0) / EESM)
            va[k, u] = sg[k, u] ** 2
        order[k] = np.argsort(ex[k])
    owner = np.full(U, -1, np.int64)
    E, C, V, Q = np.zeros(K), np.zeros(K), np.zeros(K), np.zeros(K)
    cnt = np.zeros(K, np.int64)
    dens, size, reach = np.zeros(K), np.zeros(K, np.int64), np.zeros(K, np.int64)
    dirty = np.ones(K, np.bool_)
    taken = np.empty(U, np.int64)
    left = U
    rule = int(rp[0])
    if rule > 0:  # per-RB rules (ablation and baselines); rp = rule, exponent, first-RB bonus, floor, update within the TTI, long average
        avg = aux.copy()
        if rule == 4:  # deadline first: the UAV with the oldest waiting video gets its best RBs until its queue is empty
            for k in np.argsort(-age_q):
                for j in range(U):
                    if cnt[k] >= n_max or C[k] * B0 * unit >= need[k]:
                        break
                    u = order[k, j]
                    if owner[u] < 0:
                        owner[u] = k
                        E[k] += ex[k, u]; C[k] += mu[k, u]; V[k] += va[k, u]; cnt[k] += 1
        for u in range(U):
            if owner[u] >= 0:
                continue
            if rule == 2:  # round robin
                for j in range(K):
                    k = (int(rp[6]) + u + j) % K
                    if cnt[k] < n_max:
                        owner[u] = k
                        break
            else:
                top_v = -1.0
                for k in range(K):
                    if cnt[k] < n_max:
                        if rule == 3:  # max-weight: queue length x rate
                            m_v = w[k] * mu[k, u] * max(need[k] - rp[4] * C[k] * B0 * unit, 1e-3)
                        else:          # base-paper family: average^-alpha x rate
                            m_v = w[k] * mu[k, u] * avg[k] ** (-rp[1]) * (1.0 + rp[2] * (cnt[k] == 0) * price[k] / 0.05)
                        if m_v > top_v:
                            top_v = m_v
                            owner[u] = k
            k = owner[u]
            if k >= 0:
                E[k] += ex[k, u]; C[k] += mu[k, u]; V[k] += va[k, u]; cnt[k] += 1
                if rp[4] > 0:
                    avg[k] += mu[k, u] * B0 * unit / (200.0 if rp[5] > 0 else WIN)
        left = 0
        sweep = False
    while left > 0:
        for k in range(K):
            if not dirty[k]:
                continue
            dirty[k] = False
            dens[k] = 0.0
            e, c, v, m = E[k], C[k], V[k], 0
            for j in range(U):
                u = order[k, j]
                if owner[u] >= 0:
                    continue
                if cnt[k] + m >= n_max or m >= 6:
                    break
                e += ex[k, u]; c += mu[k, u]; v += va[k, u]; m += 1
                reach[k] = j
                d = (utility(k, cnt[k] + m, e, c, v, thr, gain, lev, price, late, unit, pref, fit, safe)[0] - Q[k]) / m
                if d > dens[k] + 1e-12:
                    dens[k] = d; size[k] = m
        k = np.argmax(dens)
        if dens[k] <= 1e-9:
            break
        m = 0
        for j in range(U):
            u = order[k, j]
            if owner[u] >= 0:
                continue
            owner[u] = k
            taken[m] = u
            E[k] += ex[k, u]; C[k] += mu[k, u]; V[k] += va[k, u]; cnt[k] += 1
            m += 1; left -= 1
            if m == size[k]:
                break
        Q[k] = utility(k, cnt[k], E[k], C[k], V[k], thr, gain, lev, price, late, unit, pref, fit, safe)[0]
        dirty[k] = True
        for q in range(K):
            for i in range(m):
                if ex[q, taken[i]] <= ex[q, order[q, reach[q]]]:
                    dirty[q] = True
                    break
    if sweep:
        slope = w / prev
        top, who = np.zeros(TRY), np.zeros(TRY, np.int64)
        for u in range(U):
            a = owner[u]
            loss = utility(a, cnt[a] - 1, E[a] - ex[a, u], C[a] - mu[a, u], V[a] - va[a, u], thr, gain, lev, price, late, unit, pref, fit, safe)[0] - Q[a] if a >= 0 else 0.0
            best, b_win, u_win = 1e-7, -1, -1
            for b in range(K):
                if b == a or cnt[b] >= n_max:
                    continue
                d = loss + utility(b, cnt[b] + 1, E[b] + ex[b, u], C[b] + mu[b, u], V[b] + va[b, u], thr, gain, lev, price, late, unit, pref, fit, safe)[0] - Q[b]
                if d > best:
                    best, b_win, u_win = d, b, -1
            # swaps: rank all partners by the cheap first-order gain and test only the most promising ones exactly
            for i in range(TRY):
                top[i] = 0.0
                who[i] = -1
            for u2 in range(U):
                b = owner[u2]
                if b == a or b < 0:
                    continue
                d = slope[b] * (mu[b, u] - mu[b, u2])
                if a >= 0:
                    d += slope[a] * (mu[a, u2] - mu[a, u])
                if d > top[TRY - 1]:
                    i = TRY - 1
                    while i > 0 and d > top[i - 1]:
                        top[i] = top[i - 1]
                        who[i] = who[i - 1]
                        i -= 1
                    top[i] = d
                    who[i] = u2
            for i in range(TRY):
                u2 = who[i]
                if u2 < 0:
                    break
                b = owner[u2]
                d = utility(b, cnt[b], E[b] - ex[b, u2] + ex[b, u], C[b] - mu[b, u2] + mu[b, u], V[b] - va[b, u2] + va[b, u], thr, gain, lev, price, late, unit, pref, fit, safe)[0] - Q[b]
                if a >= 0:
                    d += utility(a, cnt[a], E[a] - ex[a, u] + ex[a, u2], C[a] - mu[a, u] + mu[a, u2], V[a] - va[a, u] + va[a, u2], thr, gain, lev, price, late, unit, pref, fit, safe)[0] - Q[a]
                if d > best:
                    best, b_win, u_win = d, b, u2
            if b_win < 0:
                continue
            b = b_win
            if a >= 0:
                E[a] -= ex[a, u]; C[a] -= mu[a, u]; V[a] -= va[a, u]; cnt[a] -= 1
            E[b] += ex[b, u]; C[b] += mu[b, u]; V[b] += va[b, u]; cnt[b] += 1
            owner[u] = b
            if u_win >= 0:
                E[b] -= ex[b, u_win]; C[b] -= mu[b, u_win]; V[b] -= va[b, u_win]; cnt[b] -= 1
                owner[u_win] = a
                if a >= 0:
                    E[a] += ex[a, u_win]; C[a] += mu[a, u_win]; V[a] += va[a, u_win]; cnt[a] += 1
            if a >= 0:
                Q[a] = utility(a, cnt[a], E[a], C[a], V[a], thr, gain, lev, price, late, unit, pref, fit, safe)[0]
            Q[b] = utility(b, cnt[b], E[b], C[b], V[b], thr, gain, lev, price, late, unit, pref, fit, safe)[0]
    plan = np.zeros((K, U))
    ps = np.zeros(K)
    if rule > 0 and not safe:   # conventional link adaptation: highest MCS below the expected rate, corrected by the outer loop
        for k in range(K):
            plan[k] = mu[k]
        return owner, plan, ps
    for k in range(K):
        _, i, ps[k] = utility(k, cnt[k], E[k], C[k], V[k], thr, gain, lev, price, late, unit, pref, fit, safe)
        s = 0.0 if i < 0 else math.log2(1.0 + (2.0 ** (MCS[i] + 1e-6) - 1.0) / 10.0 ** (0.1 * off[k]))
        plan[k] = s
    return owner, plan, ps


@njit(cache=True)
def upgraded_decide(net, hist, age, pref, com, fresh, first, unit, w, prev, off, price, late, z, n_max, sweep, step, levels, fit, use_net, safe, rp, aux, need, age_q):
    """The complete decision of one TTI: forecast, then joint allocation."""
    if use_net:
        mu, sg = forecast(net, forecast_inputs(hist, age, pref, com, fresh), hist[:, 0])
    else:
        mu = np.round(hist[:, 0].astype(np.float64) * 1e4) / 1e4   # undo the float32 storage, so that rates on an MCS threshold stay on it
        sg = np.full(mu.shape, 0.6 if safe != 2 else 0.05)  # 2: error-free channel of the base paper
    K, N = mu.shape
    U = N // unit - first
    if unit == 1:
        m, s = mu[:, first:].copy(), sg[:, first:].copy()
    else:
        m, s = np.zeros((K, U)), np.zeros((K, U))
        for k in range(K):
            for u in range(U):
                for n in range((first + u) * unit, (first + u + 1) * unit):
                    m[k, u] += mu[k, n] / unit
                    s[k, u] += sg[k, n] / unit
    return allocate(m, s, w, prev, off, price, late, z, n_max, sweep, step, levels, unit, pref, fit, safe, rp, aux, need, age_q)


# ----------------------------------------------------------------------------------------------------- D. simulations
@njit(cache=True)
def run_base(q_true, q_seen, pref, theta, beta, net, alpha, floor, kmax, step, levels, unit, ideal, target, U0, U1, keep):
    """Base paper on one episode. alpha >= 0: fixed exponent (1 = PF, 0 = best CQI), -1: DQN, -2: round robin."""
    T, K, N = q_true.shape
    R, X, B, A = np.zeros((T, K)), np.zeros((T, K), np.int16), np.zeros((T, K), np.float32), np.zeros(T, np.float32)
    own = np.full((T if keep else 1, N), -1, np.int16)
    # the reference trajectory of Eq. (24): the same rule with the static exponent 1
    R0 = np.zeros((T, K))
    q, qn, off = np.zeros((K, QMAX, 5)), np.zeros(K, np.int64), np.zeros(K)
    q0, qn0, off0 = np.zeros((K, QMAX, 5)), np.zeros(K, np.int64), np.zeros(K)
    rate, last_a, reward = np.zeros(K), 1.0, 0.0
    tables_n = N // unit
    for t in range(T):
        a = alpha
        if alpha == -1.0:
            a = GRID[np.argmax(dqn_forward(net, base_state(reward, rate, last_a, kmax)))]
        first = min(int(math.ceil(due_rbs(t, q, qn) / unit)), tables_n - 1)
        if alpha == -2.0:
            owner, plan = base_rule(q_seen[t], first, unit, np.ones(K), 0.0, 1.0)
            for u in range(len(owner)):
                owner[u] = (t * tables_n + first + u) % K
        else:
            owner, plan = base_rule(q_seen[t], first, unit, window(R, t), a, floor)
        cnt, rate, video, bler = link(owner, plan, q_true[t], first, unit, pref[t], off, step, levels, ideal)
        harq(t, video, bler, cnt, q, qn, R[t], U0[t], U1[t], off, target)
        X[t] = cnt
        B[t] = bler
        A[t] = a
        if keep:
            for u in range(len(owner)):
                own[t, (first + u) * unit:(first + u + 1) * unit] = owner[u]
        if alpha == -1.0:
            f0 = min(int(math.ceil(due_rbs(t, q0, qn0) / unit)), tables_n - 1)
            ow, pl = base_rule(q_seen[t], f0, unit, window(R0, t), 1.0, floor)
            c0, r0, v0, b0 = link(ow, pl, q_true[t], f0, unit, pref[t], off0, step, levels, ideal)
            harq(t, v0, b0, c0, q0, qn0, R0[t], U0[t], U1[t], off0, target)
            reward = quality_now(R, t, theta, beta) - quality_now(R0, t, theta, beta)
        last_a = a
    return R, X, B, A, own


@njit(cache=True)
def window(R, t):
    """Average bitrate over the last T0 TTIs before t."""
    K = R.shape[1]
    out = np.full(K, 0.5)
    if t > 0:
        lo = max(0, t - WIN)
        for k in range(K):
            s = 0.0
            for i in range(lo, t):
                s += R[i, k]
            out[k] = s / (t - lo)
    return out


@njit(cache=True)
def train_dqn(Qt, Qs, Pref, Th, Be, net, target_net, mom, var, episodes, steps, floor, kmax, step, levels, ideal, target, lr, gamma, eps_end, eps_episodes, every, sync, seed, out_cost):
    """Algorithm 1 of the base paper. Qt, Qs: pool of channels (P, T, K, N). Returns the reward of every episode."""
    np.random.seed(seed)
    P, T, K, N = Qt.shape
    cap = 100_000
    S, S2 = np.zeros((cap, kmax + 2), np.float32), np.zeros((cap, kmax + 2), np.float32)
    Ac, Rw = np.zeros(cap, np.int64), np.zeros(cap, np.float32)
    size = ptr = updates = 0
    log = np.zeros(episodes)
    batch = 64
    for ep in range(episodes):
        p = np.random.randint(P)
        t0 = np.random.randint(T - steps + 1)
        eps = max(eps_end, 1.0 - (1.0 - eps_end) * ep / eps_episodes)
        R, R0 = np.zeros((steps, K)), np.zeros((steps, K))
        q, qn, off = np.zeros((K, QMAX, 5)), np.zeros(K, np.int64), np.zeros(K)
        q0, qn0, off0 = np.zeros((K, QMAX, 5)), np.zeros(K, np.int64), np.zeros(K)
        s = base_state(0.0, np.zeros(K), 1.0, kmax)
        for t in range(steps):
            ai = np.random.randint(len(GRID)) if np.random.random() < eps else np.argmax(dqn_forward(net, s))
            u0, u1 = np.random.random(K), np.random.random(K)
            for ref in range(2):
                RR, qq, nn, oo = (R, q, qn, off) if ref == 0 else (R0, q0, qn0, off0)
                first = min(due_rbs(t, qq, nn), N - 1)
                ow, pl = base_rule(Qs[p, t0 + t], first, 1, window(RR, t), GRID[ai] if ref == 0 else 1.0, floor)
                c, r, v, b = link(ow, pl, Qt[p, t0 + t], first, 1, Pref[p, t0 + t], oo, step, levels, ideal)
                harq(t, v, b, c, qq, nn, RR[t], u0, u1, oo, target)
                if ref == 0:
                    rate = r
            rew = quality_now(R, t, Th[p], Be[p]) - quality_now(R0, t, Th[p], Be[p])
            if out_cost > 0:
                for k in range(K):
                    rew -= out_cost * ((R[t, k] <= 0.0) - (R0[t, k] <= 0.0))
            log[ep] += rew
            s2 = base_state(rew, rate, GRID[ai], kmax)
            S[ptr], S2[ptr], Ac[ptr], Rw[ptr] = s[0], s2[0], ai, rew / 10.0
            ptr = (ptr + 1) % cap
            size = min(size + 1, cap)
            s = s2
            if size > 2000 and t % every == 0:
                idx = np.random.randint(0, size, batch)
                updates += 1
                dqn_update(net, target_net, mom, var, S[idx], Ac[idx], Rw[idx], S2[idx], lr, gamma, updates)
                if updates % sync == 0:
                    for i in range(6):
                        copy_into(target_net, net, i)
    return log


@njit(cache=True)
def copy_into(dst, src, i):
    if i == 0:
        dst[0][:] = src[0]
    elif i == 1:
        dst[1][:] = src[1]
    elif i == 2:
        dst[2][:] = src[2]
    elif i == 3:
        dst[3][:] = src[3]
    elif i == 4:
        dst[4][:] = src[4]
    else:
        dst[5][:] = src[5]


@njit(cache=True)
def run_upgraded(q_true, q_seen, age, pref, theta, mission, net, price0, late, z, eta, guard, n_max, sweep, step, levels, unit, fit, use_net, safe, target, ideal, U0, U1, keep, rp):
    """Upgraded scheduler on one episode. Uses the same link, HARQ, link adaptation and random numbers as run_base."""
    T, K, N = q_true.shape
    R, X, B, A = np.zeros((T, K)), np.zeros((T, K), np.int16), np.zeros((T, K), np.float32), np.zeros((T, K), np.float32)
    own = np.full((T if keep else 1, N), -1, np.int16)
    q, qn, off = np.zeros((K, QMAX, 5)), np.zeros(K, np.int64), np.zeros(K)
    hist = np.zeros((K, HIST, N), np.float32)
    com = np.zeros((LAGS, N))
    fresh = np.zeros(K, np.int64)
    slow = np.full(K, 1.0)   # delivered bitrate over about the last 200 TTIs
    w = theta * mission ** eta
    new = np.ones(K, np.bool_)
    # send queue of the live encoder (same encoder as metrics.playback); only max-weight and deadline-first look at it
    made, got, thr_q, enc = np.zeros(K), np.zeros(K), np.zeros(K), np.full(K, step)
    for t in range(T):
        receive(t, hist, com, fresh, q_seen[t], age, new)
        first = min(int(math.ceil(due_rbs(t, q, qn) / unit)), N // unit - 1)
        # service already on its way: blocks that wait for a retransmission count with their success probability
        prev, price = np.full(K, 0.3), np.full(K, price0)
        # stall guard: more weight for a UAV whose recent bitrate comes close to the lowest video rates
        wg = w * np.minimum(np.maximum(3.0 * step / np.maximum(slow, 0.05), 1.0), 6.0) ** guard
        lo = max(0, t - WIN + 1)
        for k in range(K):
            for i in range(lo, t):
                prev[k] += R[i, k]
            for i in range(qn[k]):
                ok = 1.0 - 0.55 * CHASE ** q[k, i, 1]
                prev[k] += ok * q[k, i, 2]
                if q[k, i, 0] == t:
                    price[k] *= 1.0 - ok
        if rp[5] > 0:
            aux = np.maximum(slow, rp[3])
        else:
            aux = np.maximum(window(R, t), rp[3])
        if t > 0 and t % 500 == 0:
            for k in range(K):
                enc[k] = min(max(int((0.85 * thr_q[k] - made[k] + got[k]) / 500.0 / step + 1e-9), 1), levels) * step
                thr_q[k] = 0.0
        made += enc
        need = made - got
        rp[6] = (t * (N // unit) + first) % K
        owner, plan, ps = upgraded_decide(net, hist, age[t], pref[t], com, fresh, first, unit, wg, prev, off, price, late, z, n_max, sweep, step, levels, fit, use_net, safe, rp, aux, need, need / enc)
        cnt, rate, video, bler = link(owner, plan, q_true[t], first, unit, pref[t], off, step, levels, False)
        if ideal:
            bler[:] = 0.0
        harq(t, video, bler, cnt, q, qn, R[t], U0[t], U1[t], off, target)
        thr_q += R[t]
        got = np.minimum(got + R[t], made)
        slow += (R[t] - slow) / min(t + 2.0, 200.0)
        X[t] = cnt
        B[t] = bler
        A[t] = ps
        if keep:
            for u in range(len(owner)):
                own[t, (first + u) * unit:(first + u + 1) * unit] = owner[u]
    return R, X, B, A, own
