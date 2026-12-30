"""All compiled code of the upgraded scheduler, kept in ONE file on purpose.

Numba does not recompile a cached function when a function it calls in another file changes, so splitting these over several
modules can silently run (or crash on) an old version after an update.

allocate / best_mcs   C1 allocation: expected utility of the delivered ladder rate, joint RB, video-rate and MCS choice
policy_forward        C1 learned per-UAV priorities
decide_core           complete per-TTI decision (C4 weights and price, C1 priorities, allocation, MCS)
rule_core             classical schedulers used as baselines
simulate              compiled copy of the evaluation loop with the same HARQ/OLLA rules and link model as link.py (C5)
"""

from __future__ import annotations

import math

import numpy as np

from uav_opt.tables import CQI_SE_TABLE, MCS_SE_TABLE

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
    olla, w, prev, alpha, price, ref, harq_value, reliability, step, smax, mcs, eesm_beta, pref, rb_bw, bias = ctx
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
def best_mcs(k, n, exp_sum, cap_sum, var_sum, thr, gain, level, mcs, price, harq_value, pref, bias):
    """Joint choice of ladder rate and MCS. The ladder is coarser than the MCS table, so several MCS carry the same video
    rate; the lowest of them has the smallest block error probability. Starting from the highest rate the OLLA-corrected
    EESM allows, lower rates are tried while the expected utility still rises. Returns (utility, MCS index, P(success))."""
    if n == 0:
        return 0.0, -1, 0.0
    x = exp_sum / n
    if x > thr[k, 0]:
        return 0.0, -1, 0.0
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
        return 0.0, -1, 0.0
    cap = cap_sum
    if n > pref:
        cap = n * math.log2(1.0 + pref / n * (2.0 ** (cap_sum / n) - 1.0))
    sd = math.sqrt(var_sum * (1.0 + 0.74 * (n - 1))) + 1e-6
    shift = 0.106 * math.sqrt(var_sum) / sd + bias[k]
    best, bi, bp = 0.0, -1, 0.0
    while lv > 0:
        while lo > 0 and level[n, lo - 1] >= lv:
            lo -= 1
        gap = mcs[lo] * n - cap
        over = (max(gap, 0.0) + 0.59 * sd) / cap  # expected overload once capacity is exceeded
        ps = 1.0 - 1.0 / ((1.0 + math.exp(2.073 * (shift - gap / sd))) * (1.0 + math.exp(-4.5 * (over - 0.15))))
        u = (ps + harq_value * (1.0 - ps)) * gain[k, lv] + ps * price[k]
        if u <= best:
            break
        best, bi, bp = u, lo, ps
        if lo == 0:
            break
        lo -= 1
        lv = level[n, lo]
    return best, bi, bp


@njit(cache=True, fastmath=True)
def uav_utility(k, n, exp_sum, cap_sum, var_sum, thr, gain, level, mcs, price, harq_value, reliability, pref, bias):
    """Expected utility of giving UAV k `n` RBs: P(success) * alpha-fair gain + P(success) * outage price."""
    if reliability == 2:
        return best_mcs(k, n, exp_sum, cap_sum, var_sum, thr, gain, level, mcs, price, harq_value, pref, bias)[0]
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
    bias = ctx[14]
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
                d = (uav_utility(k, C[k] + m, s, a, v, thr, gain, level, mcs, price, harq_value, reliability, pref, bias) - Q[k]) / m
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
        Q[k] = uav_utility(k, C[k], S[k], M[k], V[k], thr, gain, level, mcs, price, harq_value, reliability, pref, bias)
        dirty[k] = True
        for q in range(K):  # only UAVs that had looked at one of the taken RBs need a new bundle
            for i in range(m):
                if se[q, taken[i]] >= se[q, order[q, reach[q]]]:
                    dirty[q] = True
                    break

    clock = 1  # skip a pair when neither UAV has changed since this RB was last tried
    changed = np.ones(K, np.int64)
    tried = np.zeros(N, np.int64)
    for _ in range(sweeps):
        improved = False
        for n in range(N):
            a = owner[n]
            a_new = a < 0 or changed[a] > tried[n]
            best = 1e-7; b_win = -1; n_win = -1; loss = 0.0
            if a >= 0:
                loss = uav_utility(a, C[a] - 1, S[a] - ex[a, n], M[a] - mu[a, n], V[a] - va[a, n], thr, gain, level, mcs, price, harq_value, reliability, pref, bias) - Q[a]
            for b in range(K):
                if b == a or C[b] >= max_rb or not (a_new or changed[b] > tried[n]):
                    continue
                d = loss + uav_utility(b, C[b] + 1, S[b] + ex[b, n], M[b] + mu[b, n], V[b] + va[b, n], thr, gain, level, mcs, price, harq_value, reliability, pref, bias) - Q[b]
                if d > best:
                    best = d; b_win = b; n_win = -1
            for n2 in range(N):
                b = owner[n2]
                if b == a or b < 0 or not (a_new or changed[b] > tried[n]):
                    continue
                if ex[b, n] > ex[b, n2] and (a < 0 or ex[a, n2] > ex[a, n]):
                    continue
                d = 0.0
                if a >= 0:
                    d = uav_utility(a, C[a], S[a] - ex[a, n] + ex[a, n2], M[a] - mu[a, n] + mu[a, n2], V[a] - va[a, n] + va[a, n2], thr, gain, level, mcs, price, harq_value, reliability, pref, bias) - Q[a]
                d += uav_utility(b, C[b], S[b] - ex[b, n2] + ex[b, n], M[b] - mu[b, n2] + mu[b, n], V[b] - va[b, n2] + va[b, n], thr, gain, level, mcs, price, harq_value, reliability, pref, bias) - Q[b]
                if d > best:
                    best = d; b_win = b; n_win = n2
            if b_win < 0:
                tried[n] = clock
                continue
            improved = True
            b = b_win
            clock += 1
            changed[b] = clock
            if a >= 0:
                changed[a] = clock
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
                Q[a] = uav_utility(a, C[a], S[a], M[a], V[a], thr, gain, level, mcs, price, harq_value, reliability, pref, bias)
            Q[b] = uav_utility(b, C[b], S[b], M[b], V[b], thr, gain, level, mcs, price, harq_value, reliability, pref, bias)
        if not improved:
            break
    return owner


SE_TAB = np.ascontiguousarray(CQI_SE_TABLE)
POLICY_IN, POLICY_HID, POLICY_OUT = 14, 16, 3
N_PARAMS = 2 * POLICY_IN * POLICY_HID + POLICY_HID + POLICY_HID * POLICY_OUT + POLICY_OUT
WINDOW = 10
N_LINEAR = POLICY_IN * POLICY_OUT
RULES = {"upgraded": 0, "pf": 1, "mlwdf": 2, "exppf": 3, "maxweight": 4, "rr": 5, "bestcqi": 6}


@njit(cache=True, fastmath=True)
def policy_forward(vec, feats, per_uav):
    """Permutation-equivariant shared network: own features + fleet mean -> (alpha, price, risk) adjustments in (-1, 1)."""
    K, F = feats.shape
    H, O_ = POLICY_HID, POLICY_OUT
    if len(vec) == F * O_:  # linear policy: one weight per feature and output
        out = np.empty((K, O_))
        for k in range(K):
            for o in range(O_):
                a = 0.0
                for i in range(F):
                    a += feats[k, i] * vec[i * O_ + o]
                out[k, o] = math.tanh(a)
        if not per_uav:
            for o in range(O_):
                out[:, o] = out[:, o].mean()
        return out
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
        X[k, 0] = lp[k] - lpm
        X[k, 1] = lp[k] - 2.0
        X[k, 2] = expiring[k] / prev[k]
        X[k, 3] = min(zero_run[k], 6) / 3.0
        X[k, 4] = lt[k] - ltm
        X[k, 5] = lt[k]
        X[k, 6] = mu[k].mean() / 3.0
        X[k, 7] = sg[k].mean() * 2.0 - 1.0
        X[k, 8] = olla_db[k] / 2.0
        X[k, 9] = dist[k] / 800.0 - 1.25
        X[k, 10] = (theta[k] - 0.976) * 6.0
        X[k, 11] = math.log(mission[k])
        X[k, 12] = N / K / 2.0 - 1.3
        X[k, 13] = 1.0
    return X


@njit(cache=True)
def decide_core(mu, sg, prev, expiring, zero_run, miss, due_rate, olla_db, dist, theta, mission, vec, use_policy, per_uav,
                base_alpha, base_price, base_risk, eta, harq_value, c2, round_cqi, max_rb, sweeps, step, smax, pref, mode, bias, fill):
    """One TTI. Returns (owner, planning SE, alpha, price, risk, predicted success). `mission` is the raw class weight, `eta` its exponent."""
    K, N = mu.shape
    w = theta * mission ** eta
    alpha = np.full(K, base_alpha)
    price = np.full(K, base_price)
    risk = np.full(K, base_risk if c2 else 0.0)
    if use_policy:
        z = policy_forward(vec, uav_features(mu, sg, prev, expiring, zero_run, olla_db, dist, theta, mission), per_uav)
        for k in range(K):
            alpha[k] = base_alpha + z[k, 0]
            price[k] *= math.exp(1.5 * z[k, 1])
            if c2:
                risk[k] += 0.6 * z[k, 2]
    p = price * miss
    prev = prev + due_rate
    plan = np.empty((K, N))
    for k in range(K):
        for n in range(N):
            s = min(max(mu[k, n] - risk[k] * sg[k, n], SE_TAB[1]), SE_TAB[15])
            if round_cqi:  # the C3 repair accepts integer CQI only
                j = 1
                while j < 15 and SE_TAB[j + 1] <= s:
                    j += 1
                if j < 15:
                    f = (s - SE_TAB[j]) / (SE_TAB[j + 1] - SE_TAB[j])
                    if f > 0.5 or (f == 0.5 and j % 2 == 1):
                        j += 1
                s = SE_TAB[j]
            plan[k, n] = s
    ctx = (10.0 ** (0.1 * olla_db), w, prev, alpha, p, prev.mean(), harq_value, mode, step, smax, MCS, 1.5, pref, 0.18, bias)
    owner = allocate(plan, mu, sg, max_rb, sweeps, ctx)
    count = np.zeros(K, np.int64)
    for n in range(N):
        if owner[n] >= 0:
            count[owner[n]] += 1
    for n in range(N):
        if owner[n] < 0 and fill:
            best = -1.0
            for k in range(K):
                v = w[k] * plan[k, n] / prev[k]
                if count[k] < max_rb and v > best:
                    best = v
                    owner[n] = k
            if owner[n] >= 0:
                count[owner[n]] += 1
    ps = np.zeros(K)
    if mode == 2:  # hand the link the SE that makes its own EESM + OLLA chain select the chosen MCS
        ps = plan_mcs(owner, plan, mu, sg, ctx, max(max_rb, int(count.max())))
    return owner, plan, alpha, price, risk, ps


@njit(cache=True)
def plan_mcs(owner, plan, mu, sg, ctx, n_max):
    """Final MCS per UAV for a given allocation; overwrites `plan` on the owned RBs. Returns the predicted success."""
    K, N = plan.shape
    thr, gain, level = build_tables(ctx, n_max)
    ps = np.zeros(K)
    for k in range(K):
        S = 0.0; M = 0.0; V = 0.0; c = 0
        for n in range(N):
            if owner[n] == k:
                S += math.exp(-(2.0 ** plan[k, n] - 1.0) / 1.5); M += mu[k, n]; V += sg[k, n] ** 2; c += 1
        _, i, p = best_mcs(k, c, S, M, V, thr, gain, level, MCS, ctx[4], ctx[6], ctx[12], ctx[14])
        if i >= 0:
            ps[k] = p
            s = math.log2(1.0 + (2.0 ** (MCS[i] + 1e-6) - 1.0) / ctx[0][k])
            for n in range(N):
                if owner[n] == k:
                    plan[k, n] = s
    return ps


@njit(cache=True)
def rule_core(rule, se, prev, rbar, hol, queue, c, alpha, per_rb, max_rb, t, n_total):
    """Classical metrics c_k * f(state) * SE, with optional update of the state after every RB and an RB limit."""
    K, N = se.shape
    owner = np.full(N, -1, np.int64)
    count = np.zeros(K, np.int64)
    if rule == 5:
        for n in range(N):
            owner[n] = (t * n_total + n) % K
        return owner
    load = prev.copy() if per_rb else rbar * WINDOW
    q = queue.copy()
    a_hol = hol * 0.1
    mean_hol = a_hol.mean()
    f = np.ones(K)
    if rule == 2:
        f = hol.copy()
    elif rule == 3:
        f = np.exp((a_hol - mean_hol) / (1.0 + math.sqrt(mean_hol)))
    for n in range(N):
        best = -1.0
        for k in range(K):
            if count[k] >= max_rb:
                continue
            if rule == 6:
                m = se[k, n]
            elif rule == 4:
                m = c[k] * max(q[k], 1e-6) * se[k, n]
            else:
                m = c[k] * f[k] * se[k, n] / load[k] ** alpha
            if m > best:
                best = m
                owner[n] = k
        k = owner[n]
        if k >= 0:
            count[k] += 1
            if per_rb:
                load[k] += 0.18 * se[k, n]
                q[k] -= 0.18 * se[k, n]
    return owner


@njit(cache=True)
def simulate(rule, cqi_obs, cqi_true, mu, sg, dist, theta, mission, vec, use_policy, per_uav, base_alpha, base_price, base_risk, eta,
             harq_value, c2, round_cqi, credit, max_rb, sweeps, per_rb, arrival, step, smax, pref, olla_on, target, mode, fill, cal, pend, blend, rng_olla, rng_harq):
    T, K, N = cqi_true.shape
    R = np.zeros((T, K))
    B = np.zeros((T, K), np.float32)
    X = np.zeros((T, K), np.int16)
    M = np.zeros((T, K), np.float32)
    off = np.zeros(K)
    up = 0.1
    down = up * (1.0 - target) / target
    QM = 24  # HARQ entries per UAV: due, retx, rate, bler, rbs
    qd = np.zeros((K, QM, 5))
    qn = np.zeros(K, np.int64)
    bias = np.zeros(K)
    slow = np.full(K, 1.0)  # long-run delivered rate per UAV
    ps = np.zeros(K)
    zero_run = np.zeros(K)
    queue = np.zeros(K)
    for t in range(T):
        n_ret = 0
        miss = np.ones(K)
        due = np.zeros(K)
        for k in range(K):
            for i in range(qn[k]):
                if qd[k, i, 0] == t:
                    n_ret += int(qd[k, i, 4])
                    if credit:
                        ok = 1.0 - FAIL_LOSS * 0.5 ** qd[k, i, 1]
                        miss[k] *= 1.0 - ok
                        due[k] += ok * qd[k, i, 2]
                elif credit and pend > 0.0:  # failed block still waiting for its retransmission slot
                    due[k] += pend * (1.0 - FAIL_LOSS * 0.5 ** qd[k, i, 1]) * qd[k, i, 2]
        n_ret = min(n_ret, N - 1)
        lo = max(0, t - WINDOW + 1)
        prev = np.full(K, 0.3)
        for s in range(lo, t):
            for k in range(K):
                prev[k] += R[s, k]
        if blend > 0.0:  # steadier estimate of the window level each UAV will have when this block is played
            for k in range(K):
                prev[k] = (1.0 - blend) * prev[k] + blend * (9.0 * slow[k] + 0.3)
        Ne = N - n_ret
        if rule == 0:
            exp_ = R[lo].copy() if t - lo >= WINDOW - 1 else np.zeros(K)
            m_ = mu[t, :, n_ret:].astype(np.float64)
            s_ = sg[t, :, n_ret:].astype(np.float64)
            owner, plan, _, _, _, ps = decide_core(m_, s_, prev, exp_, np.minimum(zero_run, 6.0), miss, due, off, dist[t], theta, mission, vec,
                                               use_policy, per_uav, base_alpha, base_price, base_risk, eta, harq_value, c2, round_cqi,
                                               max_rb, sweeps, step, smax, pref, mode, bias, fill)
        else:
            plan = np.empty((K, Ne))
            for k in range(K):
                for n in range(Ne):
                    if c2:  # a classical rule fed with the C2 forecast instead of the delayed report
                        plan[k, n] = min(max(mu[t, k, n_ret + n] - base_risk * sg[t, k, n_ret + n], SE_TAB[1]), SE_TAB[15])
                    else:
                        plan[k, n] = SE_TAB[cqi_obs[t, k, n_ret + n]]
            rbar = np.full(K, 0.5)
            if t > 0:
                l2 = max(0, t - WINDOW)
                for k in range(K):
                    s = 0.0
                    for i in range(l2, t):
                        s += R[i, k]
                    rbar[k] = max(s / (t - l2), 0.12)
            owner = rule_core(rule, plan, prev, rbar, zero_run + 1.0, queue, theta * mission ** eta, base_alpha, per_rb, max_rb, t, N)
            if mode == 2:  # classical allocation with the same MCS choice as the upgraded method
                ctx = (10.0 ** (0.1 * off), theta * mission ** eta, prev, np.ones(K), np.full(K, base_price), prev.mean(), harq_value, 2, step, smax, MCS, 1.5, pref, 0.18, bias)
                m_ = mu[t, :, n_ret:].astype(np.float64)
                s_ = sg[t, :, n_ret:].astype(np.float64)
                ps = plan_mcs(owner, plan, m_, s_, ctx, min(max_rb, N))
        # link layer (C5): EESM -> OLLA -> MCS -> ladder -> block error with uplink power sharing
        cnt = np.zeros(K, np.int64)
        ex = np.zeros(K)
        for n in range(Ne):
            k = owner[n]
            if k >= 0:
                cnt[k] += 1
                ex[k] += math.exp(-max(2.0 ** plan[k, n] - 1.0, 0.0) / 1.5)
        cap = np.zeros(K)
        for n in range(Ne):
            k = owner[n]
            if k >= 0:
                s = SE_TAB[cqi_true[t, k, n_ret + n]]
                if cnt[k] > pref:
                    s = math.log2(1.0 + max(2.0 ** s - 1.0, 0.0) * pref / cnt[k])
                cap[k] += s * 0.18
        draws = rng_harq.random(K)
        for k in range(K):
            X[t, k] = cnt[k]
            nom = 0.0
            bl = 0.0
            if cnt[k] > 0:
                g = max(-1.5 * math.log(min(max(ex[k] / cnt[k], 1e-12), 1.0)), 0.0)
                se = math.log2(1.0 + g)
                if se > 0:
                    se = math.log2(1.0 + 10.0 ** (off[k] * 0.1) * max(2.0 ** se - 1.0, 0.0))
                i = -1
                while i < 27 and MCS[i + 1] <= se + 1e-9:
                    i += 1
                if i >= 0:
                    rm = MCS[i] * cnt[k] * 0.18
                    M[t, k] = rm
                    lv = min(int(math.floor((rm + 1e-9) / step)), smax)
                    if lv > 0:
                        nom = lv * step
                    over = max(rm - cap[k], 0.0) / max(cap[k], 0.05)
                    if over > 1e-6:
                        bl = 1.0 / (1.0 + math.exp(-4.5 * (over - 0.15)))
                if olla_on:
                    off[k] = min(max(off[k] + (-down if rng_olla.random() < bl else up), -4.0), 3.0)
            B[t, k] = bl
            if bl >= 0.999999:
                nom = 0.0
            # HARQ
            j = 0
            for i in range(qn[k]):
                e = qd[k, i].copy()
                if e[0] == t:
                    if rng_harq.random() >= e[3] * 0.5 ** e[1]:
                        R[t, k] += e[2]
                        continue
                    if e[1] >= 3:
                        continue
                    e[0] = t + 4
                    e[1] += 1
                qd[k, j] = e
                j += 1
            qn[k] = j
            if nom > 0.0:
                if cal > 0.0 and mode == 2:  # ACK feedback keeps the predicted success rate honest
                    bias[k] = min(max(bias[k] + cal * ((1.0 if draws[k] >= bl else 0.0) - ps[k]), -2.0), 2.0)
                if draws[k] >= bl:
                    R[t, k] += nom
                elif j < QM:
                    qd[k, j, 0] = t + 4
                    qd[k, j, 1] = 1
                    qd[k, j, 2] = nom
                    qd[k, j, 3] = bl
                    qd[k, j, 4] = cnt[k]
                    qn[k] = j + 1
            zero_run[k] = 0.0 if R[t, k] > 0.01 else zero_run[k] + 1.0
            slow[k] += (R[t, k] - slow[k]) / min(t + 2.0, 50.0)
            queue[k] = min(max(queue[k] + arrival - R[t, k], 0.0), 200.0)
    return R, B, X, M
