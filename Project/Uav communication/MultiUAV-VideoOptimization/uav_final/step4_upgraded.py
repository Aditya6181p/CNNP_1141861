"""STEP 4: the upgraded model. Three contributions, trained and tuned on their own seeds.

  Contribution 1  joint choice of RBs, video bitrate and MCS by the bitrate that will be DELIVERED   (engine.allocate, engine.utility)
  Contribution 2  forecast of every RB at transmission time, with its uncertainty                    (engine.forecast)
  Contribution 3  a price on intervals without delivery, and mission weights                         (price, eta)

4a  Train the forecast network (torch), then export the weights to the compiled engine.
4b  Fit the four constants of the success model: how likely is a block to arrive, given the forecast and its uncertainty?
4c  Choose the allocator settings on the tuning seeds.
"""
import math
import pickle

import numpy as np
import pandas as pd
from numba import njit

import channel
import engine as E
import logbook as log
from metrics import summary
from settings import BETA, LEVELS, MODELS, STEP, THETA, World, seeds

FIT0 = np.array([0.74, 0.106, 2.073, 0.59])
DEFAULT = dict(price=0.065, late=0.15, z=1.5, eta=0.5, guard=0.0, share=1.5, sweep=True)


# ----------------------------------------------------------------------------------------------------------- 4a forecast
@njit(cache=True)
def _collect(q_true, q_seen, age, pref, every, start):
    T, K, N = q_true.shape
    hist = np.zeros((K, E.HIST, N), np.float32)
    new, com, fresh = np.ones(K, np.bool_), np.zeros((E.LAGS, N)), np.zeros(K, np.int64)
    m = (T - start) // every
    X = np.empty((m * K * N, E.F_IN), np.float32)
    y, last = np.empty(m * K * N, np.float32), np.empty(m * K * N, np.float32)
    i = 0
    for t in range(T):
        E.receive(t, hist, com, fresh, q_seen[t], age, new)
        if t >= start and (t - start) % every == 0 and i < m:
            a = i * K * N
            X[a:a + K * N] = E.forecast_inputs(hist, age[t], pref[t], com, fresh)
            for k in range(K):
                for n in range(N):
                    y[a + k * N + n] = E.SE[q_true[t, k, n]]
                    last[a + k * N + n] = hist[k, 0, n]
            i += 1
    return X, y, last


def random_world(rng):
    """Training conditions are varied so that one network covers all of them."""
    return World(K=20, N=52, speed=float(rng.choice([3, 8, 12, 12, 20, 30])), srs_period=int(rng.choice([2, 5, 5, 5, 10])), srs_delay=int(rng.choice([1, 2, 2, 3])),
                 iot_std=float(rng.choice([1, 2, 2, 3])), rings=bool(rng.random() < 0.3))


def train_forecast(run, episodes=160, epochs=16, hidden=32, quiet=False):
    import torch
    from torch import nn
    torch.manual_seed(run)
    torch.set_num_threads(1)
    rng = np.random.default_rng(run)
    sd = seeds("train_forecast", episodes, offset=1000 * run)
    parts = []
    for s in sd:
        e = channel.tr36777(random_world(rng), 160, s)
        X, y, last = _collect(e.true, e.seen, e.age, e.pref, 7, 20)
        pick = rng.choice(len(y), 6000, replace=False)
        parts.append((X[pick], y[pick], last[pick]))
    X, y, last = (torch.from_numpy(np.concatenate(v)) for v in zip(*parts))
    cut = len(y) * 9 // 10
    net = nn.Sequential(nn.Linear(E.F_IN, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    curve = [float(((last[cut:] - y[cut:]) ** 2).mean().sqrt())]
    if not quiet:
        log.action(f"forecast run {run}: {cut} training samples from {episodes} channels; error when the last sounding is simply reused: {curve[0]:.3f} bit/s/Hz")
    for ep in range(epochs):
        for b in torch.randperm(cut).split(2048):
            o = net(X[b])
            mu, ls = last[b] + o[:, 0], o[:, 1].clamp(-3.5, 1.0)
            err = (y[b] - mu) ** 2
            loss = err.mean() + 0.1 * (ls + err.detach() / (2 * torch.exp(2 * ls))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        with torch.no_grad():
            curve.append(float(((last[cut:] + net(X[cut:])[:, 0] - y[cut:]) ** 2).mean().sqrt()))
        if not quiet and ep % 4 == 3:
            log.action(f"forecast run {run}: epoch {ep + 1}/{epochs}, validation error {curve[-1]:.3f}")
    out = []
    for m in (net[0], net[2], net[4]):
        out += [np.ascontiguousarray(m.weight.detach().numpy().T).astype(np.float32), m.bias.detach().numpy().reshape(1, -1).astype(np.float32)]
    return tuple(out), curve


# ------------------------------------------------------------------------------------------------------ 4b success model
def fit_success(net, run):
    """Compare predicted and actual block errors on held-out training channels and fit the four constants of engine.utility."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(run + 5)
    rows = []
    for s in seeds("train_forecast", 24, offset=1000 * run + 500):
        w = random_world(rng)
        e = channel.tr36777(w, 200, s)
        X, y, last = _collect(e.true, e.seen, e.age, e.pref, 6, 20)
        K, N = w.K, w.N
        for i in range(len(y) // (K * N)):
            a = slice(i * K * N, (i + 1) * K * N)
            mu, sg = E.forecast(net, X[a], last[a].reshape(K, N))
            tr = y[a].reshape(K, N)
            for k in range(K):
                n = int(rng.integers(1, 5))
                c = rng.permutation(N)[:max(n, N // 3)]
                u = c[np.argsort(-mu[k, c])[:n]]
                m, v, cap = mu[k, u].sum(), (sg[k, u] ** 2).sum(), tr[k, u].sum()
                j = min(max(int(np.searchsorted(E.MCS, m / n)) - 1 - int(rng.integers(-1, 6)), 0), 27)
                o = max(E.MCS[j] * n - cap, 0.0) / max(cap, 0.3)
                rows.append((n, m, v, E.MCS[j] * n, 1 / (1 + math.exp(-4.5 * (o - 0.15))) if o > 1e-6 else 0.0))
    n, m, v, r, bl = np.array(rows).T

    def predict(p):
        sd = np.sqrt(v * (1 + abs(p[0]) * (n - 1))) + 1e-6
        z = (r - m) / sd
        over = (np.maximum(z, 0) + p[3]) * sd / m
        return 1 / ((1 + np.exp(np.clip(p[2] * (p[1] - z), -50, 50))) * (1 + np.exp(-4.5 * (over - 0.15))))

    def nll(p):
        q = np.clip(predict(p), 1e-4, 1 - 1e-4)
        return -(bl * np.log(q) + (1 - bl) * np.log(1 - q)).mean()

    best = minimize(nll, FIT0, method="Nelder-Mead", options=dict(maxiter=600)).x
    best[0] = abs(best[0])
    q = predict(best)
    b = pd.DataFrame(dict(predicted=q, actual=bl)).groupby(pd.cut(q, [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1]), observed=True).mean()
    return best, b


# ------------------------------------------------------------------------------------------------------------ run / tune
def play(ep, model, mission=None, theta=None, beta=None, unit=1, seed=0, keep=False, use_net=True, safe=True, target=0.1, ideal=False, step=STEP, levels=LEVELS, **kw):
    """Run the upgraded scheduler on one episode (same link, same random numbers as the base paper)."""
    T, K, N = ep.true.shape
    use_net = use_net and not ideal
    o = {**DEFAULT, **model.get("setting", {}), **kw}
    rng = np.random.default_rng(seed + 17)
    th = np.full(K, THETA) if theta is None else theta
    ms = np.ones(K) if mission is None else mission
    n_max = max(int(np.clip(math.ceil(o["share"] * N / K), 4, 12)) // unit, 1)
    return E.run_upgraded(ep.true, ep.seen, ep.age, ep.pref, th, ms, model["net"], float(o["price"]), float(o["late"]), float(o["z"]), float(o["eta"]), float(o["guard"]), n_max, bool(o["sweep"]),
                          step, levels, unit, model["fit"], use_net, 2 if ideal else int(safe), 0.0 if ideal else target, ideal, rng.random((T, K)), rng.random((T, K)), keep, int(o.get("rule", 0)), float(o.get("r_alpha", 1.0)), float(o.get("r_bonus", 0.0)))


# -------------------------------------------------------------------------------------------------------- 4c settings
TUNE_WORLDS = (World(), World(K=40), World(N=25), World(K=12))


def objective(r, K):
    """Chosen before tuning: quality and mission-weighted quality in equal parts, minus delivery gaps and stalls."""
    return 0.5 * (r["quality"] + r["weighted"]) * 20 / K - 0.08 * r["gap"] - 0.5 * r["stall"]


_EPS = []


def _load():
    from settings import MISSION
    for i, w in enumerate(TUNE_WORLDS):
        for s in seeds("tune", 3, offset=100 + 10 * i):
            e = channel.tr36777(w, 2500, s)
            _EPS.append((e, np.random.default_rng(s).choice(MISSION, w.K)))


def _score(a):
    model, kw = a
    rows = []
    for e, ms in _EPS:
        R, X, B, _, _ = play(e, model, ms, **kw)
        r = summary(R, X, B, mission=ms)
        r["objective"] = objective(r, R.shape[1])
        for k in ("quality", "weighted"):
            r[k] *= 20 / R.shape[1]
        rows.append(r)
    return {**kw, **pd.DataFrame(rows).mean().to_dict()}


def _draw(rng, around=None):
    if around is None:
        return dict(price=float(np.exp(rng.uniform(np.log(0.01), np.log(0.15)))), late=float(rng.uniform(0.0, 0.5)), z=float(rng.uniform(0.0, 3.0)), eta=float(rng.choice([0.25, 0.5, 0.75])),
                         guard=float(rng.choice([0.0, 0.25, 0.5, 1.0])), share=float(rng.choice([1.5, 2.0, 3.0])), sweep=True)
    a = around
    return dict(price=float(a["price"] * np.exp(rng.normal(0, 0.35))), late=float(np.clip(a["late"] + rng.normal(0, 0.1), 0, 0.8)), z=float(np.clip(a["z"] + rng.normal(0, 0.5), 0, 5)),
                eta=float(a["eta"]), guard=float(max(a["guard"] + rng.normal(0, 0.15), 0)), share=float(a["share"]), sweep=True)


KEYS = ("price", "late", "z", "eta", "guard", "share", "sweep")


def tune(model, trials=40, refine=24, workers=2):
    """Random search, then a local search around the winner. Tuning seeds only."""
    from multiprocessing import Pool
    rng = np.random.default_rng(11)
    with Pool(workers, _load) as p:
        d = pd.DataFrame(p.map(_score, [(model, g) for g in [dict(DEFAULT)] + [_draw(rng) for _ in range(trials)]], chunksize=2))
        best = d.sort_values("objective").iloc[-1]
        log.action(f"4c: {trials} random settings tried, objective {d.objective.iloc[0]:.2f} (start) -> {best.objective:.2f}")
        d = pd.concat([d, pd.DataFrame(p.map(_score, [(model, _draw(rng, best)) for _ in range(refine)], chunksize=2))])
    return d.sort_values("objective", ascending=False)


def load(run):
    return pickle.load(open(MODELS / f"upgraded_{run}.pkl", "rb"))


def _train_job(run):
    path = MODELS / f"forecast_{run}.pkl"
    if not path.exists():
        net, curve = train_forecast(run)
        fit, bins = fit_success(net, run)
        bins = dict(label=[str(i) for i in bins.index], predicted=bins.predicted.tolist(), actual=bins.actual.tolist())  # plain lists load with any pandas version
        pickle.dump(dict(net=net, fit=fit, curve=curve, bins=bins), open(path, "wb"))
    return run


def main(workers=2, quick=False):
    import json
    from multiprocessing import Pool
    from settings import DATA, OUT, RUNS
    log.step(4, "Upgraded model: train the forecast, fit the success model, choose the settings")
    MODELS.mkdir(exist_ok=True)
    runs = RUNS[:1] if quick else RUNS
    log.issue("the base rule gives every RB to the largest weight x CQI. It does not see that (a) the report is old, (b) the bitrate moves in steps of 0.33 Mbps, (c) a block can fail, (d) nine UAVs out of ten get nothing")
    log.fix("forecast every RB with its uncertainty, then choose RBs, bitrate and MCS together by the bitrate that will arrive")
    with Pool(workers) as p:
        p.map(_train_job, runs, chunksize=1)
    parts = [pickle.load(open(MODELS / f"forecast_{r}.pkl", "rb")) for r in runs]
    first, last = np.mean([m["curve"][0] for m in parts]), [m["curve"][-1] for m in parts]
    ok = log.check("4a: the forecast is better than reusing the last sounding", max(last) < 0.9 * first, f"error {first:.3f} -> {np.mean(last):.3f} bit/s/Hz (runs {min(last):.3f} to {max(last):.3f})")
    b = pd.DataFrame(parts[0]["bins"]).set_index("label")
    log.table(b.round(3), "4b: predicted against actual block error rate (run 1)")
    ok &= log.check("4b: predicted error rates are honest", (b.predicted - b.actual).abs().iloc[:-1].max() < 0.04, f"largest gap {(b.predicted - b.actual).abs().iloc[:-1].max():.3f} up to 50 % errors")
    f = DATA / "settings.json"
    if f.exists():
        log.note(f"4c: settings loaded from {f.name} (delete the file to search again, about 15 minutes)")
    else:
        d = tune(parts[0], workers=workers)
        d.to_csv(OUT / "tuning.csv", index=False)
        log.table(d.head(5)[[*KEYS[:-1], "objective", "quality", "weighted", "gap", "stall"]].round(3).reset_index(drop=True), "4c: best settings on the tuning seeds")
        f.write_text(json.dumps({k: (bool(d.iloc[0][k]) if k == "sweep" else round(float(d.iloc[0][k]), 4)) for k in KEYS}))
    setting = json.loads(f.read_text())
    log.result(f"4c: settings used: {setting}")
    for r, m in zip(runs, parts):
        pickle.dump(dict(net=m["net"], fit=m["fit"], setting=setting), open(MODELS / f"upgraded_{r}.pkl", "wb"))
    return ok


if __name__ == "__main__":
    main()
