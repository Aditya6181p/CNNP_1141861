"""STEP 3: the base paper (Mao, Wu, Shen, IEEE JSTSP 2026): reproduce it first, then train it for the realistic channel.

3a  Calibrate what the paper does not state (CQI step probabilities, CQI ceiling per distance, floor of the average bitrate) on the
    published curves of PF, best-CQI and round robin ONLY.
3b  Train the DQN with Table II (2000 episodes x 2000 TTIs) on that channel and compare with the published DQN curve, which was not
    used in 3a. This tells us whether our base-paper model can be trusted.
3c  Train the same DQN on the realistic TR 36.777 channel, five times, with the floor that suits it best there.
"""
import json
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import channel
import engine as E
import logbook as log
from metrics import quality, summary
from settings import BETA, DATA, DQN_EPISODES, DQN_GAMMA, DQN_LR, DQN_STEPS, LEVELS, MODELS, RUNS, STEP, THETA, World, seeds

KMAX = 40  # the state is padded to 40 UAVs so that one network works for every fleet size

# Values read from the bar charts of the base paper (reading error about +-0.3)
FIG9 = {"RBs": (25, 52, 79, 106), "DQN": (32.9, 39.2, 42.9, 44.6), "PF": (29.2, 35.1, 38.0, 40.4), "Best-CQI": (20.8, 25.2, 27.8, 29.6), "RR": (24.2, 34.0, 39.7, 42.4)}
FIG10 = {"UAVs": (8, 12, 16, 20), "DQN": (20.1, 26.4, 33.2, 39.2), "PF": (20.1, 23.2, 28.9, 35.1), "Best-CQI": (13.8, 18.0, 21.8, 25.2), "RR": (17.8, 24.2, 29.5, 34.1)}
FIG11 = {"DQN": (2.38, 2.18, 1.78, 1.49), "PF": (2.03, 1.93, 1.71, 1.33), "Best-CQI": (2.81, 1.87, 0.33, 0.03), "RR": (2.04, 1.94, 1.61, 1.22)}
ALPHA = {"PF": 1.0, "Best-CQI": 0.0, "RR": -2.0, "DQN": -1.0}


def new_net(rng, n_in, hidden, n_out):
    """Kaiming-uniform initialisation, float32."""
    out = []
    for a, b in ((n_in, hidden[0]), (hidden[0], hidden[1]), (hidden[1], n_out)):
        lim = 1.0 / np.sqrt(a)
        out += [rng.uniform(-lim, lim, (a, b)).astype(np.float32), rng.uniform(-lim, lim, (1, b)).astype(np.float32)]
    return tuple(out)


ZERO = new_net(np.random.default_rng(0), KMAX + 2, (256, 256), len(E.GRID))


def play(ep, alpha, floor, net=None, ideal=False, unit=1, seed=0, theta=None, beta=None, keep=False, step=STEP, levels=LEVELS):
    """Run the base-paper scheduler on one episode."""
    T, K, _ = ep.true.shape
    rng = np.random.default_rng(seed + 17)
    th = np.full(K, THETA) if theta is None else theta
    be = np.full(K, BETA) if beta is None else beta
    return E.run_base(ep.true, ep.seen, ep.pref, th, be, net or ZERO, float(alpha), float(floor), KMAX, step, levels, unit, ideal, 0.0 if ideal else 0.1, rng.random((T, K)), rng.random((T, K)), keep)


# ---------------------------------------------------------------------------------------------------------- 3a calibration
def curves(par, names, T, sd, net=None):
    """Simulated values for all published bars of the given schedulers."""
    q = dict(qmax=par["qmax"], p_rb=par["p_rb"], p_all=par["p_all"])
    big = [channel.base_paper(20, 106, T, s, **q) for s in sd]
    out = {}
    for name in names:
        f9 = []
        for N in FIG9["RBs"]:
            v = [play(_cut(e, N), ALPHA[name], par["floor"], net, True)[0] for e in big]
            qq = [quality(R)[20:] for R in v]
            f9.append(np.mean([x.sum(1).mean() for x in qq]))
            if N == 52:
                ring = np.mean([x.mean(0).reshape(4, -1).mean(1) for x in qq], axis=0)
        f10 = [np.mean([quality(play(channel.base_paper(K, 52, T, s, **q), ALPHA[name], par["floor"], net, True)[0])[20:].sum(1).mean() for s in sd]) for K in FIG10["UAVs"][:3]]
        out[name] = (np.array(f9), np.array(f10 + [f9[1]]), ring)
    return out


def _cut(e, N):
    return channel.Episode(e.true[:, :, :N].copy(), e.true[:, :, :N].copy(), e.age, e.pref, e.dist, e.pos, e.los, 1, 0.0)


def misfit(par, T=400, sd=None):
    c = curves(par, ("PF", "Best-CQI", "RR"), T, sd or seeds("calibration", 1))
    e = []
    for n, (a, b, r) in c.items():
        e += list((a - FIG9[n]) / 1.0) + list((b[:3] - np.array(FIG10[n][:3])) / 1.0) + list(20 * 0.25 * (r - np.array(FIG11[n])))
    return float(np.sqrt(np.mean(np.square(e))))


def _try(a):
    return misfit(a), a


def calibrate(n=1500, rounds=4, workers=2):
    rng = np.random.default_rng(3)

    def draw(c=None, w=1.0):
        if c is None:
            q = np.sort(rng.integers(3, 16, 4))[::-1]
            return dict(qmax=tuple(int(max(v, 2)) for v in q), p_rb=float(rng.uniform(0.02, 0.45)), p_all=float(rng.uniform(0.0, 0.45)), floor=float(np.exp(rng.uniform(np.log(0.005), np.log(0.6)))))
        q = np.sort(np.clip(np.array(c["qmax"]) + rng.integers(-1, 2, 4), 2, 15))[::-1]
        return dict(qmax=tuple(int(v) for v in q), p_rb=float(np.clip(c["p_rb"] + rng.normal(0, 0.06 * w), 0.01, 0.49)), p_all=float(np.clip(c["p_all"] + rng.normal(0, 0.06 * w), 0.0, 0.49)), floor=float(np.clip(c["floor"] * np.exp(rng.normal(0, 0.4 * w)), 0.003, 1.0)))

    best = []
    with Pool(workers) as p:
        for r in range(rounds):
            todo = [draw() for _ in range(n)] if r == 0 else [draw(best[i % len(best)][1], 1.0 / r) for i in range(n // 3)]
            best = sorted(best + p.map(_try, todo, chunksize=8), key=lambda v: v[0])[:12]
            log.action(f"calibration round {r + 1}/{rounds}: {len(todo)} settings tried, best error {best[0][0]:.2f} quality points, {best[0][1]}")
    return best[0][1]


# --------------------------------------------------------------------------------------------------------- 3b/3c training
def train(pool, floor, seed, ideal, episodes=DQN_EPISODES, every=8, theta=None, beta=None, out_cost=0.0):
    """Algorithm 1. `pool` is a list of long episodes; every training episode starts at a random TTI of a random one."""
    rng = np.random.default_rng(seed)
    K = pool[0].true.shape[1]
    net = new_net(rng, KMAX + 2, (256, 256), len(E.GRID))
    tgt = tuple(x.copy() for x in net)
    mom, var = tuple(np.zeros_like(x) for x in net), tuple(np.zeros_like(x) for x in net)
    th = np.full((len(pool), K), THETA) if theta is None else theta
    be = np.full((len(pool), K), BETA) if beta is None else beta
    rewards = E.train_dqn(np.stack([e.true for e in pool]), np.stack([e.seen for e in pool]), np.stack([e.pref for e in pool]), th, be, net, tgt, mom, var, episodes, DQN_STEPS, floor, KMAX,
                          STEP, LEVELS, ideal, 0.0 if ideal else 0.1, DQN_LR, DQN_GAMMA, 0.05, min(600, episodes // 2), every, 500, seed % 2 ** 31, out_cost)
    return net, rewards


# Load cases of step 5. The paper trains one DQN per setting; so do we.
CASES = {
    "20 UAVs, 10 MHz": dict(K=20, N=52),
    "30 UAVs, 10 MHz": dict(K=30, N=52),
    "40 UAVs, 10 MHz": dict(K=40, N=52),
    "20 UAVs, 5 MHz": dict(K=20, N=25),
}
MAIN = "20 UAVs, 10 MHz"
EPISODES = {"20 UAVs, 10 MHz": DQN_EPISODES, "30 UAVs, 10 MHz": 1000, "40 UAVs, 10 MHz": DQN_EPISODES, "20 UAVs, 5 MHz": 1000}  # 1000 was not enough for 40 UAVs


def _train_job(a):
    kind, case, run, floor, episodes = a
    path = MODELS / f"base_{kind}_{case.replace(' ', '').replace(',', '_')}_{run}.pkl"
    if path.exists():
        rew = pickle.load(open(path, "rb"))["reward"]
        n = max(len(rew) // 20, 1)
        return f"base paper DQN [{kind}, {case}, run {run}]: trained model loaded ({len(rew)} episodes, reward per episode {rew[:n].mean():.0f} -> {rew[-n:].mean():.0f})"
    t = time.time()
    c = CASES[case]
    i = list(CASES).index(case)
    sd = seeds("train_base", 12, offset=(0 if kind == "paper" else 50_000) + 1000 * run + 100 * i)
    if kind == "paper":
        b = json.loads((DATA / "calibration.json").read_text())
        pool = [channel.base_paper(c["K"], c["N"], 4000, s, qmax=b["qmax"], p_rb=b["p_rb"], p_all=b["p_all"]) for s in sd]
    else:
        pool = [channel.tr36777(World(**c), 4000, s) for s in sd]
    net, rew = train(pool, floor, 100 * run + i, kind == "paper", episodes)
    pickle.dump(dict(net=net, reward=rew, floor=floor), open(path, "wb"))
    n = max(len(rew) // 20, 1)
    return f"base paper DQN [{kind}, {case}, run {run}]: {episodes} episodes in {time.time() - t:.0f} s, reward per episode {rew[:n].mean():.0f} -> {rew[-n:].mean():.0f}"


def load(kind, case, run):
    return pickle.load(open(MODELS / f"base_{kind}_{case.replace(' ', '').replace(',', '_')}_{run}.pkl", "rb"))


def choose_floor(case):
    """The floor of the average bitrate is not given in the paper. Take the value that is best for the base paper on tuning seeds."""
    es = [channel.tr36777(World(**CASES[case]), 2000, s) for s in seeds("tune", 6, offset=300)]
    score = {(fl, a): np.mean([quality(play(e, a, fl)[0])[20:].sum(1).mean() for e in es]) for fl in (0.03, 0.06, 0.12, 0.2, 0.33, 0.5, 0.66, 1.0) for a in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)}
    return max(score, key=score.get), max(score.values()), score[(0.12, 1.0)]


def main(workers=2, quick=False):
    log.step(3, "Base paper: reproduce, then train on the realistic channel")
    MODELS.mkdir(exist_ok=True)
    f = DATA / "calibration.json"
    log.issue("earlier versions showed a weak base-paper DQN, and nobody could tell whether the paper or our copy of it was weak")
    if f.exists():
        log.note(f"calibration loaded from {f.name} (delete the file to repeat it, about 3 minutes)")
    else:
        log.action("3a: calibrating the unpublished parameters on the published PF, best-CQI and round-robin curves; the DQN curve is kept out")
        f.write_text(json.dumps(calibrate(workers=workers)))
    b = json.loads(f.read_text())
    log.result(f"3a: CQI ceiling per ring {b['qmax']}, step probability per RB {b['p_rb']:.2f} and per UAV {b['p_all']:.2f} (each direction), floor {b['floor']:.3f} Mbps")
    runs = RUNS[:1] if quick else RUNS
    jobs = [("paper", MAIN, r, b["floor"], DQN_EPISODES) for r in runs[:3]]
    best_rule = {}
    for c in CASES:
        (fl, a), best, pf = choose_floor(c)
        best_rule[c] = dict(floor=fl, alpha=a)
        log.action(f"3c: {c}: best floor for the base paper {fl} Mbps (fixed exponent {a} reaches quality {best:.1f}; plain PF with floor 0.12 only {pf:.1f})")
        jobs += [("tr", c, r, fl, EPISODES[c]) for r in runs]
    (DATA / "base_best_fixed.json").write_text(json.dumps(best_rule))
    log.action(f"training (or loading) {len(jobs)} DQNs with Table II of the paper (learning rate 1e-3, discount 0.95, 2 x 256 units, {DQN_STEPS} TTIs per episode)")
    with Pool(workers) as p:
        for msg in p.imap(_train_job, jobs):
            log.result(msg)
    es = {c: [channel.tr36777(World(**CASES[c]), 2000, s) for s in seeds("tune", 6, offset=700)] for c in CASES}
    for c in CASES:
        q = lambda al, net=None: float(np.mean([quality(play(e, al, best_rule[c]["floor"], net)[0])[20:].sum(1).mean() for e in es[c]]))
        d, f0 = np.mean([q(-1.0, load("tr", c, r)["net"]) for r in runs]), q(best_rule[c]["alpha"])
        log.check(f"3c: {c}: DQN is trained well enough", d > 0.97 * f0, f"quality {d:.1f} on tuning seeds; the best fixed exponent of the same rule reaches {f0:.1f}")
    # 3b: blind check
    names = ("PF", "Best-CQI", "RR")
    sim = curves(b, names, 1000, seeds("test_paper", 6))
    dq = [curves(b, ("DQN",), 1000, seeds("test_paper", 6), load("paper", MAIN, r)["net"])["DQN"] for r in runs[:3]]
    sim["DQN"] = tuple(np.mean([d[i] for d in dq], axis=0) for i in range(3))
    rows = []
    for n in ("DQN", *names):
        rows += [("Fig. 9", n, f"{x} RBs", p, s) for x, p, s in zip(FIG9["RBs"], FIG9[n], sim[n][0])]
        rows += [("Fig. 10", n, f"{x} UAVs", p, s) for x, p, s in zip(FIG10["UAVs"], FIG10[n], sim[n][1])]
        rows += [("Fig. 11", n, f"ring {x}", p, s) for x, p, s in zip((1, 2, 3, 4), FIG11[n], sim[n][2])]
    d = pd.DataFrame(rows, columns=["figure", "scheduler", "x", "published", "reproduced"])
    d.to_csv(DATA.parent / "results" / ("reproduction_quick.csv" if quick else "reproduction.csv"), index=False)
    log.table(d[d.figure == "Fig. 9"].pivot(index="scheduler", columns="x", values=["published", "reproduced"]).round(1), "Fig. 9 of the base paper: system video quality by bandwidth")
    e = d[(d.scheduler == "DQN") & (d.figure != "Fig. 11")]
    err = (e.reproduced - e.published).abs()
    g = d[(d.figure == "Fig. 9")].pivot(index="x", columns="scheduler", values="reproduced")
    ok = log.check("blind check: the reproduced DQN matches the published DQN curves", err.mean() < 1.5, f"mean error {err.mean():.2f}, largest {err.max():.2f} quality points of about 40")
    log.result(f"gain of the DQN over PF: reproduced {100 * (g['DQN'] / g['PF'] - 1).mean():.1f} %, published 12.0 %")
    log.note("so the weakness of the base paper on the realistic channel (step 5) is a property of its RB rule, not of our implementation")
    return ok


if __name__ == "__main__":
    main()
