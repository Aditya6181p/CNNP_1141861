"""STEP 7: simulation. Runs both models side by side on the same flight, prints what happens, and writes simulation.html to replay it.

    python simulate.py                 20 UAVs, 5 seconds
    python simulate.py --uavs 40 --seconds 8 --seed 7000003
"""
import argparse
import json

import numpy as np
from numba import njit

import channel
import logbook as log
import step3_base_paper as base
import step4_upgraded as up
from metrics import SEGMENT, quality, summary
from settings import DATA, LEVELS, MISSION, OUT, ROOT, STEP, World, seeds
from step2_video import VIEWS

FRAME = 20  # TTIs per picture


@njit(cache=True)
def timeline(R, step, levels, startup=200, headroom=0.85):
    """Same rules as metrics.playback, but keeps the encoder rate, delay and stall state of every TTI."""
    T, K = R.shape
    rate, lag, stall = np.zeros((T, K)), np.zeros((T, K)), np.zeros((T, K), np.bool_)
    made = np.zeros(T + 1)
    for k in range(K):
        r, got, n_play, thr = step, 0.0, 0, 0.0
        for t in range(T):
            if t > 0 and t % 500 == 0:
                target = headroom * thr / 500 - (made[t] - got) / 500
                r = min(max(int(target / step + 1e-9), 1), levels) * step
                thr = 0.0
            made[t + 1] = made[t] + r
            thr += R[t, k]
            got = min(got + R[t, k], made[t + 1])
            if t >= startup:
                if got >= made[n_play + 1] - 1e-9:
                    n_play += 1
                else:
                    stall[t, k] = True
            rate[t, k] = r
            lag[t, k] = t + 1 - n_play
    return rate, lag, stall


def case_name(K, N):
    """The DQN trained for the closest load case."""
    return min(base.CASES, key=lambda c: (base.CASES[c]["N"] != N, abs(base.CASES[c]["K"] - K)))


def main(uavs=20, seconds=5.0, seed=None, rbs=52):
    log.step(8, "Simulation: both models on the same flight")
    T = int(seconds * 1000)
    seed = seeds("demo", 1, offset=3)[0] if seed is None else seed
    ep = channel.tr36777(World(K=uavs, N=rbs), T, seed)
    rng = np.random.default_rng(seed + 1)
    mission, view = rng.choice(MISSION, uavs), rng.integers(0, VIEWS, uavs)
    b, m = base.load("tr", case_name(uavs, rbs), 1), up.load(1)
    log.action(f"{uavs} UAVs, {rbs} RBs, {seconds:.0f} s, seed {seed}; {int(ep.los.sum())} UAVs with line of sight")
    runs = {"base": base.play(ep, -1.0, b["floor"], b["net"], keep=True, seed=seed), "up": up.play(ep, m, mission, keep=True, seed=seed, **json.loads((DATA / "variants.json").read_text())["joint allocation (full)"]["setting"])}
    data = dict(uavs=uavs, rbs=rbs, frame=FRAME, T=T, mission=mission.tolist(), los=ep.los.tolist(), pos=np.round(ep.pos[::FRAME]).astype(int).tolist())
    done = {}
    for name, (R, X, B, _, own) in runs.items():
        rate, lag, stall = timeline(R, STEP, LEVELS)
        q = quality(R)
        n = T // FRAME
        done[name] = (R, q, stall, summary(R, X, B, mission=mission, view=view))
        cut = lambda v: v[:n * FRAME].reshape(n, FRAME, *v.shape[1:])
        data[name] = dict(
            own="".join(chr(35 + int(o)) if o >= 0 else "!" for o in own[:n * FRAME].ravel()).replace("\\", "~"),
            q=np.round(cut(q.sum(axis=1)).mean(axis=1), 1).tolist(), mbps=np.round(cut(R).mean(axis=1), 2).tolist(),
            rate=np.round(rate[::FRAME][:n], 2).tolist(), lag=lag[::FRAME][:n].astype(int).tolist(), stall=cut(stall).any(axis=1).astype(int).tolist(),
            stalled=np.round(100 * np.cumsum(stall.mean(axis=1))[FRAME - 1::FRAME][:n] / (np.arange(1, n + 1) * FRAME), 2).tolist())
    log.log("TIME", "            |        base paper                      |        upgraded")
    log.log("TIME", "   interval | quality  Mbps  served/TTI  stalled UAVs | quality  Mbps  served/TTI  stalled UAVs")
    for t in range(0, T, 500):
        s = slice(t, t + 500)
        cell = [f"{done[k][1][s].sum(axis=1).mean():7.1f} {done[k][0][s].sum(axis=1).mean():5.1f} {(done[k][0][s] > 0).sum(axis=1).mean():11.1f} {int((done[k][2][s].mean(axis=0) > 0.05).sum()):13d}" for k in ("base", "up")]
        log.log("TIME", f"{t:5d}-{t + 500:5d} | {cell[0]} | {cell[1]}")
    a, c = done["base"][3], done["up"][3]
    for k, label in (("quality", "video quality"), ("bitrate", "delivered Mbps"), ("bler", "block errors %"), ("gap", "TTIs without delivery %"), ("stall", "stalled playback %"), ("vmaf", "played VMAF")):
        if k in a:
            log.result(f"{label}: base paper {a[k]:.2f}, upgraded {c[k]:.2f}")
    html = (ROOT / "simulation_template.html").read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    OUT.mkdir(exist_ok=True)
    path = OUT / "simulation.html"
    path.write_text(html, encoding="utf-8")
    log.result(f"replay written to {path} (open it in a browser)")
    return c["quality"] > a["quality"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--uavs", type=int, default=20)
    p.add_argument("--rbs", type=int, default=52)
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    main(a.uavs, a.seconds, a.seed, a.rbs)
