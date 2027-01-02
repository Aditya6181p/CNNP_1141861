"""STEP 5: tune every rung of the ablation and every baseline with the same search, the same seeds and the same objective.

An ablation that only switches a part off, with settings tuned for the full model, makes the parts look more useful than they are.
Here each variant gets its own search. The result is written to data/variants.json; test seeds are never touched.
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import channel
import logbook as log
import step4_upgraded as up
from metrics import summary
from settings import DATA, MISSION, OUT, World, seeds

WORLDS = (World(), World(K=40), World(N=25), World(K=12), World(iot_db=10.0))
OFF = dict(rule="pf", update=False, share=99, safe=False, use_net=False, price=0.0, late=0.0, z=0.0, eta=0.0, guard=0.0, pmin=0.0, bonus=0.0)

SPACE = {  # name: (kind, low, high) or a list of choices
    "alpha": ("lin", 0.0, 2.0), "floor": ("log", 0.03, 1.5), "share": [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0], "late": ("lin", 0.0, 0.6), "z": ("lin", -1.0, 4.0), "pmin": [0.0, 0.2, 0.4, 0.5, 0.6, 0.7],
    "bonus": ("log", 0.1, 10.0), "price": ("log", 0.005, 0.15), "eta": [0.25, 0.5, 0.75, 1.0], "guard": ("lin", 0.0, 1.0),
}
MCS_KEYS = ("late", "z", "pmin")

# name: (parent whose best setting starts the search, what is switched on, what is searched)
LADDER = {
    "best fixed exponent": (None, {}, ("alpha", "floor")),
    "+ RB limit": ("best fixed exponent", dict(share=1.5), ("alpha", "floor", "share")),
    "+ update within the TTI": ("+ RB limit", dict(update=True), ("alpha", "floor", "share")),
    "+ safe MCS": ("+ update within the TTI", dict(safe=True), ("alpha", "floor", "share", *MCS_KEYS)),
    "+ forecast": ("+ safe MCS", dict(use_net=True), ("alpha", "floor", "share", *MCS_KEYS)),
    "+ price": ("+ forecast", dict(price=0.02, bonus=0.3), ("alpha", "floor", "share", *MCS_KEYS, "price", "bonus")),
    "+ weights": ("+ price", dict(eta=0.5, guard=0.2), ("alpha", "floor", "share", *MCS_KEYS, "price", "bonus", "eta", "guard")),
}
FULL_KEYS = ("share", *MCS_KEYS, "price", "eta", "guard")
JOINT = {
    "joint allocation (full)": (None, dict(rule=None, safe=True, use_net=True, update=True, share=1.5, price=0.0445, late=0.4271, z=3.0, eta=0.5, guard=0.3943), FULL_KEYS),
    "full without safe MCS": ("joint allocation (full)", dict(safe=False), FULL_KEYS),
    "full without forecast": ("joint allocation (full)", dict(use_net=False), FULL_KEYS),
    "full without price": ("joint allocation (full)", dict(price=0.0), tuple(k for k in FULL_KEYS if k != "price")),
    "full without weights": ("joint allocation (full)", dict(eta=0.0, guard=0.0), tuple(k for k in FULL_KEYS if k not in ("eta", "guard"))),
}
TOOLS = dict(share=1.5, update=True, safe=True, use_net=True)
BASELINES = {
    "Proportional fair": (None, dict(alpha=1.0, long=True), ("floor",)),
    "Proportional fair + tools": ("Proportional fair", TOOLS, ("floor", "share", *MCS_KEYS)),
    "Max-weight + tools": (None, dict(rule="maxweight", **TOOLS), ("share", *MCS_KEYS)),
    "Round robin + tools": (None, dict(rule="rr", **TOOLS), ("share", *MCS_KEYS)),
    "Deadline first + tools": (None, dict(rule="deadline", alpha=1.0, floor=0.3, **TOOLS), ("floor", "share", *MCS_KEYS)),
}
PLAIN = {"Max-weight": dict(rule="maxweight"), "Round robin": dict(rule="rr"), "Deadline first": dict(rule="deadline", alpha=1.0, floor=0.3)}  # as published: nothing to tune


def objective(r, K):
    """Fixed before tuning: quality and mission-weighted quality in equal parts (per 20 UAVs), minus delivery gaps, stalls and block errors."""
    return 0.5 * (r["quality"] + r["weighted"]) * 20 / K - 0.08 * r["gap"] - 0.5 * r["stall"] - 0.05 * r["bler"]


_EPS, _M = [], {}


def _load():
    for i, w in enumerate(WORLDS):
        for s in seeds("tune", 3, offset=500 + 10 * i):
            _EPS.append((channel.tr36777(w, 2500, s), np.random.default_rng(s).choice(MISSION, w.K)))
    _M["m"] = up.load(1)


def _score(kw):
    out = []
    for e, ms in _EPS:
        R, X, B, _, _ = up.play(e, _M["m"], ms, **kw)
        out.append(objective(summary(R, X, B, mission=ms), R.shape[1]))
    return float(np.mean(out))


def _draw(rng, keys, start, around):
    kw = dict(start)
    for k in keys:
        sp = SPACE[k]
        if isinstance(sp, list):
            if not around or rng.random() < 0.3:
                kw[k] = float(rng.choice(sp))
        elif around:
            a, b = sp[1], sp[2]
            x = start[k]
            kw[k] = float(np.clip(x * np.exp(rng.normal(0, 0.35)) if sp[0] == "log" else x + rng.normal(0, 0.12) * (b - a), a, b))
        else:
            kw[k] = float(np.exp(rng.uniform(np.log(sp[1]), np.log(sp[2]))) if sp[0] == "log" else rng.uniform(sp[1], sp[2]))
    return kw


def search(pool, name, start, keys, trials, rng):
    """Start setting, wide random draws, then two rounds around the best."""
    best, hist = (pool.map(_score, [start])[0], start), []
    n = trials // 3
    for wide in (True, False, False):
        cand = [_draw(rng, keys, best[1], not wide) for _ in range(n)]
        for v, kw in zip(pool.map(_score, cand, chunksize=1), cand):
            hist.append(dict(variant=name, objective=v, **{k: kw[k] for k in keys}))
            if v > best[0]:
                best = (v, kw)
    return best, hist


def main(workers=2, trials=30):
    f = DATA / "variants.json"
    done = json.loads(f.read_text()) if f.exists() else {}
    rng = np.random.default_rng(21)
    log.step(5, "Tune every ablation rung and every baseline with the same search")
    with Pool(workers, _load) as pool:
        for group in (JOINT, LADDER, BASELINES):
            for name, (parent, on, keys) in group.items():
                if name in done:
                    continue
                start = {**OFF, "alpha": 0.25, "floor": 0.5, **(done[parent]["setting"] if parent else {}), **on}
                t = trials if len(keys) > 2 else trials // 2 // 3 * 3
                (v, kw), hist = search(pool, name, start, keys, t, rng)
                done[name] = dict(setting=kw, objective=v)
                f.write_text(json.dumps(done, indent=1))
                pd.DataFrame(hist).to_csv(OUT / "tuning.csv", mode="a", index=False, header=False)
                log.action(f"{name}: objective {v:.2f} with { {k: round(kw[k], 3) for k in keys} }")
        for name, on in PLAIN.items():
            done.setdefault(name, dict(setting={**OFF, "alpha": 0.25, "floor": 0.5, **on}))
    f.write_text(json.dumps(done, indent=1))
    return True


if __name__ == "__main__":
    main()
