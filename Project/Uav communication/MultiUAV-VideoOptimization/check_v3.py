"""Quick check that the v3 system is installed correctly and reproduces the stored results: python check_v3.py  (about 2 minutes)"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ok = True


def check(name, good, info=""):
    global ok
    ok &= bool(good)
    print(("PASS  " if good else "FAIL  ") + name + (f"   {info}" if info else ""), flush=True)


if __name__ == "__main__":
    for f, h in {"inner_c3.py": "c8793e2471b2e5d46bf061051018c95b", "link.py": "91df60e00a83d8c6b5264959f4f30499", "channel_a2g.py": "4c5fca5c267275ebb58fadce0efd2432"}.items():
        check(f"{f} (C3 / C5) unchanged", hashlib.md5((ROOT / "uav_opt" / f).read_bytes()).hexdigest() == h)
    try:
        import numba
        check("numba installed", True, numba.__version__)
    except ImportError:
        check("numba installed", False, "run: pip install numba   (without it everything is about 100 times slower)")
        sys.exit(1)
    from run_v3_eval import BASELINES, OUT, RUNS, episode, load, make_config
    from uav_opt.schedulers import evaluate_scheduler
    from uav_opt.upgrade.fastsim import run
    from uav_opt.upgrade.online import OnlineScheduler
    cfg = make_config()
    ep, th, bt, ms = episode(cfg, "random", 40001)
    net = load("predictor", RUNS[0])
    new = run(ep, th, bt, ms, forecast=net.predict_episode(ep))
    old = evaluate_scheduler(ep, "Upgraded (C1-C5)", cfg, controller=OnlineScheduler(cfg, net))
    check("compiled loop equals the original loop", np.abs(old["R_v_hist"] - new["R"]).max() < 1e-9)
    check("no RB is given twice", old["x_hist"].sum(axis=1).max() <= 1)
    check("RB limit respected", old["x_hist"].sum(axis=2).max() <= 4)
    s = pd.read_csv(OUT / "main.csv")
    s = s[(s.method == "Upgraded v3") & (s.seed == 40001) & (s.run == RUNS[0])].iloc[0]
    check("stored result reproduced", abs(s.quality - new["quality"]) < 0.05 and abs(s.outage - new["outage"]) < 0.5, f"quality {new['quality']:.3f} (stored {s.quality:.3f}), outage {new['outage']:.2f} % (stored {s.outage:.2f} %)")
    b = run(ep, th, bt, ms, **BASELINES["Best fixed priority"])
    check("better than the best fixed priority on this placement", new["quality"] > b["quality"] and new["outage"] < b["outage"], f"quality {b['quality']:.2f}, outage {b['outage']:.1f} %")
    print("\nAll checks passed." if ok else "\nSome checks failed.")
    sys.exit(not ok)
