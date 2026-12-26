"""Train the upgraded C2 predictor and C1 policies (full method and retrained ablations).

    python run_upgrade_train.py --workers 2

Writes results/upgrade_final/ckpt/upgrade_<seed>.pkl. Finished parts are skipped, so the run can be resumed.
"""
import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from uav_opt.config import SimConfig
from uav_opt.upgrade.controller import UpgradeOptions
from uav_opt.upgrade.predictor import train_per_rb_predictor
from uav_opt.upgrade.train import train_policy

OUT = Path(__file__).resolve().parent / "results" / "upgrade_final" / "ckpt"
SEEDS = (42, 10049, 20056)
VARIANTS = {
    "full": UpgradeOptions(),
    "scalar": UpgradeOptions(per_uav=False),
    "no_c2": UpgradeOptions(use_predictor=False),
    "no_c4": UpgradeOptions(use_content=False, use_outage_price=False),
}


def config() -> SimConfig:
    return SimConfig(scenario="a2g", eval_steps=300, num_uavs=20, total_rbs=52)


def job(task):
    import torch
    torch.set_num_threads(1)
    kind, seed = task
    path = OUT / f"{kind}_{seed}.pkl"
    if path.exists():
        return
    t0 = time.time()
    if kind == "predictor":
        res = train_per_rb_predictor(config(), seed)
        res[0]._np = None
    else:
        with open(OUT / f"predictor_{seed}.pkl", "rb") as fh:
            pred = pickle.load(fh)[0]
        res = train_policy(config(), pred, VARIANTS[kind], seed)
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    print(f"{kind:10s} seed {seed:5d} {time.time() - t0:6.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(job, [("predictor", s) for s in SEEDS]))
        list(ex.map(job, [(v, s) for v in VARIANTS for s in SEEDS]))
