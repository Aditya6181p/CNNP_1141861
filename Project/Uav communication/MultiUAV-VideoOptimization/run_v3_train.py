"""Train the v3 models: one mixed-channel predictor and one robust policy per training run.

    python run_v3_train.py                 all five runs and the ablation policies (about 1-2 h on a laptop)
    python run_v3_train.py --quick         one run, main policy only
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import torch

from uav_opt.upgrade.predictor import train_per_rb_predictor
from uav_opt.upgrade.robust_train import train
from uav_opt.upgrade.worlds import mixed_world

OUT = Path(__file__).resolve().parent / "results" / "upgrade_v3" / "ckpt"
RUNS = (42, 10049, 20056, 30063, 40070)
KINDS = {"policy": {}}


def make_config():
    from run_upgrade_eval import config
    return config()


def predictor_job(seed):
    path = OUT / f"predictor_{seed}.pkl"
    if not path.exists():
        torch.set_num_threads(1)
        t = time.time()
        net, curve = train_per_rb_predictor(make_config(), seed, episodes=128, epochs=14, simulator=mixed_world)
        net._np = None
        pickle.dump((net, curve), open(path, "wb"))
        print(f"predictor {seed}: {time.time() - t:.0f} s", flush=True)


def policy_job(task):
    kind, seed, gens = task
    path = OUT / f"{kind}_{seed}.pkl"
    if not path.exists():
        torch.set_num_threads(1)
        t = time.time()
        net = pickle.load(open(OUT / f"predictor_{seed}.pkl", "rb"))[0]
        vec, hist = train(make_config(), net, seed, generations=gens, **KINDS[kind])
        pickle.dump((vec, hist), open(path, "wb"))
        print(f"{kind} {seed}: {hist[0]['val_objective']:.3f} -> {max(h['val_objective'] for h in hist):.3f}, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--quick", action="store_true")
    a.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    a.add_argument("--generations", type=int, default=60)
    a = a.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs, kinds = (RUNS[:1], ["policy"]) if a.quick else (RUNS, list(KINDS))
    with Pool(a.workers) as p:
        p.map(predictor_job, runs, chunksize=1)
        p.map(policy_job, [(k, s, a.generations) for k in kinds for s in runs], chunksize=1)
