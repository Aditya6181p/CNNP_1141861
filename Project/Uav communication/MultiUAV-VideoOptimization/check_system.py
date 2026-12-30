"""Check the system yourself: verifies the guarantees and prints the metrics of every method on channels you choose.

    python check_system.py                      # two channel seeds, about a minute
    python check_system.py --seeds 1 2 3 4      # any other seeds
    python check_system.py --channel fast       # c5 (default), fast (physical Doppler) or umaav (3GPP aerial path loss)
    python check_system.py --uavs 32 --rbs 52 --delay 4
"""
import argparse
import hashlib
import os
from dataclasses import replace

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

from run_upgrade_eval import NEW, ROOT, config, row, run
from uav_opt.upgrade.channels import VariantChannel

FROZEN = {"inner_c3.py": "c8793e2471b2e5d46bf061051018c95b", "link.py": "91df60e00a83d8c6b5264959f4f30499", "channel_a2g.py": "4c5fca5c267275ebb58fadce0efd2432"}
METHODS = [("Base Paper (DQN)", "Base paper (DQN)"), ("PF + C3 Repair", "PF + C3"), ("Previous (Attention-PPO)", "Previous C1-C5"), (NEW, "UPGRADED C1-C5"), (f"{NEW}|reliable", "UPGRADED, 3% BLER target")]
PARTS = [("no_c1", "C1 per-UAV allocation"), ("no_c2", "C2 per-block forecast"), ("no_c3", "C3 repair"), ("no_c4", "C4 outage price + classes"), ("no_olla", "C5 link adaptation")]
COLS = {"quality": "quality", "weighted_qoe": "weighted QoE", "outage": "outage %", "outage_worst": "worst UAV outage %", "bler": "block errors %", "jain": "fairness", "aoi": "age ms", "ms": "ms/TTI"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--channel", choices=("c5", "fast", "umaav"), default="c5")
    ap.add_argument("--uavs", type=int, default=20)
    ap.add_argument("--rbs", type=int, default=52)
    ap.add_argument("--delay", type=int, default=2)
    a = ap.parse_args()
    if a.uavs > 24:
        print("Note: the DQN was built for at most 24 UAVs; larger fleets are outside every method's training range.")
    chan = {"c5": {}, "fast": {"fading": "jakes"}, "umaav": {"pathloss": "umaav"}}[a.channel]
    cfg = replace(config(), cqi_delay_ttis=a.delay)
    eps = [VariantChannel(cfg, **chan).generate(K=a.uavs, N=a.rbs, T=300, seed=s) for s in a.seeds]
    run(NEW, eps[0], cfg, 42, a.channel == "fast")  # compile once so the timing below is fair

    def score(name):
        return pd.DataFrame([row(run(name, ep, cfg, 42, a.channel == "fast"), theta=ep.theta_k) for ep in eps]).mean()

    table = {label: score(name) for name, label in METHODS}
    t = pd.DataFrame(table).T[list(COLS)].rename(columns=COLS)
    print(f"\nMETRICS  ({a.uavs} UAVs, {a.rbs} RBs, delay {a.delay} TTIs, {a.channel} channel, seeds {a.seeds})\n")
    print(t.round(2).to_string())

    new = table["UPGRADED C1-C5"]
    print("\nWHAT EACH PART DOES  (change when it is switched off)\n")
    for var, label in PARTS:
        x = score(f"{NEW}|{var}")
        print(f"  without {label:28s} quality {x.quality - new.quality:+6.2f}   weighted QoE {x.weighted_qoe - new.weighted_qoe:+6.2f}   outage {x.outage - new.outage:+6.1f} points")

    limit = max(4, min(12, -(-3 * a.rbs // (2 * a.uavs))))
    checks = [(f"{f} is the original file", hashlib.md5((ROOT / "uav_opt" / f).read_bytes()).hexdigest() == h) for f, h in FROZEN.items()]
    checks += [(f"no UAV gets more than {limit} RBs", new.max_rb <= limit),
               ("outage below PF + C3", new.outage < table["PF + C3"].outage),
               ("outage below previous C1-C5", new.outage < table["Previous C1-C5"].outage),
               ("quality above base-paper DQN", new.quality > table["Base paper (DQN)"].quality),
               ("weighted QoE above PF + C3", new.weighted_qoe > table["PF + C3"].weighted_qoe)]
    print("\nCHECKS\n")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


if __name__ == "__main__":
    main()
