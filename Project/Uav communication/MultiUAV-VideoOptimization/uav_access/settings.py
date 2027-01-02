"""All settings in one place. Every number that a reviewer may ask about is here, with its source."""
from dataclasses import dataclass, replace  # noqa: F401
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODELS = ROOT / "models"
DATA = ROOT / "data"


@dataclass(frozen=True)
class World:
    """Main scenario: 5G uplink of a 3GPP urban macro cell with aerial UEs (TR 36.777 UMa-AV)."""
    K: int = 20                 # UAVs
    N: int = 52                 # RBs of 180 kHz (10 MHz, 15 kHz subcarriers), base paper Table II
    speed: float = 12.0         # m/s. Used for BOTH position and Doppler (issue 1)
    fc_ghz: float = 3.5
    height: float = 100.0       # m, +- 15 m per UAV
    r_min: float = 200.0
    r_max: float = 1700.0
    rings: bool = False         # True: 400/800/1200/1600 m as in the base paper
    p_max_dbm: float = 23.0     # UE power class 3
    p0_dbm: float = -80.0       # open-loop power control target per RB (TS 38.213)
    pl_alpha: float = 0.8       # fractional path-loss compensation
    noise_figure: float = 5.0   # BS receiver
    iot_db: float = 5.0         # mean uplink interference over thermal from other cells
    iot_std: float = 2.0
    srs_period: int = 5         # TTIs between two soundings of one UAV
    srs_delay: int = 2          # TTIs from sounding to use in the scheduler
    unit: int = 1               # RBs per scheduling unit (1 = base paper; 4 = NR allocation type 0 with 52 RBs)


# Video model of the base paper
STEP, LEVELS, T0 = 0.33, 30, 10          # ladder 0.33 ... 9.9 Mbps, 10-TTI quality window
THETA, BETA = 0.976, 143.2
MISSION = (0.7, 1.0, 2.0)                # operator priority classes, drawn at random and independent of content

# Training of the base paper (Table II)
DQN_EPISODES, DQN_STEPS, DQN_LR, DQN_GAMMA = 2000, 2000, 1e-3, 0.95
RUNS = (1, 2, 3, 4, 5)                   # independent training runs of both models

# Seed ranges. seeds() below refuses any overlap (issue 9).
SEEDS = {
    "calibration": (1_000_000, 1000),    # base-paper reproduction
    "train_base": (2_000_000, 100_000),
    "train_forecast": (3_000_000, 100_000),
    "tune": (4_000_000, 1000),           # choices of settings
    "test": (5_000_000, 1000),           # used by earlier versions
    "test_paper": (6_000_000, 1000),
    "demo": (7_000_000, 1000),
    "test_final": (8_000_000, 2000),     # NEW: used once, for the numbers in the paper (the old test seeds had been looked at)
}


def seeds(name: str, n: int, offset: int = 0):
    ranges = sorted((a, a + m, k) for k, (a, m) in SEEDS.items())
    for (_, hi, k1), (lo, _, k2) in zip(ranges, ranges[1:]):
        if hi > lo:
            raise ValueError(f"seed ranges {k1} and {k2} overlap")
    start, size = SEEDS[name]
    if offset + n > size:
        raise ValueError(f"{name}: only {size} seeds reserved")
    return list(range(start + offset, start + offset + n))
