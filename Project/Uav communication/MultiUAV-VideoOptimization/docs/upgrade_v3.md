# Upgrade v3: what changed and how to check it

C3 (`inner_c3.py`) and C5 (`link.py`, `channel_a2g.py`) are unchanged.

## The scheduler
| Part | v2 | v3 |
|---|---|---|
| C1 | RBs by expected ladder rate; link picks the highest MCS | RBs, video rate and MCS chosen together: lowest-risk MCS that still carries the chosen video rate |
| C2 | One predictor per channel | One predictor trained on four channel/placement types, 128 episodes, 5 runs |
| C4 | Price 0.03, mission weights | Price 0.065; also counts blocks waiting for retransmission |
| Learned priorities | On | Off by default: at equal outage they give the same quality as fixed settings |
| C3 stage | On | Off by default: behind this allocator it lowers quality by 0.75. Still used in the baselines |

Fixed settings are in `DEFAULT` in `uav_opt/upgrade/fastsim.py`.

## Files
- `uav_opt/upgrade/kernels.py` all compiled code (one file on purpose, see its header)
- `uav_opt/upgrade/online.py` scheduler for the original evaluation loop; `fastsim.py` compiled evaluation; `worlds.py` placements and channels; `robust_train.py` policy training
- `run_v3_train.py`, `run_v3_eval.py`, `run_v3_tables.py`, `run_v3_figures.py`, `run_v3_timing.py`, `check_v3.py`, `test_v3.py`
- `results/upgrade_v3/` CSV per experiment, `paired_tests.csv`, `ckpt/`, `figures/`

## Commands
```
python check_v3.py
python -m pytest test_v3.py -q
python run_v3_eval.py --quick
python run_v3_eval.py
python run_v3_tables.py
python run_v3_figures.py
python run_v3_timing.py
```
To retrain, delete `results/upgrade_v3/ckpt/*.pkl` and run `python run_v3_train.py`.

## Seeds
Policy training 200000+, predictor training 20042-60197 (run seed + 20000), tuning and validation 5001-5032, main test 40001-45060, confirmation 80001-80100.

The predictor of run 20056 was trained on seeds 40056-40183, which overlap 45 of the 100 main test seeds. Its quality relative to the other four runs is -0.026 on the clean seeds and -0.021 on the overlapping ones (outage +0.01 and -0.03 points), so the effect is negligible. The confirmation part (`--only confirm`) has no overlap and gives the same gains.

## Baseline tuning (seeds 5001-5008, ring and random placements)
Exponent 0.5-2 (PF) or 0.7-1.5 (M-LWDF, EXP/PF); RB limit 3, 4, 5, 6, none; update per TTI or per RB; no weights, theta, theta with mission^0.5, theta with mission; Max-Weight arrival rate 0.5-2 Mbps. 680 combinations; objective 0.5 quality + 0.5 weighted quality - 0.08 outage(%).
