# Upgraded C1, C2 and C4 (C3 and C5 code unchanged)

New code is in `uav_opt/upgrade/`. `schedulers.py` has one extra mode, `Upgraded (C1-C5)`, and its DQN + C3 mode now respects `enable_repair`.
Results of this version are in `results/upgrade_v2/`. `results/upgrade_final/` is the earlier version; its checkpoints do not fit the current code.

    python -m pip install -U numba pyarrow
    python -m pytest -q                       # tests
    python check_system.py                    # metrics, effect of C1..C5, PASS/FAIL checks
    python check_system.py --channel fast     # physical Doppler; also: umaav
    python run_upgrade_eval.py --workers 4    # all tables (CSV)
    python run_upgrade_figures.py             # all figures
    python run_upgrade_tables.py              # LaTeX tables + figures into paper/
    python run_upgrade_train.py --workers 4   # trains only what is missing in results/upgrade_v2/ckpt

## Review tasks

| Task | Result | Where |
|---|---|---|
| T1 same weight for every UAV? | No. Exponent 1.13 -> 0.77, outage price 0.010 -> 0.070 from near to far. Averaging the outputs raises outage by 2.1 points | `t1_policy_outputs.csv` |
| T2 C1 where PF is not optimal | Priority classes: weighted QoE 45.35 vs 44.37 for PF + C3 with the same class weights. Explicit minimum-rate terms were tried twice and gave no gain | `raw_runs.csv`, `class_weights` |
| T3 C2 on a channel with more memory | New channel `upgrade/channels.py`. Error -23 % vs last report (C5 channel: -7 %), outage 29.9 -> 25.5 % | `c2_prediction.csv`, `fast_fading` |
| T4 error and oracle ceiling | Oracle channel: +1.54 quality, -2.9 points of outage | `oracle` |
| T5 wider content classes | theta alone adds 0.02 / 0.20 / 0.43 quality at spread 1 / 2 / 3. No real footage was available to fit theta | `content` |
| T6 signalling | No extra downlink; 3 values per UAV only if the policy runs in a separate controller | paper, Complexity and Signaling |
| T7 why RR beats PF | PF keeps one weight for the whole TTI, so one UAV takes 89 % of the band. Updating it per RB: outage 89.9 -> 4.2 % | `umaav` |
| T8 comparison with Mao et al. | DQN gain over PF 10.9 % vs 11.7 % published; levels differ by 4 to 6 units | `t8_reproduction.csv` |
| T9 paper | `paper/main.tex`, `paper/main.pdf` | |

Two statements of the review do not match this code: neighbouring RBs are correlated in `channel_a2g.py` (0.2/0.6/0.2 kernel),
and removing the x0.25 Doppler factor makes the channel change faster, so the last report gets worse, not better.

## Tested and not kept

Skipping C2 at zero delay (no gain), online outage price (option `online_price`; helps outage only for large fleets), minimum-rate terms, a second allocation sweep.
