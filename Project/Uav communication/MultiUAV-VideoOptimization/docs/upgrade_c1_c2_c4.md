# Upgraded C1, C2 and C4 (C3 and C5 unchanged)

`inner_c3.py`, `link.py` and `channel_a2g.py` are not modified. `schedulers.py` has one new mode, `Upgraded (C1-C5)`.
The new code is in `uav_opt/upgrade/`.

| Part | Before | Now |
|---|---|---|
| C1 | per-UAV exponent feeding a capped per-RB argmax | per-UAV exponent, outage price and risk level inside an allocator that scores the delivered ladder rate |
| C2 | one wideband CQI shift per UAV | mean and uncertainty of spectral efficiency for every RB |
| C4 | theta weights, soft penalty during training | outage price in every TTI, plus mission weights |

Run (needs `pip install numba`; without numba the code works but is much slower):

    python -m pytest -q
    python run_upgrade_train.py --workers 4     # skips the checkpoints already in results/upgrade_final/ckpt
    python run_upgrade_eval.py --workers 4      # summary.csv, paired_tests.csv, raw_runs.csv, timing.csv
    python run_upgrade_figures.py
    cd paper && latexmk -pdf main.tex

## What the evidence supports (K=20, N=52, 10 channel seeds x 3 training runs)

- Against PF + C3: outage 22.4 -> 9.9 %, quality 42.22 -> 42.84, weighted QoE 43.60 -> 45.37. Same gains on 20 unused seeds.
- Removing C1, C2 or C4 raises outage by 11.1, 2.0 and 18.4 points.
- The learned policy itself gives 2.3 of the C1 outage points; the rest comes from the allocator.

## What it does not support

- C3 has no measurable effect behind the new allocator (it still matters with PF, RR and DQN seeds).
- BLER is higher (7.2 -> 9.4 %) and Jain slightly lower (0.975 -> 0.968). Mean quality is 0.28 higher without C4.
- With zero CQI delay, C2 lowers quality by 0.2.
- 1.6 ms per TTI in Python, above the 1 ms budget.
- theta and beta of the Low and High classes are assumed, not measured. High currently gives better quality than Low at
  the same bitrate, which is unrealistic.
