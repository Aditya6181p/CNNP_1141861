# Multi-UAV video uplink: base paper against upgraded model

Base paper: Z. Mao, W. Wu, X. Shen, "Learning-Based Radio Resource Management and Bitrate Adaptation for Multi-UAV Video Surveillance over Low-Altitude Wireless Networks", IEEE JSTSP, 2026.

This folder is complete in itself. It does not use the older code in `uav_opt/`.

## Results (test seeds, 40 placements of 5 s per load case, 5 training runs)

| | 20 UAVs, 10 MHz | 30 UAVs, 10 MHz | 40 UAVs, 10 MHz | 20 UAVs, 5 MHz |
|---|---|---|---|---|
| Video quality | 39.6 -> **44.2** (+11.6 %) | 50.8 -> **61.1** (+20.3 %) | 59.0 -> **76.4** (+29.5 %) | 32.3 -> **37.9** (+17.4 %) |
| Stalled playback | 4.53 -> **0.39 %** | 9.53 -> **0.47 %** | 15.50 -> **0.64 %** | 7.95 -> **1.16 %** |
| VMAF of played video | 63.6 -> **72.7** | 44.5 -> **56.4** | 34.3 -> **39.3** | 36.9 -> **38.0** |
| Delivered Mbps | 22.7 -> **27.8** | 21.5 -> **27.2** | 21.5 -> **26.6** | 11.6 -> **13.0** |
| Block errors | 14.4 -> **8.9 %** | 14.8 -> **8.6 %** | 15.4 -> **9.3 %** | 14.5 -> **9.2 %** |

Base paper -> upgraded model. Known weak points: with 5 dB more interference the upgraded model has more block errors (21 % against 15 %); the outage price does not change quality or stalls; a per-RB rule that gets all our other tools reaches 43.8 of the 44.2.

## Run it

```
pip install -r requirements.txt
python run_all.py --quick      # a few minutes: all steps with the trained models, small comparison
python run_all.py              # full comparison (1-3 hours)
python simulate.py --uavs 40   # simulation only; open results/simulation.html
python -m pytest -q test_system.py
```

`python run_all.py --retrain` deletes the trained models and trains both models again (several hours).
Everything that is printed is also stored in `logs.txt`. Search it for `ISSUE`, `CAUSE`, `FIX`, `SUCCESS`, `FAILED` or `OPEN`. `logs_training.txt` is the record of the original training.

## Steps

| Step | File | What happens |
|---|---|---|
| 0 | `run_all.py` | Record of what failed and what worked before |
| 1 | `step1_channel.py`, `channel.py` | Corrected simulator: 3GPP TR 36.777 uplink, one speed for motion and fading, with checks |
| 2 | `step2_video.py`, `measure_video.py` | Video quality measured on real drone footage |
| 3 | `step3_base_paper.py` | Base paper: calibrate, reproduce its figures, then train its DQN on the realistic channel |
| 4 | `step4_upgraded.py` | Upgraded model: train the forecast, fit the success model, choose the settings |
| 5 | `step5_compare.py`, `metrics.py` | Comparison of the two models, changed conditions, what each part brings |
| 6 | `step6_figures.py` | Figures in `results/figures` |
| 7 | `simulate.py` | Both models on the same flight, printed and as a replay in the browser |
| 8 | `run_all.py` | Computation time on your computer |
| 9 | `run_all.py` | Summary: successes, open failures, why the upgraded model wins, next steps |

`engine.py` holds all compiled code, `settings.py` all settings and the seed ranges.

## How the upgraded model works

1. **Forecast.** A small network predicts every resource block (RB) at the time of transmission, and how uncertain that is. It also uses the interference that the soundings of the other UAVs reveal.
2. **Joint allocation.** RBs, video bitrate and MCS are chosen together by the bitrate that is likely to arrive. Several MCS levels carry the same bitrate; the safest one is used.
3. **Outage price and weights.** Serving a UAV that would get nothing earns a fixed reward. UAVs whose recent bitrate nears the lowest video rate, and UAVs with a high mission priority, get more weight.

## Data

`data/video_rate_quality.csv`: VMAF of eight 720p views at eight bitrates, measured on two real 4K drone clips from the public repositories `rfonod/geo-trax` and `rfonod/stabilo` (MIT licence). The clips themselves are not included. To add your own footage: `python measure_video.py clip1.mp4 clip2.mp4`.
