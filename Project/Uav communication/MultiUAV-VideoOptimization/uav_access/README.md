# Multi-UAV video uplink: base paper against upgraded model

Base paper: Z. Mao, W. Wu, X. Shen, "Learning-Based Radio Resource Management and Bitrate Adaptation for Multi-UAV Video Surveillance over Low-Altitude Wireless Networks", IEEE JSTSP, 2026.

This folder is complete in itself. It does not use the older code in `uav_opt/`.

## Results (new test seeds, 40 placements of 5 s per load case, 5 training runs)

| Base paper -> upgraded | 20 UAVs, 10 MHz | 30 UAVs, 10 MHz | 40 UAVs, 10 MHz | 20 UAVs, 5 MHz |
|---|---|---|---|---|
| Video quality | 39.7 -> **44.2** | 51.5 -> **61.0** | 59.4 -> **76.2** | 32.4 -> **37.7** |
| Stalled playback (%) | 4.29 -> **0.50** | 8.64 -> **0.55** | 14.98 -> **0.75** | 7.76 -> **0.80** |
| VMAF of played video | 48.9 -> **56.8** | 33.3 -> **42.6** | 25.2 -> **28.2** | 25.2 -> **25.2** |
| Delivered Mbps | 23.0 -> **27.8** | 21.8 -> **26.9** | 21.7 -> **26.3** | 11.6 -> **12.6** |
| Block errors (%) | 14.2 -> **6.4** | 14.4 -> **5.7** | 14.5 -> **6.2** | 14.6 -> **6.8** |
| UAV-TTIs without data (%) | 57.7 -> **5.3** | 74.7 -> **5.2** | 79.3 -> **6.1** | 79.7 -> **7.0** |

Read these together with the ablation: a tuned exponent and a plain limit on the RBs per UAV give 71 to 82 % of the quality gain. Round robin with our forecast, RB limit and MCS choice reaches 44.0 of the 44.2 with 20 UAVs. The outage price is what halves the block errors. VMAF values are lower than in earlier versions because half of the views now come from harder scenes (savanna, river).

## Run it

```
pip install -r requirements.txt
python run_all.py --quick           # a few minutes: all steps with the trained models, small comparison
python run_all.py                   # everything with the trained models; continues results/raw.csv (delete it to start again: about 3 to 5 hours)
python step6_compare.py --report    # print all result tables from results/raw.csv
python simulate.py --uavs 40        # simulation only; open results/simulation.html
python -m pytest -q test_system.py  # 20 tests
sh paper/build.sh                   # tables, figures, PDF and Word file of the paper (needs pdflatex and pandoc)
```

`python run_all.py --retrain` deletes the trained models and tuned settings and does everything again (about a day on two cores).

## Steps

| Step | File | What happens |
|---|---|---|
| 0 | `run_all.py` | Record of what failed and what worked before |
| 1 | `step1_channel.py`, `channel.py` | Simulator: 3GPP TR 36.777 uplink, with checks |
| 2 | `step2_video.py`, `measure_video.py` | Video quality measured on real drone footage, four scene types |
| 3 | `step3_base_paper.py` | Base paper: calibrate, reproduce its figures, train its DQN on the realistic channel |
| 4 | `step4_upgraded.py` | Forecast trained at interference from 2 to 12 dB, success model |
| 5 | `step5_tune.py` | The same search for every ablation rung and every baseline |
| 6 | `step6_compare.py`, `metrics.py` | Comparison, ablation by adding parts, baselines, changed conditions, 95 % intervals |
| 7 | `step7_figures.py` | Figures, tables and numbers of the paper, read from `results/summary.csv` |
| 8 | `simulate.py` | Both models on the same flight, as a replay in the browser |
| 9, 10 | `run_all.py` | Computation time; summary |

`engine.py` holds all compiled code, `settings.py` all settings and the seed ranges. `paper/text/*.tex` is the text to edit; `paper/sections/*.tex` is generated from it with the numbers filled in.

## How the upgraded model works

1. **Forecast.** A small network predicts every resource block (RB) at the time of transmission, and how uncertain that is. It also uses the interference that the soundings of the other UAVs reveal.
2. **Joint allocation.** RBs, video bitrate and MCS are chosen together by the bitrate that is likely to arrive. Several MCS levels carry the same bitrate; the safest one is used.
3. **Outage price and weights.** Serving a UAV that would get nothing earns a fixed reward. UAVs whose recent bitrate nears the lowest video rate, and UAVs with a high mission priority, get more weight.

## Data

`data/video_rate_quality.csv`: VMAF of sixteen 720p views at eight bitrates, measured on four public drone clips: `rfonod/geo-trax` (urban intersection), `rfonod/stabilo` (street crossing), `Imageomics/kabr-tools` (savanna), all MIT licence, and `oruscam/RIVeR` (river, CC BY 4.0). The clips themselves are not included. To add your own footage: `python measure_video.py --add clip1.mp4 clip2.mp4`, then set `VIEWS` in `step2_video.py` to the number of views.
