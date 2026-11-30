# Multi-UAV Video Network Simulation

A reproducible Python simulation of multiple UAVs sending surveillance video
to one central base station. The default run simulates 5 UAVs for 500 time
steps. It reports each UAV's link state, writes simulation and channel
measurement CSVs, and saves plots.

## Requirements and execution

Use Python 3.9 or later. From this project directory in the VS Code terminal:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

In VS Code, open this folder, select the `.venv` interpreter with **Python:
Select Interpreter**, then run `main.py` in the integrated terminal. To change
the simulation size or seed:

```powershell
python main.py --num-uavs 20 --steps 500 --seed 7
```

The channel settings can also be varied from the command line:

```powershell
python main.py --transmit-power-dbm 33 --carrier-frequency-ghz 3.5 --bandwidth-mhz 10 --noise-figure-db 5 --path-loss-exponent 3.2 --min-distance-m 150 --max-distance-m 1200
```

Use `--noise-power-dbm` to specify receiver noise power directly instead of
deriving it from bandwidth and noise figure. `--interference-power-dbm` adds a
constant interference term; by default there is no modeled interference.
`WirelessChannelModel` also accepts a custom 14-boundary
`cqi_sinr_thresholds_db` tuple when constructing it from Python.
The base station's RB pool is set with `--total-rbs` (default: 25).
The PF EWMA averaging factor is configurable with `--pf-averaging-factor`
(default: 0.1, valid range `(0, 1]`).

Per-UAV output is printed at every step by default. Add `--quiet` to suppress
those detailed lines. Use `--show-plots` to open the saved plots interactively.
The output directory can be changed with `--output-dir`.

## Outputs

The default `results/` directory contains:

- `simulation_results.csv` — one row per UAV per time step.
- `wireless_channel_measurements.csv` — path loss, fading, received signal
  power, noise/interference, SINR, and CQI for each UAV and time step.
- `resource_allocation_results.csv` — each UAV's CQI, full-band channel rate,
  integer RB allocation, and estimated post-allocation data rate at each step.
- `traditional_scheduler_results.csv` — per-step results for RR, Best-CQI, and PF.
- `traditional_scheduler_performance_summary.csv` — system throughput,
  per-UAV throughput, mean delivered video bitrate, RB utilization, and Jain
  fairness for each scheduler.
- `traditional_scheduler_per_uav_metrics.csv` — per-UAV average throughput,
  average RBs, delivered bitrate, and bitrate satisfaction by scheduler.
- `traditional_scheduler_throughput_over_time.csv` — aggregate throughput and
  RB usage for each scheduler and time step.
- `cqi_variation.png` — CQI over time for each UAV.
- `sinr_variation.png` — SINR over time for each UAV.
- `transmission_rates.png` — estimated link rate over time for each UAV.
- `channel_condition_comparison.png` — a CQI heatmap comparing UAVs over time.
- `sinr_channel_comparison.png` — an SINR heatmap comparing UAVs over time.
- `rb_allocation_per_uav.png` — allocated RBs per UAV over time.
- `rb_utilization.png` — percentage of the total RB pool used at each step.
- `expected_data_rate_per_uav.png` — expected post-allocation data rates.
- `scheduler_total_throughput.png` — mean total throughput by scheduler.
- `scheduler_average_throughput_per_uav.png` — average throughput by UAV and
  scheduler.
- `scheduler_jain_fairness.png` — Jain fairness comparison.
- `scheduler_rb_allocation_comparison.png` — average RB allocation per UAV and
  scheduler.
- `scheduler_throughput_over_time.png` — system throughput traces by scheduler.

The simulation CSV includes each UAV's ID, fixed position, distance to the
base station, path loss, shadowing and small-scale fading terms, received
signal power, noise/interference power, SINR, CQI, required bitrate, estimated
available rate, and whether that estimated rate meets the bitrate requirement.

## Simplified model assumptions

- UAV and base-station positions remain fixed for one simulation run.
- Each link uses log-distance path loss,
  `L(d) = L0 + 10 n log10(d/d0) + 20 log10(fc/2.4 GHz)`,
  with reference loss `L0 = 40 dB` at `d0 = 1 m` and path-loss exponent
  `n = 3` by default.
- Large-scale shadowing is a per-UAV, time-correlated Gaussian term in dB.
  Small-scale fading is Rayleigh amplitude fading, implemented as an
  exponential power gain.
- Received power is transmit power minus path loss and shadowing attenuation,
  plus the small-scale fading gain. SINR compares this signal with receiver
  noise and, when configured, a constant interference power.
- CQI is clamped to 1-15 and mapped monotonically using an illustrative
  configurable 14-boundary SINR table. CQI efficiencies are illustrative, not
  a standardized CQI table. The estimated rate uses a fixed per-link bandwidth.
- UAV positions are fixed during a run. Their sampled horizontal distances
  from the BS are configurable; altitude contributes to the 3D link distance.
- The channel model does not simulate post-allocation inter-UAV interference,
  mobility, obstacles, retransmissions, or protocol overhead. This is not a
  standards-compliant 5G simulator and does not implement DQN.

## Resource allocation (Module 3)

The allocation pipeline consumes the channel DataFrame generated for the
current simulation run, so CQI, achievable full-band rate, bitrate demand, and
RB allocations correspond to the same time step. `ResourceBlockManager`
validates integer, non-negative allocations and enforces the configured total.

The initial `DemandWeightedAllocator` calculates each UAV's RB demand from its
required bitrate and per-RB rate. When total demand exceeds the pool, it
apportions integer RBs in proportion to demand using largest remainders and a
stable UAV-ID tie-break. If demand is below capacity, unused RBs remain free.
This bootstrap allocator is not PF, Best-CQI, or Round Robin; the strategy
interface is intended for future schedulers.

The rate calculator assumes each RB carries an equal share of the configured
system bandwidth and that the full-band channel rate scales linearly with the
number of RBs assigned. It caps the estimate by both the channel's reported
rate and the CQI's illustrative spectral efficiency. It does not account for
RB-specific fading, guard bands, control signaling, coding overhead, or
inter-UAV interference after allocation.

## Traditional schedulers (Module 4)

The three schedulers are implemented as separate `AllocationStrategy`
components and are evaluated against the same in-memory channel DataFrame for
each simulation run:

- **Round Robin (RR)** cycles through sorted UAV IDs one RB at a time. It does
  not use CQI or channel rate to choose recipients; when RBs do not divide
  evenly across UAVs, the extra RBs rotate between intervals.
- **Best-CQI** gives the interval's RB pool to a UAV with the highest current
  CQI. Equal-CQI candidates rotate their winning turn. This can maximize
  instantaneous channel quality but can starve poor-CQI UAVs and reduce
  throughput fairness.
- **Proportional Fair (PF)** assigns each RB to the UAV with the highest
  instantaneous per-RB rate divided by its historical average throughput.
  Historical averages update after each interval using an EWMA; its default
  averaging factor is 0.1, with a 1 Mbps initial average for each UAV. In
  this flat-per-interval channel model, the PF score is constant across the
  RBs in one interval.

The report's system throughput is the mean over time of the sum of expected
UAV data rates. Delivered video bitrate is capped per UAV at its required
bitrate; the CSV also reports the percentage of intervals meeting that
requirement. Jain fairness is calculated from each UAV's time-averaged
throughput, so it ranges from 0 to 1. These measurements describe this
simplified model only; they do not imply a scheduler is universally superior.

## Reproducibility check

Run the focused checks from the project directory with:

```powershell
python -m unittest discover -s tests -v
```

The tests also validate per-step RB limits, integer/non-negative allocations,
rate scaling with CQI and RB count, and allocation CSV/plot creation. Scheduler
tests verify identical channel inputs, capacity constraints, fairness bounds,
and distinct allocation patterns where CQI and throughput differ.

Runs with the same seed and configuration produce the same positions and
channel sequence. For example, run `python main.py --seed 42` twice and compare
the resulting CSVs. A default run should produce 2,500 data rows (5 UAVs × 500
steps), with time steps 1 through 500 and UAV IDs `UAV-01` through `UAV-05`.

## DQN resource scheduling (Module 5)

The first DQN entry point defaulted to five episodes, which is why the initial
training history stopped at five: `dqn_main.py` passed its `--episodes` value
directly to the training loop. It was not an environment termination or
training failure. The improved workflow defaults to 500 episodes and supports
larger runs:

```powershell
python dqn_main.py --episodes 500 --seed 42
python dqn_main.py --episodes 1000 --seed 42
```

By default, the existing `results/simulation_results.csv` is read as the
training trace and is not changed. If that file does not exist, a trace is
generated in memory. Add `--generate-training-trace` to deliberately generate
a new in-memory training trace. Training includes replay updates every 16 steps by default and synchronizes
the target network every 100 optimizer updates. Over a 500-step trace this
produces roughly 15,600 optimizer updates across 500 episodes after replay
warm-up. The history logs replay/target update counts and epsilon at both the
start and end of each episode.

Epsilon decays once per episode by the configurable factor (default 0.995)
until it reaches its 0.05 floor. At 500 episodes it is about 0.082; at 1000
episodes it reaches the floor. Set `--epsilon-decay` to change this schedule.
Held-out validation traces use seeds 901-903 by default; every 25 episodes,
the greedy mean validation reward is measured and the best validation
checkpoint is retained. The final evaluation uses separate seeds 1001-1005
and never explores. Change these sets with `--validation-seeds` and
`--evaluation-seeds` (at least two evaluation seeds are required).

To evaluate an existing selected checkpoint without retraining:

```powershell
python dqn_main.py --evaluate-only --model-path .\results\dqn_extended_best_model.pth
```

The script compares the DQN, RR, Best-CQI, and PF on exactly the same generated
channel trace for each evaluation seed. It reports per-seed results and
aggregate mean and sample standard deviation; no scheduler is presumed to win.
All scheduler outputs are checked for integer, non-negative RB allocations
whose per-step total does not exceed the configured RB pool.

The state vector contains eight normalized values per UAV:
CQI, SINR, achievable channel rate, historical average throughput,
previous RB allocation, required bitrate, recent delivered bitrate, and
previous bitrate-quality proxy. SINR in [-30, 30] dB is mapped to [0, 1];
rate and bitrate features use the training trace's scales, and state values
are clipped to [0, 1]. Those same scales are reused for validation and final
evaluation.

The outer DQN chooses among alpha values 0.0, 0.25, 0.5, 0.75, and 1.0.
Alpha=1 prioritizes channel efficiency; alpha=0 prioritizes lower historical
throughput for fairness; intermediate values blend both priorities. The inner
allocator converts the priorities into integer RB shares and is always limited
by 25 RBs.

For each step, Q is the mean per-UAV delivered/required bitrate ratio clipped
to [0, 1], D is the unmet fraction (1-Q), and F is Jain fairness of the
delivered bitrates. The default reward is `1.0*Q - 0.25*D + 0.25*F`, so it
is bounded and simplifies to `1.25*Q - 0.25 + 0.25*F`. Q and D represent
the same bitrate satisfaction measurement in opposite directions; they are
not independent metrics. This objective therefore balances capped bitrate
satisfaction and fairness without inventing delay or packet-loss values.
The quality proxy is bitrate-based, not measured perceptual quality (SSIM,
PSNR, or VMAF).

The DQN uses ReLU hidden layers, experience replay, epsilon-greedy
exploration, a target network, and Bellman targets. Training reward curves
are diagnostics, not proof of convergence; examine the moving average, loss,
epsilon, and validation performance together. New outputs use distinct names:
`dqn_extended_training_history.csv`, `dqn_extended_evaluation.csv`,
`dqn_extended_performance_summary.csv`,
`dqn_extended_per_uav_metrics.csv`, and
`dqn_extended_best_model.pth`. Graphs include
`dqn_reward_convergence.png`, `dqn_extended_loss.png`,
`dqn_extended_epsilon.png`, and `dqn_extended_comparison.png`. These outputs
do not overwrite the earlier module results or initial DQN outputs.

## UAV video feature analysis

The separate OpenCV module extracts motion and non-semantic image-complexity
features from one or more UAV feeds. Install the newly added OpenCV dependency
with the project's existing requirements command:

```powershell
python -m pip install -r requirements.txt
```

No MP4 or AVI input videos are included in this project. A default run therefore
creates labelled, deterministic synthetic AVI test patterns under
`results/synthetic_video_inputs/`, explicitly marks them as synthetic in the
CSV outputs, and analyzes them:

```powershell
python video_analysis_main.py
```

Supply actual videos by assigning a unique ID to each file; quote each
assignment when its path contains spaces:

```powershell
python video_analysis_main.py --video "UAV-01=C:\data\feed_01.mp4" --video "UAV-02=C:\data\feed_02.avi"
```

Sampling, interval aggregation, resize width, and motion thresholds are
configurable. For example:

```powershell
python video_analysis_main.py --sample-every-n-frames 5 --interval-seconds 2 --low-motion-threshold 0.5 --high-motion-threshold 2.5
```

The default motion classes use mean Farneback flow magnitude in pixels per
source frame: low is at or below 0.5, medium is above 0.5 through 2.5, and high
is above 2.5. Frame differencing is the mean absolute grayscale pixel change
(0-255). Scene complexity is a 0-1 image-statistics proxy: 75% normalized
grayscale entropy plus 25% Canny edge density. These simple statistics do not
perform object detection or semantic understanding; they are not VMAF, SSIM, or
PSNR.

Video outputs are independent of the existing DQN state/reward and scheduler
results:

- `video_analysis_results.csv` — sampled-frame features with source frame
  number (zero-based), timestamp (`frame_number / FPS`), motion, image
  statistics, and input-source label.
- `uav_video_features.csv` — the same feature families aggregated into
  configurable time intervals; this is the compact table intended for later
  encoding/scheduling integration.
- `video_processing_summary.csv` — per-feed metadata, success/error status,
  thresholds, and average measurements.
- `video_motion_intensity_over_time.png`,
  `video_scene_complexity_comparison.png`,
  `video_motion_classification_distribution.png`,
  `video_frame_difference_comparison.png`, and
  `video_optical_flow_visualization.png`.

The selected optical-flow visualization is the analyzed sample with the
largest mean flow magnitude for each feed. In the color-coded image, hue
indicates flow direction and brightness indicates relative magnitude. Run
`python -m unittest discover -s tests -v` to validate video opening, frame
sampling/timestamps, finite measurements, feed-ID association, safe handling of
invalid inputs, and CSV/plot creation.

## Adaptive FFmpeg encoding (Module 7)

The separate Module 7 runner consumes Module 6's `uav_video_features.csv`
and `video_processing_summary.csv`, together with a per-UAV/per-time-step
network result file. It prefers `expected_data_rate_mbps` from
`resource_allocation_results.csv`, so capacity reflects the selected RB
allocation. It can also consume per-step DQN or scheduler results when their
CSV contains the required UAV and time-step fields. Aggregate-only DQN
evaluation summaries cannot be time-aligned and are rejected.

FFmpeg is an external program, not a Python package. On Windows, install a
trusted FFmpeg build, for example:

```powershell
winget install --id Gyan.FFmpeg -e
```

Alternatively, use `choco install ffmpeg`. On macOS use `brew install ffmpeg`;
on Ubuntu/Debian use `sudo apt update` followed by
`sudo apt install ffmpeg`. Ensure the executable directory is on `PATH` or
pass it using `--ffmpeg-path`. H.264 requires the `libx264` encoder; H.265/HEVC
requires `libx265`. This pipeline uses FFmpeg for encoding and full decode
validation and OpenCV for output metadata. It does not invoke FFprobe.

Run the default H.264 workflow after Modules 1-6 have produced their inputs:

```powershell
python adaptive_encoding_main.py
```

The default reports are saved in
`results/adaptive_encoding_run_02/`; encoded MP4 segments are written under
`results/adaptive_encoding_run_02/encoded_video_segments/`. If FFmpeg is
installed outside `PATH`, provide its executable path:

```powershell
python adaptive_encoding_main.py --ffmpeg-path "C:\path\to\ffmpeg.exe"
```

Select a DQN per-step input or another per-step scheduler result, request
HEVC, or tune the safety margin and interval alignment as needed:

```powershell
python adaptive_encoding_main.py --network-csv .\results\dqn_evaluation_results.csv
python adaptive_encoding_main.py --codec h265 --safety-margin 0.20
python adaptive_encoding_main.py --algorithm PF --network-csv .\results\traditional_scheduler_results.csv
python adaptive_encoding_main.py --profiles-json .\encoding_profiles.json --output-dir .\results\encoding_run_02
```

The simulation and video clocks are both interpreted in seconds. For a video
interval starting at `t`, the runner uses the latest network row for that UAV
whose `time_s` is less than or equal to `t`; it never uses a future snapshot.
The maximum snapshot age defaults to 5 seconds and is configurable with
`--max-network-age`. The interval is encoded from its start time for up to the
Module 6 analysis interval, clipped to the source video's duration. Network
results that lack an earlier or sufficiently recent observation result in an
explicit skip status.

The built-in low/medium/high profiles, capacity thresholds, motion/complexity
gains, safety margin, switching interval, and FFmpeg preset are configurable.
By default, 15% of estimated capacity is reserved. The bitrate demand is the
profile's nominal rate increased by the configured motion and scene-complexity
factors, then capped at the safety-adjusted network capacity and required
video bitrate. A profile is skipped when capacity or bitrate demand is below
its minimum. Capacity-driven downshifts are immediate; non-urgent changes
observe the minimum switching interval. These are configurable engineering
heuristics, not universal encoding thresholds.

Actual H.264 encoding uses subprocess argument lists (not a shell), creates
one MP4 per video interval, and refuses to overwrite an existing segment.
FFmpeg then decodes the entire output to its null muxer; a row is marked
successful only when encoding and validation both return code 0. OpenCV reads
the encoded width, height, FPS, and frame count. Python `os.path.getsize()`
supplies the encoded file size; average output bitrate is calculated as
`file_size_bytes * 8 / duration_seconds`. The selected target bitrate and this
measured average output bitrate are separate values. Delivered wireless
bitrate is not inferred from either. H.265 is an available encoding choice,
not a guarantee of higher quality.

Module 7 writes only its own distinct files:

- `adaptive_encoding_results.csv` — per-segment network inputs, target
  bitrate, measured average output bitrate, OpenCV metadata, FFmpeg encoding
  and validation return codes, and status/error.
- `encoding_profile_history.csv` — per-interval capacity/profile decisions
  and hysteresis status, including validation outcome.
- `encoding_per_uav_summary.csv` — per-feed encode counts, rates, and sizes.
- `target_vs_actual_bitrate.png`, `selected_resolution_by_uav.png`,
  `original_vs_encoded_file_size.png`, and `achieved_bitrate_by_uav.png`.

The output logger refuses to overwrite these reports. Use a new
`--output-dir` to retain prior experiment results. If a segment cannot be
encoded or decoded for validation, inspect its status, FFmpeg return code,
and error message; source synthetic videos remain explicitly labelled
synthetic in the output.
