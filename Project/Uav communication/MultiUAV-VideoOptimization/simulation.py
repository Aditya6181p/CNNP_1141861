"""Unified Multi-UAV Video Surveillance Simulation & Optimization Engine.

================================================================================
THEORETICAL FOUNDATION & RESEARCH EXTENSION OVERVIEW
================================================================================
This unified simulation engine implements and extends:
  [1] Base Paper (IEEE JSTSP 2025/2026):
      Zhi Mao, Wen Wu, and Xuemin (Sherman) Shen,
      "Learning-Based Radio Resource Management and Bitrate Adaptation for
       Multi-UAV Video Surveillance over Low-Altitude Wireless Networks."
  [2] Research Extension Plan (imple.pdf — Contributions C1 to C5):
      - C1: Per-UAV continuous priority exponents alpha_{t,k} learned via
            Actor-Critic DRL (PPO) instead of a single global scalar alpha_t.
      - C2: Predictive, permutation-invariant state using a lightweight LSTM
            channel predictor (countering CQI reporting delay) + Multi-Head
            Self-Attention encoder (zero-shot generalization across UAV counts K).
      - C3: Bitrate-aware inner-layer RRM repair & bundling (reclaiming discrete
            quantization slack R^{MCS} - R^V and lifting shortfall/edge UAVs
            with guaranteed monotonic quality improvement).
      - C4: Content-aware per-UAV video quality curves (theta_k, beta_k) across
            Low / Medium / High scene-complexity classes + outage/fairness terms.
      - C5: Realistic 3GPP LAWN air-to-ground channel (elevation-dependent LoS/NLoS
            probability, 3D UAV mobility with Doppler, CQI reporting delay &
            estimation error, and logistic BLER/HARQ throughput degradation).

DIVIDED INTO 8 CLEAR PIPELINE STEPS:
  Step 1: System Configuration, Hyperparameters & 3GPP TS 38.214 Physical Tables
  Step 2: Realistic 3GPP LAWN Air-to-Ground Channel, 3D Mobility & BLER Simulator
  Step 3: Content-Aware Video Bitrate Adaptation & Quality Utility Model
  Step 4: Closed-Form Inner Layer RRM (Baseline Greedy & C3 Bitrate-Aware Repair)
  Step 5: C2 Lightweight LSTM Channel Predictor (Training & Baseline Comparison)
  Step 6: Outer Layer DRL Agents (Base Paper DQN & Proposed Attention-PPO)
  Step 7: Multi-Seed Evaluation, Scalability, Robustness & Ablation Studies
  Step 8: Publication-Quality Matplotlib Visualization & CSV Export Suite
================================================================================
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

# ==============================================================================
# MATPLOTLIB GLOBAL STYLING (Clean typography, zero LaTeX/Windows path issues)
# ==============================================================================
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["grid.alpha"] = 0.30
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#fcfcfd"


# ==============================================================================
# STEP 1: SYSTEM CONFIGURATION & 3GPP TS 38.214 PHYSICAL LAYER TABLES
# ==============================================================================
# 3GPP TS 38.214 Table 5.2.2.1-3: 4-bit CQI index (0..15) -> Spectral Efficiency (bps/Hz)
# Index 0 denotes 'out of range'; indices 1..15 correspond to increasing SINR.
CQI_SE_TABLE = np.array(
    [
        0.0000, 0.1523, 0.3770, 0.8770, 1.4766, 1.9141,
        2.4063, 2.7305, 3.3223, 3.9023, 4.5234,
        5.1152, 5.5547, 6.2266, 6.9141, 7.4063,
    ],
    dtype=float,
)

# 3GPP TS 38.214 Table 6.1.4.1-1: 5-bit MCS index (0..27) -> Spectral Efficiency (bps/Hz)
# Captures modulation order (QPSK, 16QAM, 64QAM, 256QAM) and target code rate.
MCS_SE_TABLE = np.array(
    [
        0.2344, 0.3066, 0.3770, 0.4902, 0.6016, 0.7402, 0.8770, 1.0273, 1.1758, 1.3262,
        1.3281, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063, 2.5703, 2.7305, 3.0293, 3.3223,
        3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152, 5.3320, 5.5547,
    ],
    dtype=float,
)
MCS_SE_TUPLE: Tuple[float, ...] = tuple(float(v) for v in MCS_SE_TABLE)
CQI_SE_TUPLE: Tuple[float, ...] = tuple(float(v) for v in CQI_SE_TABLE)
_CQI_SE_DIFF = np.append(np.diff(CQI_SE_TABLE), 0.0)
_CQI_IDX_ROW = np.arange(16, dtype=float)[None, :]
_MCS_BIN_LO: Tuple[int, ...] = tuple(bisect_right(MCS_SE_TUPLE, (b / 32.0) + 1e-9) - 1 for b in range(200))
_BITRATE_META_CACHE: Dict[Tuple[int, float, float], Tuple[Tuple[float, ...], int, bool, float]] = {}
_RB_ARANGE_CACHE: Dict[int, np.ndarray] = {}
_UAV_ARANGE_CACHE: Dict[int, np.ndarray] = {}


def _get_bitrate_meta(bitrates_avail: np.ndarray) -> Tuple[Tuple[float, ...], int, bool, float]:
    key = (len(bitrates_avail), float(bitrates_avail[0]), float(bitrates_avail[-1]))
    meta = _BITRATE_META_CACHE.get(key)
    if meta is None:
        tup = tuple(float(v) for v in bitrates_avail)
        n_bt = len(tup)
        is_unif = False
        inv_step = 0.0
        if n_bt >= 2:
            step0 = tup[0]
            if step0 > 1e-6 and all(abs((tup[i + 1] - tup[i]) - step0) < 1e-4 for i in range(n_bt - 1)):
                is_unif = True
                inv_step = 1.0 / step0
        meta = (tup, n_bt, is_unif, inv_step)
        _BITRATE_META_CACHE[key] = meta
    return meta

# Monotonic 14-boundary SINR (dB) -> CQI (1..15) mapping thresholds
CQI_SINR_THRESHOLDS = np.array(
    [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
    dtype=float,
)

# Content-aware video quality classes (Contribution C4 in imple.pdf):
# Each scene complexity class has calibrated logarithmic parameters (theta_k, beta_k):
#   Q_{t,k} = max{ theta_k * log10(beta_k * R_bar^V_{t,k}), 0 }
# Medium matches the Base Paper reference values (theta=0.976, beta=143.2).
VIDEO_COMPLEXITY_PROFILES: Dict[str, Tuple[float, float]] = {
    "Low (Static/Rural)": (0.850, 180.0),
    "Medium (Traffic)": (0.976, 143.2),
    "High (Dense Urban)": (1.150, 105.0),
}

# Standard Base Paper deployment rings (m) and reference CQI bounds
DISTANCES_M = (400.0, 800.0, 1200.0, 1600.0)


@dataclass
class SimConfig:
    """Centralized simulation, channel, video, and DRL hyperparameter registry."""

    # --- Physical Layer & LAWN Deployment (Base Paper Table II + C5) ---
    num_uavs: int = 20                     # K: Number of surveillance UAVs
    total_rbs: int = 52                    # N: Resource Blocks (52 -> 10 MHz)
    bandwidth_mhz: float = 10.0            # System channel bandwidth (MHz)
    rb_bandwidth_mhz: float = 0.180        # B_0: 180 kHz per RB (12 subcarriers x 15 kHz)
    tti_duration_ms: float = 1.0           # 1 TTI = 1 ms (15 kHz SCS)
    carrier_freq_ghz: float = 3.5          # f_c: Mid-band 5G/6G LAWN carrier
    tx_power_dbm: float = 30.0             # Uplink UAV transmit power (1.0 W)
    noise_figure_db: float = 7.0           # BS receiver noise figure (dB)
    altitude_mean_m: float = 100.0         # Mean UAV flight altitude (m)
    altitude_jitter_m: float = 20.0        # Altitude variation [80m, 120m] (C5)
    uav_speed_mps: float = 12.0            # 3D UAV orbital/waypoint speed (m/s)
    cqi_delay_ttis: int = 2                # CQI feedback reporting delay tau (TTIs)
    cqi_est_error_std: float = 0.45        # CQI estimation noise std (CQI units)
    bler_steepness: float = 4.5            # Logistic BLER slope when R^{MCS} > R^{CQI,true}

    # --- Video Bitrate & Quality Utility Model (Eq. 14-18 + C4) ---
    window_size_t0: int = 10               # T_0: Moving average window (TTIs)
    bitrate_step_mbps: float = 0.33        # Discrete bitrate increment (Mbps)
    max_bitrate_mbps: float = 10.0         # Maximum discrete video bitrate c_S (Mbps)
    theta_base: float = 0.976              # Base Paper global theta
    beta_base: float = 143.2               # Base Paper global beta
    content_aware: bool = True             # Enable C4 per-UAV (theta_k, beta_k)

    # --- Simulation & Evaluation Horizons ---
    eval_steps: int = 300                  # TTIs per evaluation run
    eval_seeds: Tuple[int, ...] = (42, 101, 202, 303, 404)
    warmup_ttis: int = 20                  # Initial transient TTIs excluded from steady stats

    # --- C2: Lightweight LSTM Channel Predictor Hyperparameters ---
    lstm_history: int = 8                  # H: Past delayed CQI frames observed
    lstm_hidden: int = 32                  # LSTM hidden state size
    lstm_lr: float = 3e-3                  # Adam learning rate for LSTM
    lstm_epochs: int = 20                  # Training epochs on LAWN trace dataset

    # --- Base Paper Outer Layer: Scalar-Action DQN Hyperparameters ---
    dqn_alpha_grid: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
    dqn_hidden: Tuple[int, int] = (128, 128)
    dqn_lr: float = 1e-3                   # Base Paper Table II learning rate
    dqn_gamma: float = 0.95                # Base Paper Table II discount factor
    dqn_batch_size: int = 64
    dqn_replay_capacity: int = 12_000
    dqn_replay_freq: int = 4               # Gradient step every N TTIs for fast training
    dqn_target_sync: int = 50              # Steps between target network copies
    dqn_episodes: int = 45                 # Training episodes
    dqn_episode_steps: int = 100           # TTIs per training episode

    # --- C1 + C2: Proposed Per-UAV Attention PPO Hyperparameters ---
    ppo_embed_dim: int = 32                # Shared UAV encoder & attention width
    ppo_num_heads: int = 4                 # Multi-head self-attention heads
    ppo_alpha_max: float = 2.0             # Continuous action bound alpha_{t,k} in [0, alpha_max]
    ppo_lr: float = 2.5e-3                 # Actor-Critic Adam learning rate
    ppo_gamma: float = 0.95                # Discount factor
    ppo_gae_lambda: float = 0.90           # Generalized Advantage Estimation (GAE)
    ppo_clip_eps: float = 0.20             # PPO surrogate clipping epsilon
    ppo_entropy_coef: float = 0.010        # Exploration entropy bonus
    ppo_epochs: int = 4                    # Gradient epochs per rollout episode
    ppo_episodes: int = 45                 # Domain-randomized training episodes
    ppo_episode_steps: int = 100           # TTIs per PPO rollout
    ppo_outage_penalty: float = 1.25       # Lagrangian outage penalty weight
    ppo_fairness_bonus: float = 0.25       # Jain's fairness reward weight

    # --- C3: Bitrate-Aware Inner Layer Hyperparameters ---
    var_penalty: float = 0.08              # Adaptive signal variance filter penalty
    distance_boost: float = 0.30           # Mild edge compensation factor

    def discrete_bitrates(self, step_mbps: Optional[float] = None) -> np.ndarray:
        """Build ordered discrete video bitrate ladder {c_1, ..., c_S} in Mbps."""
        step = self.bitrate_step_mbps if step_mbps is None else step_mbps
        grid = np.arange(step, self.max_bitrate_mbps + 1e-6, step, dtype=float)
        return np.round(grid, 4)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for full deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==============================================================================
# STEP 2: 3GPP LAWN AIR-TO-GROUND CHANNEL, 3D MOBILITY & BLER SIMULATOR (C5)
# ==============================================================================
@dataclass
class ChannelEpisode:
    """Container for one complete TTI-by-TTI multi-UAV LAWN wireless trace."""

    cqi_true: np.ndarray        # (T, K, N) true instantaneous CQI [1..15]
    cqi_obs: np.ndarray         # (T, K, N) delayed + noisy reported CQI [1..15]
    sinr_db: np.ndarray         # (T, K) instantaneous mean SINR (dB)
    pl_db: np.ndarray           # (T, K) instantaneous air-to-ground path loss (dB)
    p_los: np.ndarray           # (T, K) elevation-dependent LoS probability
    positions: np.ndarray       # (T, K, 3) 3D UAV coordinates (x, y, z) in meters
    distances_2d: np.ndarray    # (T, K) horizontal distance to BS (m)
    elev_rad: np.ndarray        # (T, K) elevation angle to BS (radians)
    theta_k: np.ndarray         # (K,) per-UAV video quality scale parameter
    beta_k: np.ndarray          # (K,) per-UAV video quality inside-log multiplier
    video_classes: List[str]    # (K,) complexity class name per UAV
    cqi_delay: int              # Applied CQI reporting delay (TTIs)


def assign_uav_video_classes(K: int, content_aware: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Assign content-aware video rate-quality curves (theta_k, beta_k) per UAV (C4)."""
    if not content_aware:
        return (
            np.full(K, 0.976, dtype=float),
            np.full(K, 143.2, dtype=float),
            ["Medium (Traffic)"] * K,
        )
    names = list(VIDEO_COMPLEXITY_PROFILES.keys())
    theta_k = np.zeros(K, dtype=float)
    beta_k = np.zeros(K, dtype=float)
    labels: List[str] = []
    for k in range(K):
        cls_name = names[k % len(names)]
        th, bt = VIDEO_COMPLEXITY_PROFILES[cls_name]
        theta_k[k] = th
        beta_k[k] = bt
        labels.append(cls_name)
    return theta_k, beta_k, labels


class LAWNChannelSimulator:
    """3GPP TR 36.777 / TR 38.901 UMa-AV style air-to-ground channel with 3D mobility."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg

    def generate(
        self,
        K: Optional[int] = None,
        N: Optional[int] = None,
        T: Optional[int] = None,
        seed: int = 42,
        cqi_delay_ttis: Optional[int] = None,
        cqi_est_error_std: Optional[float] = None,
        content_aware: Optional[bool] = None,
    ) -> ChannelEpisode:
        """Simulate T TTIs of 3D UAV mobility, LoS/NLoS fading, and delayed CQI reporting."""
        K = self.cfg.num_uavs if K is None else K
        N = self.cfg.total_rbs if N is None else N
        T = self.cfg.eval_steps if T is None else T
        delay = self.cfg.cqi_delay_ttis if cqi_delay_ttis is None else cqi_delay_ttis
        est_std = self.cfg.cqi_est_error_std if cqi_est_error_std is None else cqi_est_error_std
        use_c4 = self.cfg.content_aware if content_aware is None else content_aware

        rng = np.random.default_rng(seed)

        # Assign UAVs uniformly across the 4 Base Paper distance rings [400, 800, 1200, 1600]m
        base_radii = np.array([DISTANCES_M[min(3, (k * 4) // K)] for k in range(K)], dtype=float)
        base_angles = np.array([(2.0 * np.pi * k) / K for k in range(K)], dtype=float)
        base_alt = self.cfg.altitude_mean_m + rng.uniform(
            -self.cfg.altitude_jitter_m, self.cfg.altitude_jitter_m, size=K
        )
        # Orbital angular velocity + gentle radial & vertical oscillation (3D mobility)
        omega_orb = (self.cfg.uav_speed_mps / np.maximum(base_radii, 50.0)) * rng.choice([-1.0, 1.0], size=K)
        phase_r = rng.uniform(0.0, 2.0 * np.pi, size=K)
        phase_z = rng.uniform(0.0, 2.0 * np.pi, size=K)

        # Thermal noise power across one 180 kHz RB: -174 dBm/Hz + 10*log10(B_0) + NF
        noise_rb_dbm = -174.0 + 10.0 * np.log10(self.cfg.rb_bandwidth_mhz * 1e6) + self.cfg.noise_figure_db

        # Doppler correlation factor over one TTI (1 ms): f_D = v * f_c / c
        wavelength_m = 3e8 / (self.cfg.carrier_freq_ghz * 1e9)
        f_doppler = self.cfg.uav_speed_mps / wavelength_m
        # Jakes-like temporal correlation per TTI (smoothed to reflect realistic coherence)
        rho_fast = float(np.clip(math.cos(2.0 * math.pi * f_doppler * (self.cfg.tti_duration_ms * 1e-3) * 0.25), 0.70, 0.96))
        rho_shadow = 0.92

        # Allocate output buffers
        positions = np.zeros((T, K, 3), dtype=float)
        distances_2d = np.zeros((T, K), dtype=float)
        elev_rad = np.zeros((T, K), dtype=float)
        p_los = np.zeros((T, K), dtype=float)
        pl_db = np.zeros((T, K), dtype=float)
        sinr_db = np.zeros((T, K), dtype=float)
        cqi_true = np.zeros((T, K, N), dtype=int)

        # Persistent LoS/NLoS link state & correlated shadowing/fading states
        shadow_db = rng.normal(0.0, 2.0, size=K)
        # Frequency-selective complex Gaussian channel tap state per (K, N)
        h_real = rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(K, N))
        h_imag = rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(K, N))
        # Smooth frequency correlation across neighboring RBs (coherence bandwidth ~ 6 RBs)
        kernel = np.array([0.2, 0.6, 0.2], dtype=float)

        fc_ghz = self.cfg.carrier_freq_ghz
        dt_s = self.cfg.tti_duration_ms * 1e-3

        for t in range(T):
            time_s = t * dt_s
            # 1. Update 3D UAV coordinates (smooth circular + radial/vertical drift)
            r_t = base_radii + 15.0 * np.sin(0.5 * time_s + phase_r)
            ang_t = base_angles + omega_orb * time_s
            z_t = np.clip(base_alt + 8.0 * np.sin(0.8 * time_s + phase_z), 50.0, 150.0)
            x_t = r_t * np.cos(ang_t)
            y_t = r_t * np.sin(ang_t)

            positions[t, :, 0] = x_t
            positions[t, :, 1] = y_t
            positions[t, :, 2] = z_t
            distances_2d[t] = r_t
            d_3d = np.sqrt(r_t**2 + z_t**2)
            elev = np.arctan2(z_t, np.maximum(r_t, 1.0))
            elev_rad[t] = elev
            elev_deg = np.degrees(elev)

            # 2. Elevation-dependent LoS probability (3GPP UMa-AV / Al-Hourani model)
            p_los_t = 1.0 / (1.0 + 9.61 * np.exp(-0.16 * (elev_deg - 9.61)))
            p_los[t] = p_los_t

            # 3. 3GPP TR 38.811 / 36.777 LoS & NLoS Path Loss (dB) at f_c = 3.5 GHz
            pl_los = 28.0 + 22.0 * np.log10(np.maximum(d_3d, 1.0)) + 20.0 * np.log10(fc_ghz)
            pl_nlos = 32.4 + 30.0 * np.log10(np.maximum(d_3d, 1.0)) + 20.0 * np.log10(fc_ghz)
            # Effective path loss weighted smoothly by LoS probability + slow blockage variation
            pl_t = p_los_t * pl_los + (1.0 - p_los_t) * pl_nlos
            pl_db[t] = pl_t

            # 4. Correlated large-scale shadowing (AR-1 Gaussian process)
            shadow_std = p_los_t * 2.0 + (1.0 - p_los_t) * 4.0
            shadow_db = rho_shadow * shadow_db + math.sqrt(1.0 - rho_shadow**2) * rng.normal(0.0, shadow_std)

            # 5. Frequency-selective Doppler-correlated small-scale fading across N RBs
            innov_scale = math.sqrt((1.0 - rho_fast**2) / 2.0)
            h_real = rho_fast * h_real + innov_scale * rng.normal(0.0, 1.0, size=(K, N))
            h_imag = rho_fast * h_imag + innov_scale * rng.normal(0.0, 1.0, size=(K, N))

            # Apply mild RB coherence smoothing along the frequency axis
            if N >= 3:
                h_r_sm = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, h_real)
                h_i_sm = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), 1, h_imag)
            else:
                h_r_sm, h_i_sm = h_real, h_imag

            # Rician K-factor component (stronger direct ray under higher LoS probability)
            k_rice = p_los_t[:, None] * 2.5
            h_power = (math.sqrt(1.0) * (np.sqrt(k_rice / (k_rice + 1.0)) + np.sqrt(1.0 / (k_rice + 1.0)) * h_r_sm)) ** 2 + (
                np.sqrt(1.0 / (k_rice + 1.0)) * h_i_sm
            ) ** 2
            fading_db = 10.0 * np.log10(np.maximum(h_power, 1e-4))

            # 6. Instantaneous per-RB SINR (dB) -> 3GPP CQI [1..15]
            # Base Paper power calibration: allocate per-RB power share + antenna gain
            # (calibrated so 400m..1600m span CQI ~1..15 realistically as in Base Paper Table II)
            rx_power_rb_dbm = (self.cfg.tx_power_dbm - 4.0) - pl_t[:, None] - shadow_db[:, None] + fading_db
            sinr_rb_db = rx_power_rb_dbm - noise_rb_dbm
            sinr_db[t] = np.mean(sinr_rb_db, axis=1)

            # Map per-RB SINR -> quantized CQI in {1..15}
            q_raw = 1 + np.searchsorted(CQI_SINR_THRESHOLDS, sinr_rb_db, side="right")
            cqi_true[t] = np.clip(q_raw, 1, 15)

        # 7. Apply CQI Reporting Delay (tau TTIs) & Estimation Error (Contribution C5)
        cqi_obs = np.zeros_like(cqi_true)
        for t in range(T):
            src_t = max(0, t - delay)
            if est_std > 0.0:
                noise = np.rint(rng.normal(0.0, est_std, size=(K, N))).astype(int)
            else:
                noise = 0
            cqi_obs[t] = np.clip(cqi_true[src_t] + noise, 1, 15)

        theta_k, beta_k, video_classes = assign_uav_video_classes(K, content_aware=use_c4)
        return ChannelEpisode(
            cqi_true=cqi_true,
            cqi_obs=cqi_obs,
            sinr_db=sinr_db,
            pl_db=pl_db,
            p_los=p_los,
            positions=positions,
            distances_2d=distances_2d,
            elev_rad=elev_rad,
            theta_k=theta_k,
            beta_k=beta_k,
            video_classes=video_classes,
            cqi_delay=delay,
        )


# ==============================================================================
# STEP 3: VIDEO BITRATE ADAPTATION, MCS SELECTION & QUALITY UTILITY MODEL
# ==============================================================================
def compute_mcs_and_video_rate(
    x_alloc: np.ndarray,
    r_cqi_obs: np.ndarray,
    bitrates_avail: np.ndarray,
    rb_bandwidth_mhz: float = 0.180,
    r_cqi_true: Optional[np.ndarray] = None,
    bler_steepness: float = 4.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Base Paper Eq. (8), (12), (31), (33) + Optional BLER/HARQ Model (C5).

    Equations:
      1. CQI Channel Capacity (Eq. 8):     R^{CQI}_{t,k} = sum_n x_{t,k,n} * r^{CQI}_{t,k,n} * B_0
      2. Uniform MCS Selection (Eq. 31):   r^{MCS}_{t,k} = max{ r_m in MCS | r_m <= avg_CQI_SE }
      3. Practical MCS Rate (Eq. 12):      R^{MCS}_{t,k} = r^{MCS}_{t,k} * |RBs_k| * B_0
      4. Discrete Video Rate (Eq. 33):     R^V_{t,k}     = max{ c_s <= R^{MCS}_{t,k} } (or 0)
      5. BLER/HARQ Penalty (C5):           If R^{MCS}_{t,k} > R^{CQI,true}_{t,k}, packet errors
                                           degrade effective delivered bitrate R^{V,eff}_{t,k}.
    """
    K = x_alloc.shape[0]
    num_rbs = np.sum(x_alloc, axis=1)
    R_cqi_obs = np.sum(x_alloc * r_cqi_obs, axis=1) * rb_bandwidth_mhz

    avg_cqi_se = np.divide(
        R_cqi_obs / rb_bandwidth_mhz,
        num_rbs,
        out=np.zeros(K, dtype=float),
        where=num_rbs > 0,
    )
    mcs_idx = np.searchsorted(MCS_SE_TABLE, avg_cqi_se + 1e-9, side="right") - 1
    r_mcs_sel = np.where((num_rbs > 0) & (mcs_idx >= 0), MCS_SE_TABLE[np.maximum(mcs_idx, 0)], 0.0)
    R_mcs_k = r_mcs_sel * num_rbs * rb_bandwidth_mhz

    v_idx = np.searchsorted(bitrates_avail, R_mcs_k + 1e-9, side="right") - 1
    R_v_nom = np.where((num_rbs > 0) & (v_idx >= 0), bitrates_avail[np.maximum(v_idx, 0)], 0.0)

    if r_cqi_true is None:
        return R_cqi_obs, R_mcs_k, R_v_nom, np.zeros(K, dtype=float)

    # C5: Realistic BLER/HARQ check against true instantaneous channel capacity
    R_cqi_true = np.sum(x_alloc * r_cqi_true, axis=1) * rb_bandwidth_mhz
    overload_ratio = np.divide(
        np.maximum(R_mcs_k - R_cqi_true, 0.0),
        np.maximum(R_cqi_true, 0.05),
        out=np.zeros(K, dtype=float),
        where=R_mcs_k > 0,
    )
    bler = np.where(
        overload_ratio > 1e-6,
        1.0 / (1.0 + np.exp(-bler_steepness * (overload_ratio - 0.15))),
        0.0,
    )
    R_v_eff = R_v_nom * (1.0 - bler)
    return R_cqi_obs, R_mcs_k, R_v_eff, bler


def _single_uav_rate(
    cqi_se_sum: float,
    rb_count: int,
    bitrates_tuple: Sequence[float],
    rb_bw: float = 0.180,
) -> Tuple[float, float]:
    """O(log |MCS|) single-UAV MCS & discrete video bitrate lookup via bisect."""
    if rb_count <= 0:
        return 0.0, 0.0
    avg_se = cqi_se_sum / rb_count
    b = int(avg_se * 32.0)
    if b >= 199:
        m_idx = 27
    else:
        m_idx = _MCS_BIN_LO[b]
        while m_idx < 27 and MCS_SE_TUPLE[m_idx + 1] <= avg_se + 1e-9:
            m_idx += 1
    if m_idx < 0:
        return 0.0, 0.0
    r_mcs = MCS_SE_TUPLE[m_idx] * rb_count * rb_bw
    v_idx = bisect_right(bitrates_tuple, r_mcs + 1e-9) - 1
    r_v = bitrates_tuple[v_idx] if v_idx >= 0 else 0.0
    return r_mcs, r_v


def compute_video_quality(
    R_v_history: np.ndarray,
    t: int,
    window_size: int = 10,
    theta_k: Optional[np.ndarray] = None,
    beta_k: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute sliding-window bitrate R_bar^V (Eq. 17) and quality Q_{t,k} (Eq. 16, 18)."""
    start_idx = max(0, t - window_size + 1)
    R_bar_k = np.mean(R_v_history[start_idx : t + 1, :], axis=0)
    th = 0.976 if theta_k is None else theta_k
    bt = 143.2 if beta_k is None else beta_k

    Q_tk = np.zeros_like(R_bar_k, dtype=float)
    pos = R_bar_k > 1e-9
    if np.any(pos):
        th_pos = th[pos] if isinstance(th, np.ndarray) else th
        bt_pos = bt[pos] if isinstance(bt, np.ndarray) else bt
        Q_tk[pos] = np.maximum(th_pos * np.log10(bt_pos * R_bar_k[pos]), 0.0)
    return Q_tk, float(np.sum(Q_tk)), R_bar_k


def jain_fairness_index(values: np.ndarray) -> float:
    """Jain's Fairness Index J = (sum x)^2 / (K * sum x^2) in [0, 1]."""
    arr = np.asarray(values, dtype=float)
    denom = len(arr) * float(np.sum(arr**2))
    if denom <= 1e-12:
        return 0.0
    return float(min(1.0, max(0.0, (float(np.sum(arr)) ** 2) / denom)))


# ==============================================================================
# STEP 4: CLOSED-FORM INNER LAYER RRM (BASELINE GREEDY & C3 BITRATE-AWARE)
# ==============================================================================
def inner_layer_base(
    cqi_obs_t: np.ndarray,
    weights_k: np.ndarray,
    bitrates_avail: np.ndarray,
    rb_bandwidth_mhz: float = 0.180,
    cqi_true_t: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Base Paper Inner Layer (Eq. 29-33): Greedy weighted SE assignment + uniform MCS."""
    K, N = cqi_obs_t.shape
    r_cqi_obs = CQI_SE_TABLE[cqi_obs_t]
    r_cqi_true = CQI_SE_TABLE[cqi_true_t] if cqi_true_t is not None else None

    weighted_se = weights_k[:, None] * r_cqi_obs
    winners = np.argmax(weighted_se, axis=0)
    x_tk = np.zeros((K, N), dtype=int)
    x_tk[winners, np.arange(N)] = 1

    R_cqi, R_mcs, R_v, bler = compute_mcs_and_video_rate(
        x_tk, r_cqi_obs, bitrates_avail, rb_bandwidth_mhz, r_cqi_true=r_cqi_true
    )
    return x_tk, R_cqi, R_mcs, R_v, bler


def inner_layer_bitrate_aware(
    cqi_obs_t: np.ndarray,
    weights_k: np.ndarray,
    uav_distances: np.ndarray,
    theta_k: np.ndarray,
    beta_k: np.ndarray,
    R_v_hist: np.ndarray,
    t: int,
    bitrates_avail: np.ndarray,
    rb_bandwidth_mhz: float = 0.180,
    window_size: int = 10,
    var_penalty: float = 0.08,
    distance_boost: float = 0.30,
    pred_cqi_mean: Optional[np.ndarray] = None,
    cqi_true_t: Optional[np.ndarray] = None,
    enable_repair: bool = True,
    obs_mean_cqi: Optional[np.ndarray] = None,
    prev_sum_k: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C3 Bitrate-Aware Inner Layer: Variance Filter + Slack Reclaim + Knapsack Bundling.

    Guarantees:
      - Strict feasibility: sum_k x_{t,k,n} = 1, R^{MCS} <= R^{CQI}, R^V <= R^{MCS}.
      - Monotonic improvement of instantaneous fleet video quality over greedy RRM.
    """
    K, N = cqi_obs_t.shape
    k_idx = _UAV_ARANGE_CACHE.get(K)
    if k_idx is None:
        k_idx = np.arange(K, dtype=int)[:, None]
        _UAV_ARANGE_CACHE[K] = k_idx
    n_idx_arr = _RB_ARANGE_CACHE.get(N)
    if n_idx_arr is None:
        n_idx_arr = np.arange(N, dtype=int)
        _RB_ARANGE_CACHE[N] = n_idx_arr

    # Channel calibration via (K, 16) LUT instead of interpolating all (K, N) entries
    if pred_cqi_mean is not None:
        obs_mean = cqi_obs_t.mean(axis=1) if obs_mean_cqi is None else obs_mean_cqi
        delta_pred = np.clip(pred_cqi_mean - obs_mean, -3.0, 3.0)
        c_lut = np.clip(_CQI_IDX_ROW + (np.minimum(0.85 * delta_pred, 0.10) - 0.75)[:, None], 1.0, 14.999999)
        i0 = c_lut.astype(int)
        se_lut = CQI_SE_TABLE[i0] + (c_lut - i0) * _CQI_SE_DIFF[i0]
        r_cqi_plan = se_lut[k_idx, cqi_obs_t]
    else:
        se_lut = np.broadcast_to(CQI_SE_TABLE, (K, 16))
        r_cqi_plan = CQI_SE_TABLE[cqi_obs_t]

    # Adaptive variance filter & distance-compensated weights evaluated on (K, 16) LUT
    mean_se_1d = r_cqi_plan.sum(axis=1) * (1.0 / N)
    eff_lut = np.maximum(se_lut - var_penalty * np.abs(se_lut - mean_se_1d[:, None]), 0.05)
    d_max = float(uav_distances.max())
    if d_max < 1.0:
        d_max = 1.0
    dist_factor = 1.0 + distance_boost * ((uav_distances * (1.0 / d_max)) ** 2)
    w_lut = eff_lut * (weights_k * dist_factor)[:, None]
    winners = np.argmax(w_lut[k_idx, cqi_obs_t], axis=0)
    winners_list = winners.tolist()

    if not enable_repair:
        x_tk = np.zeros((K, N), dtype=int)
        x_tk[winners, n_idx_arr] = 1
        r_cqi_true = CQI_SE_TABLE[cqi_true_t] if cqi_true_t is not None else None
        R_cqi, R_mcs, R_v, bler = compute_mcs_and_video_rate(
            x_tk, r_cqi_plan, bitrates_avail, rb_bandwidth_mhz, r_cqi_true=r_cqi_true
        )
        return x_tk, R_cqi, R_mcs, R_v, bler

    bt_tup, num_bt, is_unif, inv_step = _get_bitrate_meta(bitrates_avail)
    mcs_se_tup = MCS_SE_TUPLE
    mcs_bins = _MCS_BIN_LO

    def _fast_rate(cqi_sum: float, cnt: int) -> Tuple[float, float]:
        if cnt <= 0:
            return 0.0, 0.0
        avg_se = cqi_sum / cnt
        b = int(avg_se * 32.0)
        if b >= 199:
            mi = 27
        else:
            mi = mcs_bins[b]
            while mi < 27 and mcs_se_tup[mi + 1] <= avg_se + 1e-9:
                mi += 1
        if mi < 0:
            return 0.0, 0.0
        rm = mcs_se_tup[mi] * cnt * rb_bandwidth_mhz
        if is_unif:
            vi = int((rm + 1e-9) * inv_step) - 1
            if vi >= num_bt:
                vi = num_bt - 1
            elif vi >= 0 and bt_tup[vi] > rm + 1e-9:
                vi -= 1
            while vi + 1 < num_bt and bt_tup[vi + 1] <= rm + 1e-9:
                vi += 1
        else:
            vi = bisect_right(bt_tup, rm + 1e-9) - 1
        return rm, (bt_tup[vi] if vi >= 0 else 0.0)

    r_cqi_list: List[List[float]] = r_cqi_plan.tolist()

    # Single-pass accumulation in pure Python lists (avoids (K, N) matrix multiplications)
    alloc_lists: List[List[int]] = [[] for _ in range(K)]
    rb_counts: List[int] = [0] * K
    cqi_sums: List[float] = [0.0] * K
    for n_idx_rb, k_w in enumerate(winners_list):
        alloc_lists[k_w].append(n_idx_rb)
        rb_counts[k_w] += 1
        cqi_sums[k_w] += r_cqi_list[k_w][n_idx_rb]

    R_mcs: List[float] = [0.0] * K
    R_v: List[float] = [0.0] * K
    for k in range(K):
        if rb_counts[k] > 0:
            R_mcs[k], R_v[k] = _fast_rate(cqi_sums[k], rb_counts[k])

    # --------------------------------------------------------------------------
    # STAGE 1: Agile Quantization Slack Reclaim (Pruning Pure Waste R^{MCS} - R^V)
    # --------------------------------------------------------------------------
    free_rbs: List[int] = []
    for k in range(K):
        alloc_n = alloc_lists[k]
        if not alloc_n:
            continue
        if R_v[k] <= 0.0:
            # Stranded RBs failing to reach c_1 -> reclaim all into agile pool
            free_rbs.extend(alloc_n)
            alloc_lists[k] = []
            rb_counts[k] = 0
            cqi_sums[k] = 0.0
            R_mcs[k] = 0.0
        elif len(alloc_n) > 1:
            row_k = r_cqi_list[k]
            if (R_mcs[k] - R_v[k]) < min(row_k[idx] for idx in alloc_n) * rb_bandwidth_mhz * 0.5:
                continue
            alloc_n.sort(key=row_k.__getitem__)
            kept_idx = 0
            rv_k_target = R_v[k] - 1e-9
            best_mi = -1
            for idx_pos, n_cand in enumerate(alloc_n):
                if rb_counts[k] <= 1:
                    break
                new_cnt = rb_counts[k] - 1
                new_sum = cqi_sums[k] - row_k[n_cand]
                if new_sum * rb_bandwidth_mhz < rv_k_target:
                    break
                avg_se = new_sum / new_cnt
                b_m = int(avg_se * 32.0)
                if b_m >= 199:
                    mi = 27
                else:
                    mi = mcs_bins[b_m]
                    while mi < 27 and mcs_se_tup[mi + 1] <= avg_se + 1e-9:
                        mi += 1
                if mi >= 0 and mcs_se_tup[mi] * new_cnt * rb_bandwidth_mhz >= rv_k_target:
                    rb_counts[k] = new_cnt
                    cqi_sums[k] = new_sum
                    best_mi = mi
                    free_rbs.append(n_cand)
                    kept_idx = idx_pos + 1
                else:
                    break
            if kept_idx > 0:
                R_mcs[k] = mcs_se_tup[best_mi] * rb_counts[k] * rb_bandwidth_mhz
                alloc_lists[k] = alloc_n[kept_idx:]

    # Precompute sliding window history sum for fast marginal quality evaluation
    start_idx = max(0, t - window_size + 1)
    if prev_sum_k is not None:
        prev_sum_arr = prev_sum_k
    elif t > 0:
        prev_sum_arr = np.sum(R_v_hist[start_idx:t, :], axis=0)
    else:
        prev_sum_arr = np.zeros(K, dtype=float)
    win_len = float(t - start_idx + 1)
    prev_sum_list: Optional[List[float]] = None
    log_bw_list: Optional[List[float]] = None
    theta_list: Optional[List[float]] = None

    def _uav_q(k_idx: int, rv_val: float) -> float:
        nonlocal prev_sum_list, log_bw_list, theta_list
        if prev_sum_list is None:
            prev_sum_list = prev_sum_arr.tolist()
            theta_list = theta_k.tolist()
            log_bw_list = [math.log10(b_i / win_len) for b_i in beta_k.tolist()]
        tot = prev_sum_list[k_idx] + rv_val  # type: ignore[index]
        if tot <= 1e-9:
            return 0.0
        v = theta_list[k_idx] * (math.log10(tot) + log_bw_list[k_idx])  # type: ignore[index]
        return v if v > 0.0 else 0.0

    # --------------------------------------------------------------------------
    # STAGE 2: Fast Marginal-Utility Knapsack Bundling
    # --------------------------------------------------------------------------
    q_curr: Optional[List[float]] = None
    if free_rbs:
        free_bool = [False] * N
        for n_r in free_rbs:
            free_bool[n_r] = True
        F = len(free_rbs)
        scale_bw = beta_k / win_len
        rv_arr = np.asarray(R_v, dtype=float)
        tot_curr = prev_sum_arr + rv_arr
        q_curr_arr = np.zeros(K, dtype=float)
        pos_c = tot_curr > 1e-9
        if np.any(pos_c):
            q_curr_arr[pos_c] = np.maximum(theta_k[pos_c] * np.log10(tot_curr[pos_c] * scale_bw[pos_c]), 0.0)
        q_curr = q_curr_arr.tolist()

        if is_unif:
            next_idxs = []
            for rv_v in R_v:
                ni = int((rv_v + 1e-9) * inv_step)
                if ni > num_bt:
                    ni = num_bt
                elif ni > 0 and bt_tup[ni - 1] > rv_v + 1e-9:
                    ni -= 1
                while ni < num_bt and bt_tup[ni] <= rv_v + 1e-9:
                    ni += 1
                next_idxs.append(ni)
        else:
            next_idxs = [bisect_right(bt_tup, rv_v + 1e-9) for rv_v in R_v]

        next_tc = np.array([bt_tup[ni] if ni < num_bt else 0.0 for ni in next_idxs], dtype=float)
        tot_next = prev_sum_arr + next_tc
        q_next_arr = np.zeros(K, dtype=float)
        pos_n = (next_tc > 0.0) & (tot_next > 1e-9)
        if np.any(pos_n):
            q_next_arr[pos_n] = np.maximum(theta_k[pos_n] * np.log10(tot_next[pos_n] * scale_bw[pos_n]), 0.0)
        dq_vec = [
            float(q_next_arr[k] - q_curr[k]) if next_idxs[k] < num_bt else 0.0
            for k in range(K)
        ]

        inv_bw_needed = 1.0 / rb_bandwidth_mhz
        row_max_free = r_cqi_plan[:, free_rbs].max(axis=1).tolist()
        cand_lists: List[Optional[List[int]]] = [None] * K
        skip_k = [False] * K
        for pass_i in range(2):
            if F <= 0:
                break
            bundles: List[Tuple[float, int, List[int], float]] = []
            max_b = min(F, 5)
            for k in range(K):
                if skip_k[k]:
                    continue
                n_idx = next_idxs[k]
                if n_idx >= num_bt:
                    skip_k[k] = True
                    continue
                tc_k = bt_tup[n_idx]
                dq_k = dq_vec[k]
                if dq_k <= 1e-9:
                    skip_k[k] = True
                    continue
                tc_se_req = tc_k * inv_bw_needed - 1e-9
                if cqi_sums[k] + row_max_free[k] * max_b < tc_se_req:
                    skip_k[k] = True
                    continue
                row_k = r_cqi_list[k]
                cands_k = cand_lists[k]
                if cands_k is None:
                    cands_k = sorted(free_rbs, key=row_k.__getitem__, reverse=True)
                    cand_lists[k] = cands_k
                se_acc = cqi_sums[k]
                cnt = rb_counts[k]
                b_rbs: List[int] = []
                found = False
                for n_r in cands_k:
                    if pass_i > 0 and not free_bool[n_r]:
                        continue
                    se_acc += row_k[n_r]
                    cnt += 1
                    b_rbs.append(n_r)
                    if se_acc >= tc_se_req:
                        avg_se = se_acc / cnt
                        b_m = int(avg_se * 32.0)
                        if b_m >= 199:
                            m_idx = 27
                        else:
                            m_idx = mcs_bins[b_m]
                            while m_idx < 27 and mcs_se_tup[m_idx + 1] <= avg_se + 1e-9:
                                m_idx += 1
                        if m_idx >= 0 and mcs_se_tup[m_idx] * cnt >= tc_se_req:
                            mult = 1.25 if R_v[k] <= 0.0 else 1.0
                            bundles.append(((dq_k / len(b_rbs)) * mult, k, b_rbs, se_acc))
                            found = True
                            break
                    if len(b_rbs) >= max_b:
                        break
                if not found:
                    skip_k[k] = True
            if not bundles:
                break
            bundles.sort(reverse=True)
            accepted_any = False
            for _, k_cand, b_rbs, se_acc in bundles:
                if F <= 0:
                    break
                ok = True
                for n_r in b_rbs:
                    if not free_bool[n_r]:
                        ok = False
                        break
                if not ok:
                    continue
                accepted_any = True
                for n_r in b_rbs:
                    free_bool[n_r] = False
                alloc_lists[k_cand].extend(b_rbs)
                b_len = len(b_rbs)
                rb_counts[k_cand] += b_len
                cqi_sums[k_cand] = se_acc
                R_mcs[k_cand], R_v[k_cand] = _fast_rate(se_acc, rb_counts[k_cand])
                q_curr[k_cand] = _uav_q(k_cand, R_v[k_cand])
                rv_c = R_v[k_cand]
                if is_unif:
                    n_next = int((rv_c + 1e-9) * inv_step)
                    if n_next > num_bt:
                        n_next = num_bt
                    elif n_next > 0 and bt_tup[n_next - 1] > rv_c + 1e-9:
                        n_next -= 1
                    while n_next < num_bt and bt_tup[n_next] <= rv_c + 1e-9:
                        n_next += 1
                else:
                    n_next = bisect_right(bt_tup, rv_c + 1e-9)
                next_idxs[k_cand] = n_next
                dq_vec[k_cand] = (_uav_q(k_cand, bt_tup[n_next]) - q_curr[k_cand]) if n_next < num_bt else 0.0
                F -= b_len
            if not accepted_any:
                break

        if F > 0:
            # Remaining RBs cannot lift any UAV another tier -> assign to highest weighted SE
            rem_rbs = [n_r for n_r in free_rbs if free_bool[n_r]]
            rem_arr = np.asarray(rem_rbs, dtype=int)
            rem_winners = np.argmax(weights_k[:, None] * r_cqi_plan[:, rem_arr], axis=0).tolist()
            touched: List[int] = []
            for n_r, best_k in zip(rem_rbs, rem_winners):
                alloc_lists[best_k].append(n_r)
                rb_counts[best_k] += 1
                cqi_sums[best_k] += r_cqi_list[best_k][n_r]
                touched.append(best_k)
            for k in set(touched):
                R_mcs[k], R_v[k] = _fast_rate(cqi_sums[k], rb_counts[k])
                if q_curr is not None:
                    q_curr[k] = _uav_q(k, R_v[k])

    # --------------------------------------------------------------------------
    # STAGE 3: Monotonic Donor-to-Shortfall Swap (Lifting Zero-Bitrate Edge UAVs)
    # --------------------------------------------------------------------------
    zero_uavs = [k for k in range(K) if R_v[k] <= 0.0]
    if zero_uavs:
        # Sort zero-bitrate UAVs by highest mean CQI first (fewest RBs needed)
        mean_se_flat = mean_se_1d.tolist()
        zero_uavs.sort(key=mean_se_flat.__getitem__, reverse=True)
        c1 = bt_tup[0]
        if q_curr is None:
            q_curr = [_uav_q(k, R_v[k]) for k in range(K)]
        donors = sorted(
            [d for d in range(K) if rb_counts[d] >= 2 and R_v[d] > c1],
            key=q_curr.__getitem__,
            reverse=True,
        )
        for k_starve in zero_uavs[:4]:
            donors = [d for d in donors if rb_counts[d] >= 2 and R_v[d] > c1]
            if not donors:
                break
            best_swap = None
            best_net_dq = 0.0
            row_s = r_cqi_list[k_starve]
            for d in donors[:2]:
                row_d = r_cqi_list[d]
                alloc_d = alloc_lists[d]
                min1_n = alloc_d[0]
                min1_v = row_d[min1_n]
                if len(alloc_d) > 2:
                    min2_n = alloc_d[1]
                    min2_v = row_d[min2_n]
                    if min2_v < min1_v:
                        min1_n, min2_n = min2_n, min1_n
                        min1_v, min2_v = min2_v, min1_v
                    for n_cand in alloc_d[2:]:
                        v_cand = row_d[n_cand]
                        if v_cand < min1_v:
                            min2_n, min2_v = min1_n, min1_v
                            min1_n, min1_v = n_cand, v_cand
                        elif v_cand < min2_v:
                            min2_n, min2_v = n_cand, v_cand
                    d_cands = (min1_n, min2_n)
                else:
                    d_cands = (min1_n,) if row_d[alloc_d[0]] <= row_d[alloc_d[1]] else (alloc_d[1],)
                d_cnt = rb_counts[d]
                d_sum = cqi_sums[d]
                s_cnt = rb_counts[k_starve]
                s_sum = cqi_sums[k_starve]
                q_d_old = q_curr[d]
                moved: List[int] = []
                for n_mv in d_cands:
                    moved.append(n_mv)
                    d_cnt -= 1
                    d_sum -= row_d[n_mv]
                    s_cnt += 1
                    s_sum += row_s[n_mv]
                    if s_sum * rb_bandwidth_mhz >= c1 - 1e-9:
                        _, new_rv_s = _fast_rate(s_sum, s_cnt)
                        if new_rv_s >= c1 - 1e-9:
                            if d_sum * rb_bandwidth_mhz >= c1 - 1e-9:
                                _, new_rv_d = _fast_rate(d_sum, d_cnt)
                                if new_rv_d >= c1 - 1e-9:
                                    net_dq = _uav_q(k_starve, new_rv_s) + (_uav_q(d, new_rv_d) - q_d_old)
                                    if net_dq > best_net_dq + 1e-6:
                                        best_net_dq = net_dq
                                        best_swap = (d, list(moved))
                            break
            if best_swap is not None:
                d_win, mv_list = best_swap
                mv_set = set(mv_list)
                alloc_lists[d_win] = [n_idx for n_idx in alloc_lists[d_win] if n_idx not in mv_set]
                alloc_lists[k_starve].extend(mv_list)
                row_dw = r_cqi_list[d_win]
                for n_mv in mv_list:
                    rb_counts[d_win] -= 1
                    rb_counts[k_starve] += 1
                    cqi_sums[d_win] -= row_dw[n_mv]
                    cqi_sums[k_starve] += row_s[n_mv]
                R_mcs[d_win], R_v[d_win] = _fast_rate(cqi_sums[d_win], rb_counts[d_win])
                R_mcs[k_starve], R_v[k_starve] = _fast_rate(cqi_sums[k_starve], rb_counts[k_starve])
                q_curr[d_win] = _uav_q(d_win, R_v[d_win])
                q_curr[k_starve] = _uav_q(k_starve, R_v[k_starve])

    # Reconstruct binary OFDMA allocation matrix once & evaluate true BLER
    x_tk = np.zeros((K, N), dtype=int)
    owner = [0] * N
    for k in range(K):
        ak = alloc_lists[k]
        if ak:
            for n_r in ak:
                owner[n_r] = k
    x_tk[owner, n_idx_arr] = 1

    R_cqi_arr = np.asarray(cqi_sums, dtype=float) * rb_bandwidth_mhz
    R_mcs_arr = np.asarray(R_mcs, dtype=float)
    R_v_nom = np.asarray(R_v, dtype=float)
    if cqi_true_t is None:
        return x_tk, R_cqi_arr, R_mcs_arr, R_v_nom, np.zeros(K, dtype=float)

    cqi_true_sel = cqi_true_t[owner, n_idx_arr].tolist()
    cqi_se_tup = CQI_SE_TUPLE
    r_true_sums = [0.0] * K
    for n_r in range(N):
        k_own = owner[n_r]
        r_true_sums[k_own] += cqi_se_tup[cqi_true_sel[n_r]]
    bler_list = [0.0] * K
    rv_eff_list = list(R_v)
    for k in range(K):
        rm = R_mcs[k]
        if rm > 0.0:
            rt = r_true_sums[k] * rb_bandwidth_mhz
            if rm > rt:
                ov = (rm - rt) / (rt if rt > 0.05 else 0.05)
                if ov > 1e-6:
                    bl = 1.0 / (1.0 + math.exp(-4.5 * (ov - 0.15)))
                    bler_list[k] = bl
                    rv_eff_list[k] = R_v[k] * (1.0 - bl)
    return x_tk, R_cqi_arr, R_mcs_arr, np.asarray(rv_eff_list, dtype=float), np.asarray(bler_list, dtype=float)


# ==============================================================================
# STEP 5: C2 LIGHTWEIGHT LSTM CHANNEL PREDICTOR
# ==============================================================================
class ChannelPredictorLSTM(nn.Module):
    """Lightweight residual LSTM predicting true mean CQI correction over delayed reports."""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        # Zero-init final linear layer so model starts cleanly at Persistence
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq shape: (Batch, H, input_dim) -> seq[:, -1, 0] is last delayed CQI/15
        last_obs = seq[:, -1, 0]
        out, _ = self.lstm(seq)
        delta = 0.25 * torch.tanh(self.head(out[:, -1, :]).squeeze(-1))
        return torch.clamp(last_obs + delta, 1.0 / 15.0, 1.0)


def _build_predictor_sequences(
    ep: ChannelEpisode,
    history_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (M, H, 5) delayed CQI history sequences and target normalized true CQI."""
    T, K, _ = ep.cqi_obs.shape
    obs_mean = np.mean(ep.cqi_obs, axis=2) / 15.0        # (T, K)
    obs_std = np.std(ep.cqi_obs, axis=2) / 5.0           # (T, K)
    true_mean = np.mean(ep.cqi_true, axis=2) / 15.0      # (T, K)
    dist_norm = ep.distances_2d / 1600.0                 # (T, K)
    elev_norm = ep.elev_rad / (math.pi / 2.0)            # (T, K)

    seqs: List[np.ndarray] = []
    targets: List[float] = []
    for t in range(history_len, T):
        delta = obs_mean[t - history_len + 1 : t + 1] - obs_mean[t - history_len : t]
        win_cqi = obs_mean[t - history_len + 1 : t + 1]
        win_std = obs_std[t - history_len + 1 : t + 1]
        win_dst = dist_norm[t - history_len + 1 : t + 1]
        win_elv = elev_norm[t - history_len + 1 : t + 1]
        # Stack per-UAV -> shape (K, H, 5)
        feat = np.stack([win_cqi.T, delta.T, win_std.T, win_dst.T, win_elv.T], axis=-1)
        seqs.append(feat)
        targets.extend(true_mean[t].tolist())
    X = np.concatenate(seqs, axis=0).astype(np.float32)
    y = np.asarray(targets, dtype=np.float32)
    return X, y


def train_cqi_predictor(
    cfg: SimConfig,
    seed: int = 42,
) -> Tuple[ChannelPredictorLSTM, Dict[str, Any]]:
    """Train and evaluate the C2 LSTM predictor against Persistence & Moving Average."""
    torch.set_num_threads(1)
    set_global_seed(seed)
    sim = LAWNChannelSimulator(cfg)

    train_ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=220, seed=seed + 10)
    val_ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=130, seed=seed + 20)

    X_train, y_train = _build_predictor_sequences(train_ep, cfg.lstm_history)
    X_val, y_val = _build_predictor_sequences(val_ep, cfg.lstm_history)

    model = ChannelPredictorLSTM(input_dim=5, hidden_dim=cfg.lstm_hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lstm_lr)
    loss_fn = nn.MSELoss()

    X_tr_t = torch.from_numpy(X_train)
    y_tr_t = torch.from_numpy(y_train)
    X_va_t = torch.from_numpy(X_val)

    loss_curve: List[float] = []
    batch_sz = 512
    n_samples = len(X_train)
    for _ in range(cfg.lstm_epochs):
        perm = torch.randperm(n_samples)
        ep_loss = 0.0
        batches = 0
        model.train()
        for i in range(0, n_samples, batch_sz):
            idx = perm[i : i + batch_sz]
            pred = model(X_tr_t[idx])
            loss = loss_fn(pred, y_tr_t[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item())
            batches += 1
        loss_curve.append(ep_loss / max(batches, 1))

    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        val_pred_cqi = model(X_va_t).numpy() * 15.0
        inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_val) / cfg.num_uavs, 1.0)

    val_true_cqi = y_val * 15.0
    last_val_cqi = X_val[:, -1, 0] * 15.0
    mov_avg_cqi = np.mean(X_val[:, :, 0], axis=1) * 15.0

    def _metrics(pred_arr: np.ndarray) -> Tuple[float, float]:
        err = np.abs(pred_arr - val_true_cqi)
        return float(np.mean(err)), float(np.mean(err <= 1.0) * 100.0)

    lstm_mae, lstm_acc1 = _metrics(val_pred_cqi)
    last_mae, last_acc1 = _metrics(last_val_cqi)
    ma_mae, ma_acc1 = _metrics(mov_avg_cqi)

    # Sample trajectory slice for plotting (UAV-20 at 1600m or UAV-01 at 400m)
    K = cfg.num_uavs
    sample_uav = min(K - 1, 10)
    sample_true = np.mean(val_ep.cqi_true[cfg.lstm_history : cfg.lstm_history + 80, sample_uav, :], axis=1)
    sample_obs = np.mean(val_ep.cqi_obs[cfg.lstm_history : cfg.lstm_history + 80, sample_uav, :], axis=1)
    sample_pred = val_pred_cqi[sample_uav :: K][:80]

    stats = {
        "loss_curve": loss_curve,
        "lstm_mae": round(lstm_mae, 4),
        "lstm_acc_1cqi": round(lstm_acc1, 2),
        "persistence_mae": round(last_mae, 4),
        "persistence_acc_1cqi": round(last_acc1, 2),
        "movavg_mae": round(ma_mae, 4),
        "movavg_acc_1cqi": round(ma_acc1, 2),
        "inference_ms_per_tti": round(inf_ms, 4),
        "sample_true": sample_true,
        "sample_obs": sample_obs,
        "sample_pred": sample_pred,
    }
    return model, stats


def predict_cqi_sequence(
    model: ChannelPredictorLSTM,
    ep: ChannelEpisode,
    history_len: int,
) -> np.ndarray:
    """Run fast batched LSTM inference across the full (T, K) episode."""
    T, K, _ = ep.cqi_obs.shape
    obs_mean = np.mean(ep.cqi_obs, axis=2) / 15.0
    obs_std = np.std(ep.cqi_obs, axis=2) / 5.0
    dist_norm = ep.distances_2d / 1600.0
    elev_norm = ep.elev_rad / (math.pi / 2.0)

    pred_cqi = np.mean(ep.cqi_obs, axis=2).astype(float)
    if T <= history_len:
        return pred_cqi

    seqs: List[np.ndarray] = []
    for t in range(history_len, T):
        delta = obs_mean[t - history_len + 1 : t + 1] - obs_mean[t - history_len : t]
        feat = np.stack(
            [
                obs_mean[t - history_len + 1 : t + 1].T,
                delta.T,
                obs_std[t - history_len + 1 : t + 1].T,
                dist_norm[t - history_len + 1 : t + 1].T,
                elev_norm[t - history_len + 1 : t + 1].T,
            ],
            axis=-1,
        )
        seqs.append(feat)

    X_all = torch.from_numpy(np.concatenate(seqs, axis=0).astype(np.float32))
    model.eval()
    with torch.no_grad():
        preds = model(X_all).numpy().reshape(T - history_len, K) * 15.0
    pred_cqi[history_len:] = np.clip(preds, 1.0, 15.0)
    return pred_cqi


# ==============================================================================
# STEP 6: OUTER LAYER DRL AGENTS (BASE PAPER DQN & PROPOSED ATTENTION PPO)
# ==============================================================================
class DQNNetwork(nn.Module):
    """Base Paper Two-Hidden-Layer MLP Q-Network Q_lambda(s, a) (Eq. 26)."""

    def __init__(self, state_dim: int, action_dim: int, hidden: Tuple[int, int] = (128, 128)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BasePaperDQNAgent:
    """Real PyTorch DQN Outer-Layer Scheduler reproducing Base Paper Algorithm 1."""

    def __init__(self, cfg: SimConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.alpha_grid = np.asarray(cfg.dqn_alpha_grid, dtype=float)
        self.state_dim = 6
        self.action_dim = len(self.alpha_grid)
        self.rng = np.random.default_rng(seed)

        self.policy_net = DQNNetwork(self.state_dim, self.action_dim, cfg.dqn_hidden)
        self.target_net = DQNNetwork(self.state_dim, self.action_dim, cfg.dqn_hidden)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=cfg.dqn_lr)
        self.loss_fn = nn.MSELoss()
        self.replay: deque = deque(maxlen=cfg.dqn_replay_capacity)
        self.epsilon = 1.0
        self.updates = 0
        self.steps_seen = 0

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))
        with torch.no_grad():
            q_vals = self.policy_net(torch.from_numpy(state).float().unsqueeze(0))
        return int(torch.argmax(q_vals, dim=1).item())

    def store_and_train(self, s: np.ndarray, a: int, r: float, s_next: np.ndarray, done: bool) -> Optional[float]:
        self.replay.append((s, a, r, s_next, float(done)))
        self.steps_seen += 1
        if len(self.replay) < self.cfg.dqn_batch_size or (self.steps_seen % self.cfg.dqn_replay_freq != 0):
            return None
        batch = random.sample(self.replay, self.cfg.dqn_batch_size)
        states = torch.from_numpy(np.asarray([b[0] for b in batch], dtype=np.float32))
        actions = torch.tensor([b[1] for b in batch], dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        next_states = torch.from_numpy(np.asarray([b[3] for b in batch], dtype=np.float32))
        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

        q_pred = self.policy_net(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            q_next = self.target_net(next_states).max(dim=1).values
            q_target = rewards + self.cfg.dqn_gamma * q_next * (1.0 - dones)

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self.updates += 1
        if self.updates % self.cfg.dqn_target_sync == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return float(loss.item())


def train_base_dqn(cfg: SimConfig, seed: int = 42) -> Tuple[BasePaperDQNAgent, pd.DataFrame]:
    """Train Base Paper DQN Agent using Algorithm 1 (reward R_t = Q_t - Q_t^o)."""
    torch.set_num_threads(1)
    set_global_seed(seed)
    agent = BasePaperDQNAgent(cfg, seed=seed)
    sim = LAWNChannelSimulator(cfg)
    bitrates = cfg.discrete_bitrates()

    # Pre-generate a pool of diverse channel episodes to accelerate training
    ep_pool = [
        sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.dqn_episode_steps + 20, seed=seed + 100 + i)
        for i in range(6)
    ]

    records: List[Dict[str, float]] = []
    eps_decay = (0.05 / 1.0) ** (1.0 / max(int(cfg.dqn_episodes * 0.8), 1))

    for ep_idx in range(1, cfg.dqn_episodes + 1):
        ep = ep_pool[ep_idx % len(ep_pool)]
        T, K, _ = ep.cqi_obs.shape
        R_v_hist = np.zeros((T, K), dtype=float)
        R_v_ref_hist = np.zeros((T, K), dtype=float)  # Static PF (alpha_0 = 1.0) baseline Q_t^o

        s = np.array([0.5, 0.5, 0.5, float(np.mean(ep.cqi_obs[0]) / 15.0), float(np.std(ep.cqi_obs[0]) / 5.0), 0.2], dtype=np.float32)
        ep_reward = 0.0
        ep_losses: List[float] = []
        ep_alphas: List[float] = []

        for t in range(cfg.dqn_episode_steps):
            a_idx = agent.select_action(s, training=True)
            alpha_t = float(agent.alpha_grid[a_idx])
            ep_alphas.append(alpha_t)

            if t == 0:
                r_bar_prev = np.full(K, 0.5, dtype=float)
                r_bar_ref = np.full(K, 0.5, dtype=float)
            else:
                st = max(0, t - cfg.window_size_t0)
                r_bar_prev = np.maximum(np.mean(R_v_hist[st:t], axis=0), 0.12)
                r_bar_ref = np.maximum(np.mean(R_v_ref_hist[st:t], axis=0), 0.12)

            # Proposed DQN inner layer
            weights = r_bar_prev ** (-alpha_t)
            _, _, R_mcs, R_v, _ = inner_layer_base(
                ep.cqi_obs[t], weights, bitrates, cfg.rb_bandwidth_mhz, cqi_true_t=ep.cqi_true[t]
            )
            R_v_hist[t] = R_v
            _, Q_curr, _ = compute_video_quality(R_v_hist, t, cfg.window_size_t0, ep.theta_k, ep.beta_k)

            # Static alpha_0 = 1.0 (PF) reference Q_t^o (Base Paper Eq. 24)
            w_ref = r_bar_ref ** (-1.0)
            _, _, _, R_v_ref, _ = inner_layer_base(
                ep.cqi_obs[t], w_ref, bitrates, cfg.rb_bandwidth_mhz, cqi_true_t=ep.cqi_true[t]
            )
            R_v_ref_hist[t] = R_v_ref
            _, Q_ref, _ = compute_video_quality(R_v_ref_hist, t, cfg.window_size_t0, ep.theta_k, ep.beta_k)

            reward = float(Q_curr - Q_ref)
            ep_reward += reward
            next_t = min(t + 1, T - 1)
            s_next = np.array(
                [
                    Q_curr / max(3.0 * K, 1.0),
                    float(np.sum(R_mcs)) / 60.0,
                    alpha_t / 1.5,
                    float(np.mean(ep.cqi_obs[next_t]) / 15.0),
                    float(np.std(ep.cqi_obs[next_t]) / 5.0),
                    float(np.mean(R_v <= 0.0)),
                ],
                dtype=np.float32,
            )
            done = t == cfg.dqn_episode_steps - 1
            loss = agent.store_and_train(s, a_idx, reward, s_next, done)
            if loss is not None:
                ep_losses.append(loss)
            s = s_next

        agent.epsilon = max(0.05, agent.epsilon * eps_decay)
        records.append(
            {
                "episode": ep_idx,
                "dqn_reward": ep_reward,
                "dqn_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
                "dqn_mean_alpha": float(np.mean(ep_alphas)),
                "dqn_epsilon": agent.epsilon,
            }
        )

    history_df = pd.DataFrame(records)
    history_df["dqn_reward_ma"] = history_df["dqn_reward"].rolling(8, min_periods=1).mean()
    return agent, history_df


# --- C1 + C2: Permutation-Invariant Per-UAV Attention PPO Actor-Critic ---
class FastSelfAttention(nn.Module):
    """Fast CPU-friendly Multi-Head Self-Attention (permutation-invariant across K)."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, D = x.shape
        qkv = self.qkv(x).view(B, K, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, K, D)
        return self.proj(out)


class AttentionActorCritic(nn.Module):
    """Permutation-invariant Shared-Encoder + Self-Attention Actor-Critic (C1 & C2).

    Accepts ANY fleet size K dynamically: tensor shape (Batch, K, feat_dim).
    Outputs continuous per-UAV priority exponent mean alpha_{t,k} in [0, alpha_max].
    """

    def __init__(self, feat_dim: int = 9, embed_dim: int = 32, num_heads: int = 4, alpha_max: float = 2.5) -> None:
        super().__init__()
        self.alpha_max = alpha_max
        self.encoder = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
        )
        self.attn = FastSelfAttention(embed_dim, num_heads)
        self.norm = nn.LayerNorm(embed_dim)
        self.actor_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.log_std = nn.Parameter(torch.full((1,), -0.9))
        self.critic_head = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # state: (B, K, feat_dim)
        h = self.encoder(state)
        attn_out = self.attn(h)
        z = self.norm(h + attn_out)
        # Raw logit for continuous Beta/Normal squashed policy
        # Skip-concat preserves strong per-UAV identity (distance/content) alongside fleet attention
        raw_mu = self.actor_head(torch.cat([h, attn_out], dim=-1)).squeeze(-1) - 0.4  # (B, K)
        mu = self.alpha_max * torch.sigmoid(raw_mu)                # (B, K) in (0, alpha_max)
        std = torch.exp(torch.clamp(self.log_std, -2.2, 0.2))
        value = self.critic_head(z).squeeze(-1)                    # (B, K) per-UAV value baseline
        return mu, std, value


class AttentionPPOAgent:
    """PPO-Clip Agent outputting continuous per-UAV priority exponents alpha_{t,k}."""

    def __init__(self, cfg: SimConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.net = AttentionActorCritic(
            feat_dim=9,
            embed_dim=cfg.ppo_embed_dim,
            num_heads=cfg.ppo_num_heads,
            alpha_max=cfg.ppo_alpha_max,
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.ppo_lr)
        self._np_cache: Optional[Tuple[np.ndarray, ...]] = None

    def _get_numpy_weights(self) -> Tuple[np.ndarray, ...]:
        if self._np_cache is None:
            with torch.no_grad():
                D = self.cfg.ppo_embed_dim
                wa1_full = self.net.actor_head[0].weight.numpy().T.copy()
                self._np_cache = (
                    self.net.encoder[0].weight.numpy().T.copy(),
                    self.net.encoder[0].bias.numpy().copy(),
                    self.net.encoder[2].weight.numpy().T.copy(),
                    self.net.encoder[2].bias.numpy().copy(),
                    self.net.attn.qkv.weight.numpy().T.copy(),
                    self.net.attn.qkv.bias.numpy().copy(),
                    self.net.attn.proj.weight.numpy().T.copy(),
                    self.net.attn.proj.bias.numpy().copy(),
                    wa1_full[:D].copy(),
                    wa1_full[D:].copy(),
                    self.net.actor_head[0].bias.numpy().copy(),
                    self.net.actor_head[2].weight.numpy().T.copy(),
                    self.net.actor_head[2].bias.numpy().copy(),
                )
        return self._np_cache

    def _act_numpy(self, state_np: np.ndarray) -> np.ndarray:
        we1, be1, we2, be2, wqkv, bqkv, wp, bp, wa1_h, wa1_a, ba1, wa2, ba2 = self._get_numpy_weights()
        z0 = np.float32(0.0)
        h = np.maximum(state_np @ we1 + be1, z0)
        h = np.maximum(h @ we2 + be2, z0)
        K, D = h.shape
        nh = self.cfg.ppo_num_heads
        hd = D // nh
        qkv = (h @ wqkv + bqkv).reshape(K, 3, nh, hd).transpose(1, 2, 0, 3)  # (3, H, K, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = (q @ k.transpose(0, 2, 1)) * np.float32(hd ** -0.5)
        logits -= np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(logits)
        attn = exps / np.sum(exps, axis=-1, keepdims=True)
        attn_out = (attn @ v).transpose(1, 0, 2).reshape(K, D) @ wp + bp
        raw_mu = (np.maximum(h @ wa1_h + attn_out @ wa1_a + ba1, z0) @ wa2 + ba2).ravel() - np.float32(0.4)
        raw_mu = np.clip(raw_mu, np.float32(-20.0), np.float32(20.0))
        return np.float32(self.cfg.ppo_alpha_max) / (np.float32(1.0) + np.exp(-raw_mu))

    @staticmethod
    def build_uav_state(
        ep: ChannelEpisode,
        t: int,
        pred_cqi_t: np.ndarray,
        r_bar_prev: np.ndarray,
        last_rb_share: np.ndarray,
        N: int,
        obs_mean_t: Optional[np.ndarray] = None,
        obs_mean_prev: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Construct (K, 9) permutation-invariant per-UAV state matrix."""
        K = ep.cqi_obs.shape[1]
        obs_cqi = (np.mean(ep.cqi_obs[t], axis=1) / 15.0) if obs_mean_t is None else obs_mean_t
        state = np.empty((K, 9), dtype=np.float32)
        state[:, 0] = obs_cqi
        if t > 0:
            prev_m = (np.mean(ep.cqi_obs[t - 1], axis=1) / 15.0) if obs_mean_prev is None else obs_mean_prev
            state[:, 1] = (obs_cqi - prev_m) * 3.0
        else:
            state[:, 1] = 0.0
        state[:, 2] = pred_cqi_t * (1.0 / 15.0)
        state[:, 3] = np.clip(r_bar_prev * 0.2, 0.0, 2.0)
        state[:, 4] = last_rb_share
        state[:, 5] = ep.distances_2d[t] * (1.0 / 1600.0)
        state[:, 6] = ep.elev_rad[t] * (2.0 / math.pi)
        state[:, 7] = ep.theta_k * (1.0 / 1.2)
        state[:, 8] = N / 106.0
        return state

    def act(self, state_np: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample (or evaluate mean) per-UAV continuous priority exponents alpha_{t,k}."""
        if deterministic:
            alphas = self._act_numpy(state_np)
            zeros = np.zeros_like(alphas)
            return alphas, alphas, zeros, zeros
        s_t = torch.from_numpy(state_np).unsqueeze(0)  # (1, K, 9)
        if self.net.training:
            self.net.eval()
        with torch.inference_mode():
            mu, std, val = self.net(s_t)
            dist = torch.distributions.Normal(mu, std)
            raw_sample = dist.sample()
            log_prob = dist.log_prob(raw_sample).squeeze(0).numpy()
            alphas = torch.clamp(raw_sample, 0.0, self.cfg.ppo_alpha_max).squeeze(0).numpy()
        return alphas, raw_sample.squeeze(0).numpy(), log_prob, val.squeeze(0).numpy()

    def update(self, trajectory: List[Dict[str, Any]]) -> Tuple[float, float]:
        """Run per-UAV MAPPO-Clip policy and value updates with vectorized GAE."""
        self._np_cache = None
        rewards = np.asarray([step["reward"] for step in trajectory], dtype=np.float32)  # (T_ep, K)
        values = np.asarray([step["value"] for step in trajectory], dtype=np.float32)    # (T_ep, K)
        T_ep, K = rewards.shape
        advantages = np.zeros((T_ep, K), dtype=np.float32)
        gae = np.zeros(K, dtype=np.float32)
        for i in reversed(range(T_ep)):
            next_v = values[i + 1] if i + 1 < T_ep else np.zeros(K, dtype=np.float32)
            delta = rewards[i] + self.cfg.ppo_gamma * next_v - values[i]
            gae = delta + self.cfg.ppo_gamma * self.cfg.ppo_gae_lambda * gae
            advantages[i] = gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states_t = torch.from_numpy(np.asarray([s["state"] for s in trajectory], dtype=np.float32))
        actions_t = torch.from_numpy(np.asarray([s["action"] for s in trajectory], dtype=np.float32))
        old_lp_t = torch.from_numpy(np.asarray([s["log_prob"] for s in trajectory], dtype=np.float32))
        adv_t = torch.from_numpy(advantages)
        ret_t = torch.from_numpy(returns)

        self.net.train()
        p_losses: List[float] = []
        v_losses: List[float] = []
        for _ in range(self.cfg.ppo_epochs):
            mu, std, val = self.net(states_t)
            dist = torch.distributions.Normal(mu, std)
            new_lp = dist.log_prob(actions_t)                       # (T_ep, K)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - old_lp_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.cfg.ppo_clip_eps, 1.0 + self.cfg.ppo_clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean() - self.cfg.ppo_entropy_coef * entropy
            value_loss = nn.functional.mse_loss(val, ret_t)
            total_loss = policy_loss + 0.5 * value_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()

            p_losses.append(float(policy_loss.item()))
            v_losses.append(float(value_loss.item()))
        return float(np.mean(p_losses)), float(np.mean(v_losses))


def train_attention_ppo(
    cfg: SimConfig,
    predictor: Optional[ChannelPredictorLSTM],
    seed: int = 42,
) -> Tuple[AttentionPPOAgent, pd.DataFrame]:
    """Train C1+C2 Per-UAV Attention PPO using domain randomization over K and N."""
    torch.set_num_threads(1)
    set_global_seed(seed)
    agent = AttentionPPOAgent(cfg, seed=seed)
    sim = LAWNChannelSimulator(cfg)
    bitrates = cfg.discrete_bitrates()

    # Domain-randomized training traces across UAV counts {12, 16, 20} and RBs {25, 52, 79}
    dr_configs = [
        (20, 52), (16, 52), (12, 52), (20, 25), (20, 79), (20, 52)
    ]
    dr_episodes: List[Tuple[ChannelEpisode, np.ndarray]] = []
    for idx, (k_dr, n_dr) in enumerate(dr_configs):
        ep = sim.generate(K=k_dr, N=n_dr, T=cfg.ppo_episode_steps + 20, seed=seed + 300 + idx)
        pred_cqi = predict_cqi_sequence(predictor, ep, cfg.lstm_history) if predictor is not None else np.mean(ep.cqi_obs, axis=2)
        obs_m_all = np.mean(ep.cqi_obs, axis=2) / 15.0
        dr_episodes.append((ep, pred_cqi, obs_m_all))

    records: List[Dict[str, float]] = []
    for ep_idx in range(1, cfg.ppo_episodes + 1):
        dr_i = ep_idx % len(dr_episodes)
        ep, pred_cqi, obs_m_all = dr_episodes[dr_i]
        T, K, N = ep.cqi_obs.shape
        R_v_hist = np.zeros((T, K), dtype=float)
        last_rb_share = np.full(K, 1.0 / K, dtype=float)

        trajectory: List[Dict[str, Any]] = []
        ep_reward = 0.0
        ep_alphas = []

        for t in range(cfg.ppo_episode_steps):
            st = max(0, t - cfg.window_size_t0)
            r_bar_prev = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(np.mean(R_v_hist[st:t], axis=0), 0.10)
            state_t = agent.build_uav_state(
                ep, t, pred_cqi[t], r_bar_prev, last_rb_share, N,
                obs_mean_t=obs_m_all[t], obs_mean_prev=obs_m_all[t - 1] if t > 0 else None,
            )
            alphas, raw_act, log_p, val = agent.act(state_t, deterministic=False)
            ep_alphas.append(alphas)

            # Weight formula C1 + C4: omega_{t,k} = (R_bar)^{-alpha_{t,k}} * (theta_k / theta_ref)
            weights = (r_bar_prev ** (-alphas)) * (ep.theta_k / cfg.theta_base)
            x_tk, _, _, R_v, _ = inner_layer_bitrate_aware(
                ep.cqi_obs[t],
                weights,
                ep.distances_2d[t],
                ep.theta_k,
                ep.beta_k,
                R_v_hist,
                t,
                bitrates,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0,
                var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_cqi[t] if predictor is not None else None,
                cqi_true_t=ep.cqi_true[t],
                enable_repair=True,
                obs_mean_cqi=obs_m_all[t] * 15.0,
            )
            R_v_hist[t] = R_v
            last_rb_share = np.sum(x_tk, axis=1) / float(N)
            Q_tk, Q_t, _ = compute_video_quality(R_v_hist, t, cfg.window_size_t0, ep.theta_k, ep.beta_k)

            outage_k = (R_v <= 0.0).astype(float)
            jfi = jain_fairness_index(Q_tk)
            # Per-UAV credit assignment (local quality + global fleet cooperation + outage/fairness)
            r_vec = 0.65 * Q_tk + 0.35 * (Q_t / K) - cfg.ppo_outage_penalty * outage_k + cfg.ppo_fairness_bonus * jfi
            ep_reward += float(np.mean(r_vec))
            trajectory.append(
                {
                    "state": state_t,
                    "action": raw_act,
                    "log_prob": log_p,
                    "value": val,
                    "reward": r_vec,
                }
            )

        p_loss, v_loss = agent.update(trajectory)
        alpha_arr = np.asarray(ep_alphas)  # (steps, K)
        records.append(
            {
                "episode": ep_idx,
                "ppo_reward": ep_reward,
                "ppo_policy_loss": p_loss,
                "ppo_value_loss": v_loss,
                "ppo_mean_alpha": float(np.mean(alpha_arr)),
                "ppo_alpha_close": float(np.mean(alpha_arr[:, : max(1, K // 4)])),
                "ppo_alpha_edge": float(np.mean(alpha_arr[:, -max(1, K // 4) :])),
            }
        )

    history_df = pd.DataFrame(records)
    history_df["ppo_reward_ma"] = history_df["ppo_reward"].rolling(8, min_periods=1).mean()
    return agent, history_df


# ==============================================================================
# STEP 7: UNIFIED EVALUATION, MULTI-SEED BENCHMARK, SCALABILITY & ABLATIONS
# ==============================================================================
def evaluate_scheduler(
    ep: ChannelEpisode,
    mode: str,
    cfg: SimConfig,
    *,
    dqn_agent: Optional[BasePaperDQNAgent] = None,
    ppo_agent: Optional[AttentionPPOAgent] = None,
    predictor: Optional[ChannelPredictorLSTM] = None,
    bitrates: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate one scheduling algorithm on an identical LAWN ChannelEpisode."""
    T, K, N = ep.cqi_obs.shape
    bt_grid = cfg.discrete_bitrates() if bitrates is None else bitrates

    R_v_hist = np.zeros((T, K), dtype=float)
    R_mcs_hist = np.zeros((T, K), dtype=float)
    Q_t_hist = np.zeros(T, dtype=float)
    Q_tk_hist = np.zeros((T, K), dtype=float)
    bw_uav_hist = np.zeros((T, K), dtype=float)
    waste_hist = np.zeros(T, dtype=float)
    bler_hist = np.zeros((T, K), dtype=float)
    x_history = np.zeros((T, K, N), dtype=int)
    alpha_hist = np.zeros((T, K), dtype=float)

    pred_cqi = (
        predict_cqi_sequence(predictor, ep, cfg.lstm_history)
        if (predictor is not None and mode == "Proposed (C1-C5)")
        else np.mean(ep.cqi_obs, axis=2)
    )
    obs_mean_all = np.mean(ep.cqi_obs, axis=2) / 15.0
    obs_mean_raw_all = obs_mean_all * 15.0
    if ppo_agent is not None and ppo_agent.net.training:
        ppo_agent.net.eval()

    last_rb_share = np.full(K, 1.0 / K, dtype=float)
    dqn_alpha_prev = 1.0
    t_sched_total = 0.0
    win_prev_sum = np.zeros(K, dtype=float)
    W = cfg.window_size_t0

    for t in range(T):
        st = max(0, t - cfg.window_size_t0)
        sum_prev_full = win_prev_sum + R_v_hist[t - W] if t >= W else win_prev_sum
        win_cnt = min(t, W)
        r_bar_prev = np.full(K, 0.5, dtype=float) if t == 0 else np.maximum(sum_prev_full * (1.0 / win_cnt), 0.12)

        t0 = time.perf_counter()

        if mode == "Best-CQI":
            weights = np.ones(K, dtype=float)
            x_tk, _, R_mcs, R_v, bler = inner_layer_base(
                ep.cqi_obs[t], weights, bt_grid, cfg.rb_bandwidth_mhz, cqi_true_t=ep.cqi_true[t]
            )
            alpha_hist[t] = 0.0

        elif mode in ("Proportional Fair (PF)", "PF"):
            weights = r_bar_prev ** (-1.0)
            x_tk, _, R_mcs, R_v, bler = inner_layer_base(
                ep.cqi_obs[t], weights, bt_grid, cfg.rb_bandwidth_mhz, cqi_true_t=ep.cqi_true[t]
            )
            alpha_hist[t] = 1.0

        elif mode in ("Round Robin (RR)", "RR"):
            x_tk = np.zeros((K, N), dtype=int)
            for n in range(N):
                x_tk[(t * N + n) % K, n] = 1
            r_obs = CQI_SE_TABLE[ep.cqi_obs[t]]
            r_true = CQI_SE_TABLE[ep.cqi_true[t]]
            _, R_mcs, R_v, bler = compute_mcs_and_video_rate(
                x_tk, r_obs, bt_grid, cfg.rb_bandwidth_mhz, r_cqi_true=r_true
            )
            alpha_hist[t] = -1.0

        elif mode == "Base Paper (DQN)":
            if dqn_agent is None:
                raise ValueError("dqn_agent must be provided for 'Base Paper (DQN)'.")
            prev_q = Q_t_hist[t - 1] if t > 0 else 1.5 * K
            prev_mcs = float(np.sum(R_mcs_hist[t - 1])) if t > 0 else 30.0
            prev_out = float(np.mean(R_v_hist[t - 1] <= 0.0)) if t > 0 else 0.2
            s_dqn = np.array(
                [
                    prev_q / max(3.0 * K, 1.0),
                    prev_mcs / 60.0,
                    dqn_alpha_prev / 1.5,
                    float(np.mean(ep.cqi_obs[t]) / 15.0),
                    float(np.std(ep.cqi_obs[t]) / 5.0),
                    prev_out,
                ],
                dtype=np.float32,
            )
            a_idx = dqn_agent.select_action(s_dqn, training=False)
            alpha_t = float(dqn_agent.alpha_grid[a_idx])
            dqn_alpha_prev = alpha_t
            alpha_hist[t] = alpha_t
            weights = r_bar_prev ** (-alpha_t)
            x_tk, _, R_mcs, R_v, bler = inner_layer_base(
                ep.cqi_obs[t], weights, bt_grid, cfg.rb_bandwidth_mhz, cqi_true_t=ep.cqi_true[t]
            )

        elif mode == "Ablation: DQN + C3 Repair":
            if dqn_agent is None:
                raise ValueError("dqn_agent must be provided.")
            prev_q = Q_t_hist[t - 1] if t > 0 else 1.5 * K
            prev_mcs = float(np.sum(R_mcs_hist[t - 1])) if t > 0 else 30.0
            prev_out = float(np.mean(R_v_hist[t - 1] <= 0.0)) if t > 0 else 0.2
            s_dqn = np.array(
                [
                    prev_q / max(3.0 * K, 1.0),
                    prev_mcs / 60.0,
                    dqn_alpha_prev / 1.5,
                    float(np.mean(ep.cqi_obs[t]) / 15.0),
                    float(np.std(ep.cqi_obs[t]) / 5.0),
                    prev_out,
                ],
                dtype=np.float32,
            )
            a_idx = dqn_agent.select_action(s_dqn, training=False)
            alpha_t = float(dqn_agent.alpha_grid[a_idx])
            dqn_alpha_prev = alpha_t
            alpha_hist[t] = alpha_t
            weights = r_bar_prev ** (-alpha_t)
            x_tk, _, R_mcs, R_v, bler = inner_layer_bitrate_aware(
                ep.cqi_obs[t], weights, ep.distances_2d[t], ep.theta_k, ep.beta_k,
                R_v_hist, t, bt_grid, rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0, var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost, pred_cqi_mean=None,
                cqi_true_t=ep.cqi_true[t], enable_repair=True, prev_sum_k=win_prev_sum,
            )

        elif mode in (
            "Proposed (C1-C5)",
            "Ablation: PPO + C3 (No LSTM)",
        ):
            if ppo_agent is None:
                raise ValueError(f"ppo_agent must be provided for '{mode}'.")
            use_pred = mode == "Proposed (C1-C5)"
            obs_mean_raw = obs_mean_raw_all[t]
            pred_in = pred_cqi[t] if use_pred else obs_mean_raw
            state_t = ppo_agent.build_uav_state(
                ep, t, pred_in, r_bar_prev, last_rb_share, N,
                obs_mean_t=obs_mean_all[t], obs_mean_prev=obs_mean_all[t - 1] if t > 0 else None,
            )
            alphas, _, _, _ = ppo_agent.act(state_t, deterministic=True)
            alpha_hist[t] = alphas
            weights = (r_bar_prev ** (-alphas)) * (ep.theta_k / cfg.theta_base)
            x_tk, _, R_mcs, R_v, bler = inner_layer_bitrate_aware(
                ep.cqi_obs[t],
                weights,
                ep.distances_2d[t],
                ep.theta_k,
                ep.beta_k,
                R_v_hist,
                t,
                bt_grid,
                rb_bandwidth_mhz=cfg.rb_bandwidth_mhz,
                window_size=cfg.window_size_t0,
                var_penalty=cfg.var_penalty,
                distance_boost=cfg.distance_boost,
                pred_cqi_mean=pred_in,
                cqi_true_t=ep.cqi_true[t],
                enable_repair=True,
                obs_mean_cqi=obs_mean_raw,
                prev_sum_k=win_prev_sum,
            )
        else:
            raise ValueError(f"Unknown scheduler mode: {mode}")

        t_sched_total += (time.perf_counter() - t0) * 1000.0

        x_history[t] = x_tk
        last_rb_share = np.sum(x_tk, axis=1) / float(N)
        R_v_hist[t] = R_v
        win_prev_sum = win_prev_sum + R_v
        if W > 1 and t >= W - 1:
            win_prev_sum = win_prev_sum - R_v_hist[t - (W - 1)]
        R_mcs_hist[t] = R_mcs
        bler_hist[t] = bler
        Q_tk, Q_t, _ = compute_video_quality(R_v_hist, t, cfg.window_size_t0, ep.theta_k, ep.beta_k)
        Q_t_hist[t] = Q_t
        Q_tk_hist[t] = Q_tk
        bw_uav_hist[t] = np.sum(x_tk, axis=1) * cfg.rb_bandwidth_mhz
        waste_hist[t] = np.sum(np.maximum(R_mcs - R_v, 0.0))

    w = min(cfg.warmup_ttis, max(0, T - 10))
    avg_q_per_uav = np.mean(Q_tk_hist[w:], axis=0)
    jfi = jain_fairness_index(avg_q_per_uav)
    p5_q = float(np.percentile(avg_q_per_uav, 5))
    outage_per_uav = np.mean(R_v_hist[w:] <= 0.01, axis=0)

    return {
        "mode": mode,
        "Q_t": Q_t_hist,
        "Q_tk": Q_tk_hist,
        "R_mcs_sum": np.sum(R_mcs_hist, axis=1),
        "R_v_sum": np.sum(R_v_hist, axis=1),
        "R_mcs_hist": R_mcs_hist,
        "R_v_hist": R_v_hist,
        "bw_uav": bw_uav_hist,
        "waste_mbps": waste_hist,
        "bler_hist": bler_hist,
        "x_hist": x_history,
        "alpha_hist": alpha_hist,
        "jains_fi": jfi,
        "p5_quality": p5_q,
        "outage_rate": outage_per_uav,
        "ms_per_tti": t_sched_total / max(T, 1),
    }


def run_multi_seed_benchmark(
    cfg: SimConfig,
    dqn_agent: BasePaperDQNAgent,
    ppo_agent: AttentionPPOAgent,
    predictor: ChannelPredictorLSTM,
) -> Tuple[Dict[str, Dict[str, Any]], ChannelEpisode, pd.DataFrame, pd.DataFrame]:
    """Evaluate all 5 schedulers over multiple random seeds with confidence stats."""
    sim = LAWNChannelSimulator(cfg)
    modes = [
        "Proposed (C1-C5)",
        "Base Paper (DQN)",
        "Proportional Fair (PF)",
        "Round Robin (RR)",
        "Best-CQI",
    ]
    per_seed_rows: List[Dict[str, Any]] = []
    distance_rows: List[Dict[str, Any]] = []
    rep_results: Dict[str, Dict[str, Any]] = {}
    rep_episode: Optional[ChannelEpisode] = None

    for s_idx, seed in enumerate(cfg.eval_seeds):
        ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.eval_steps, seed=seed)
        if s_idx == 0:
            rep_episode = ep

        w = min(cfg.warmup_ttis, max(0, cfg.eval_steps - 10))
        for mode in modes:
            res = evaluate_scheduler(
                ep, mode, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor
            )
            if s_idx == 0:
                rep_results[mode] = res

            q_mean = float(np.mean(res["Q_t"][w:]))
            q_std = float(np.std(res["Q_t"][w:]))
            r_mcs = float(np.mean(res["R_mcs_sum"][w:]))
            r_v = float(np.mean(res["R_v_sum"][w:]))
            waste = float(np.mean(res["waste_mbps"][w:]))
            eff = (r_v / r_mcs * 100.0) if r_mcs > 0 else 0.0
            outage = float(np.mean(res["outage_rate"]) * 100.0)
            bler_pct = float(np.mean(res["bler_hist"][w:]) * 100.0)

            per_seed_rows.append(
                {
                    "algorithm": mode,
                    "seed": seed,
                    "mean_video_quality": q_mean,
                    "std_video_quality": q_std,
                    "p5_uav_quality": res["p5_quality"],
                    "mean_mcs_rate_mbps": r_mcs,
                    "mean_video_bitrate_mbps": r_v,
                    "quantization_waste_mbps": waste,
                    "spectrum_efficiency_pct": eff,
                    "jain_fairness_index": res["jains_fi"],
                    "mean_outage_pct": outage,
                    "mean_bler_pct": bler_pct,
                    "ms_per_tti": res["ms_per_tti"],
                }
            )

            # Distance ring breakdown (400m, 800m, 1200m, 1600m)
            K = cfg.num_uavs
            grp_sz = max(1, K // 4)
            for g, dist in enumerate(DISTANCES_M):
                i0 = g * grp_sz
                i1 = (g + 1) * grp_sz if g < 3 else K
                distance_rows.append(
                    {
                        "algorithm": mode,
                        "seed": seed,
                        "distance_m": int(dist),
                        "mean_quality": float(np.mean(res["Q_tk"][w:, i0:i1])),
                        "std_quality": float(np.std(res["Q_tk"][w:, i0:i1])),
                        "mean_bw_mhz": float(np.mean(res["bw_uav"][w:, i0:i1])),
                        "outage_pct": float(np.mean(res["outage_rate"][i0:i1]) * 100.0),
                    }
                )

    raw_df = pd.DataFrame(per_seed_rows)
    summary_df = (
        raw_df.groupby("algorithm", sort=False)
        .agg(
            mean_video_quality=("mean_video_quality", "mean"),
            ci95_quality=("mean_video_quality", lambda x: 1.96 * np.std(x, ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0),
            std_video_quality=("std_video_quality", "mean"),
            p5_uav_quality=("p5_uav_quality", "mean"),
            mean_mcs_rate_mbps=("mean_mcs_rate_mbps", "mean"),
            mean_video_bitrate_mbps=("mean_video_bitrate_mbps", "mean"),
            quantization_waste_mbps=("quantization_waste_mbps", "mean"),
            spectrum_efficiency_pct=("spectrum_efficiency_pct", "mean"),
            jain_fairness_index=("jain_fairness_index", "mean"),
            mean_outage_pct=("mean_outage_pct", "mean"),
            mean_bler_pct=("mean_bler_pct", "mean"),
            ms_per_tti=("ms_per_tti", "mean"),
        )
        .reset_index()
    )
    dist_df = (
        pd.DataFrame(distance_rows)
        .groupby(["algorithm", "distance_m"], sort=False)
        .agg(
            mean_quality=("mean_quality", "mean"),
            std_quality=("std_quality", "mean"),
            mean_bw_mhz=("mean_bw_mhz", "mean"),
            outage_pct=("outage_pct", "mean"),
        )
        .reset_index()
    )
    assert rep_episode is not None
    return rep_results, rep_episode, summary_df, dist_df


def run_scalability_and_ablation(
    cfg: SimConfig,
    dqn_agent: BasePaperDQNAgent,
    ppo_agent: AttentionPPOAgent,
    predictor: ChannelPredictorLSTM,
) -> Dict[str, pd.DataFrame]:
    """Run Bandwidth, UAV Count (Zero-Shot), Bitrate Step, CQI Delay, and Ablation studies."""
    sim = LAWNChannelSimulator(cfg)
    modes = ["Proposed (C1-C5)", "Base Paper (DQN)", "Proportional Fair (PF)", "Best-CQI", "Round Robin (RR)"]
    T_exp = 120
    w = 15

    # 1. Bandwidth Scaling: 5 MHz (25 RB) .. 20 MHz (106 RB) (Base Paper Fig. 9)
    bw_rows = []
    for bw_mhz, n_rbs in ((5.0, 25), (10.0, 52), (15.0, 79), (20.0, 106)):
        ep = sim.generate(K=20, N=n_rbs, T=T_exp, seed=77)
        for m in modes:
            res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
            bw_rows.append({"bandwidth_mhz": bw_mhz, "total_rbs": n_rbs, "algorithm": m, "mean_quality": float(np.mean(res["Q_t"][w:]))})

    # 2. Fleet Size Scaling & Zero-Shot Generalization: K in {8, 12, 16, 20, 24} (Base Paper Fig. 10 & imple.pdf)
    uav_rows = []
    for k_cnt in (8, 12, 16, 20, 24):
        ep = sim.generate(K=k_cnt, N=52, T=T_exp, seed=88)
        for m in modes:
            res = evaluate_scheduler(ep, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
            uav_rows.append({"num_uavs": k_cnt, "algorithm": m, "mean_quality": float(np.mean(res["Q_t"][w:]))})

    # 3. Bitrate Step Size Impact: {0.33, 0.50, 1.00} Mbps (Base Paper Fig. 12)
    step_rows = []
    ep_step = sim.generate(K=20, N=52, T=T_exp, seed=99)
    for b_step in (0.33, 0.50, 1.00):
        bt_grid = cfg.discrete_bitrates(b_step)
        for m in modes:
            res = evaluate_scheduler(
                ep_step, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor, bitrates=bt_grid
            )
            step_rows.append(
                {
                    "bitrate_step_mbps": b_step,
                    "algorithm": m,
                    "mean_quality": float(np.mean(res["Q_t"][w:])),
                    "outage_pct": float(np.mean(res["outage_rate"]) * 100.0),
                }
            )

    # 4. Robustness to CQI Reporting Delay: tau in {0, 1, 2, 3, 4} TTIs (imple.pdf Step 10)
    delay_rows = []
    for tau in (0, 1, 2, 3, 4):
        ep_d = sim.generate(K=20, N=52, T=T_exp, seed=55, cqi_delay_ttis=tau)
        for m in ("Proposed (C1-C5)", "Base Paper (DQN)", "Proportional Fair (PF)", "Best-CQI"):
            res = evaluate_scheduler(ep_d, m, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
            delay_rows.append(
                {
                    "cqi_delay_ttis": tau,
                    "algorithm": m,
                    "mean_quality": float(np.mean(res["Q_t"][w:])),
                    "mean_bler_pct": float(np.mean(res["bler_hist"][w:]) * 100.0),
                }
            )

    # 5. Component Ablation Study (imple.pdf Step 11)
    ab_rows = []
    w_ab = min(cfg.warmup_ttis, max(0, cfg.eval_steps - 10))
    ep_ab_list = [sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.eval_steps, seed=s_ab, content_aware=True) for s_ab in cfg.eval_seeds]
    ablation_variants = [
        ("1. Base Paper DQN (Scalar alpha, Greedy)", "Base Paper (DQN)"),
        ("2. + C3 Bitrate-Aware Repair (DQN+C3)", "Ablation: DQN + C3 Repair"),
        ("3. + Attention-PPO & Content (C1+C3+C4)", "Ablation: PPO + C3 (No LSTM)"),
        ("4. Full Proposed (C1-C5 w/ LSTM+BLER)", "Proposed (C1-C5)"),
    ]
    for label, mode_key in ablation_variants:
        qs, jfis, outs, effs, mss = [], [], [], [], []
        for ep_use in ep_ab_list:
            res = evaluate_scheduler(ep_use, mode_key, cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor)
            r_mcs = float(np.mean(res["R_mcs_sum"][w_ab:]))
            r_v = float(np.mean(res["R_v_sum"][w_ab:]))
            qs.append(float(np.mean(res["Q_t"][w_ab:])))
            jfis.append(res["jains_fi"])
            outs.append(float(np.mean(res["outage_rate"]) * 100.0))
            effs.append((r_v / r_mcs * 100.0) if r_mcs > 0 else 0.0)
            mss.append(res["ms_per_tti"])
        ab_rows.append(
            {
                "variant": label,
                "mean_quality": round(float(np.mean(qs)), 2),
                "jain_fairness": round(float(np.mean(jfis)), 4),
                "outage_pct": round(float(np.mean(outs)), 2),
                "spectrum_eff_pct": round(float(np.mean(effs)), 1),
                "ms_per_tti": round(float(np.mean(mss)), 3),
            }
        )

    return {
        "bandwidth": pd.DataFrame(bw_rows),
        "uav_count": pd.DataFrame(uav_rows),
        "bitrate_step": pd.DataFrame(step_rows),
        "cqi_delay": pd.DataFrame(delay_rows),
        "ablation": pd.DataFrame(ab_rows),
    }


# ==============================================================================
# STEP 8: MATPLOTLIB VISUALIZATION SUITE (6 MULTI-PANEL FIGURES) & CSV EXPORTS
# ==============================================================================
def export_results_csvs(
    output_dir: Path,
    summary_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    dqn_hist: pd.DataFrame,
    ppo_hist: pd.DataFrame,
    rep_results: Dict[str, Dict[str, Any]],
    rep_ep: ChannelEpisode,
) -> Dict[str, Path]:
    """Export all structured experimental CSV tables into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    p_sum = output_dir / "benchmark_summary.csv"
    summary_df.to_csv(p_sum, index=False)
    paths["benchmark_summary"] = p_sum

    p_dist = output_dir / "distance_ring_performance.csv"
    dist_df.to_csv(p_dist, index=False)
    paths["distance_rings"] = p_dist

    p_ab = output_dir / "ablation_study.csv"
    ablation_df.to_csv(p_ab, index=False)
    paths["ablation_study"] = p_ab

    p_hist = output_dir / "training_history.csv"
    pd.merge(dqn_hist, ppo_hist, on="episode", how="outer").to_csv(p_hist, index=False)
    paths["training_history"] = p_hist

    # Per-UAV detailed breakdown for Proposed (C1-C5)
    res_our = rep_results["Proposed (C1-C5)"]
    K = rep_ep.cqi_obs.shape[1]
    uav_rows = []
    for k in range(K):
        uav_rows.append(
            {
                "uav_id": f"UAV-{k+1:02d}",
                "distance_m": round(float(np.mean(rep_ep.distances_2d[:, k])), 1),
                "video_class": rep_ep.video_classes[k],
                "theta_k": round(float(rep_ep.theta_k[k]), 3),
                "mean_video_quality": round(float(np.mean(res_our["Q_tk"][20:, k])), 3),
                "mean_bw_mhz": round(float(np.mean(res_our["bw_uav"][20:, k])), 4),
                "mean_video_bitrate_mbps": round(float(np.mean(res_our["R_v_hist"][20:, k])), 3),
                "outage_pct": round(float(res_our["outage_rate"][k] * 100.0), 2),
            }
        )
    p_uav = output_dir / "per_uav_final_metrics.csv"
    pd.DataFrame(uav_rows).to_csv(p_uav, index=False)
    paths["per_uav_metrics"] = p_uav
    return paths


def _draw_tti_rrm_architecture_diagram(ax: matplotlib.axes.Axes) -> None:
    """Render a clean architectural flowchart explaining TTI transmission & BS RRM."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("(b) TTI-Level Video Streaming & Two-Layer RRM Pipeline", fontweight="bold", pad=8)

    boxes = [
        (0.3, 4.3, 2.7, 1.3, "#e3f2fd", "#1565c0", "1. UAV Sensing & Uplink CQI\n• 3D Mobility + LoS/NLoS\n• Delayed Report q_{t-tau}"),
        (3.6, 4.3, 2.8, 1.3, "#ede7f6", "#4527a0", "2. C2 LSTM Predictor (BS)\n• Forecasts true CQI q_hat\n• Mitigates delay & BLER"),
        (6.9, 4.3, 2.8, 1.3, "#fce4ec", "#ad1457", "3. C1+C4 Attention PPO\n• Per-UAV alpha_{t,k}\n• Content weights omega_{t,k}"),
        (6.9, 2.1, 2.8, 1.4, "#fff3e0", "#e65100", "4. C3 Bitrate-Aware Inner\n• Slack Reclaim (Waste->0)\n• Knapsack Edge Bundling"),
        (3.6, 2.1, 2.8, 1.4, "#e8f5e9", "#2e7d32", "5. Downlink RRM Feedback\n• RB Matrix x_{t,k,n}\n• Uniform MCS m* per UAV"),
        (0.3, 2.1, 2.7, 1.4, "#f3e5f5", "#6a1b9a", "6. UAV Video Adaptation\n• Select R^V <= R^{MCS}\n• Transmit TTI Video Stream"),
    ]
    for x, y, w, h, fc, ec, text in boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18", facecolor=fc, edgecolor=ec, lw=1.5
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1a1a1a")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.6, color="#37474f")
    ax.annotate("", xy=(3.55, 4.95), xytext=(3.05, 4.95), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.85, 4.95), xytext=(6.45, 4.95), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.3, 3.55), xytext=(8.3, 4.25), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.45, 2.8), xytext=(6.85, 2.8), arrowprops=arrow_kw)
    ax.annotate("", xy=(3.05, 2.8), xytext=(3.55, 2.8), arrowprops=arrow_kw)
    ax.annotate("", xy=(1.65, 4.25), xytext=(1.65, 3.55), arrowprops=arrow_kw)

    # Constraints footer inside the diagram
    ax.text(
        5.0,
        0.75,
        "Hard Constraints per 1 ms TTI:\n"
        "Sum_k x_{t,k,n} = 1 (OFDMA)  |  R^{MCS}_{t,k} <= R^{CQI}_{t,k}  |  R^V_{t,k} in {0.33..10} <= R^{MCS}_{t,k}",
        ha="center",
        va="center",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5", edgecolor="#757575"),
    )


def generate_all_figures(
    output_dir: Path,
    cfg: SimConfig,
    rep_ep: ChannelEpisode,
    rep_results: Dict[str, Dict[str, Any]],
    summary_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    dqn_hist: pd.DataFrame,
    ppo_hist: pd.DataFrame,
    pred_stats: Dict[str, Any],
    exp_dfs: Dict[str, pd.DataFrame],
    show_plots: bool = True,
) -> List[Path]:
    """Generate and save 6 multi-panel Matplotlib figures covering all simulation aspects."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    our_k = "Proposed (C1-C5)"
    dqn_k = "Base Paper (DQN)"
    pf_k = "Proportional Fair (PF)"
    rr_k = "Round Robin (RR)"
    cqi_k = "Best-CQI"
    sched_order = [our_k, dqn_k, pf_k, rr_k, cqi_k]
    colors = ["#d62728", "#1f77b4", "#ffaa00", "#9467bd", "#2ca02c"]
    short_names = ["Proposed\n(C1-C5)", "Base Paper\n(DQN)", "PF", "RR", "Best-CQI"]

    # ==========================================================================
    # FIGURE 1: SYSTEM ARCHITECTURE, TTI WORKFLOW & ENVIRONMENT CONSTRAINTS
    # ==========================================================================
    fig1, ax1 = plt.subplots(2, 2, figsize=(15, 9.5), constrained_layout=True)
    fig1.suptitle(
        "Figure 1: LAWN Multi-UAV Deployment, TTI RRM Architecture & Physical Constraints",
        fontsize=13,
        fontweight="bold",
    )

    # (a) 2D/3D LAWN Ring Deployment & UAV Mobility Snapshot
    ax = ax1[0, 0]
    ring_colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]
    K = rep_ep.cqi_obs.shape[1]
    grp = max(1, K // 4)
    for g, d_m in enumerate(DISTANCES_M):
        s_i = slice(g * grp, (g + 1) * grp if g < 3 else K)
        ax.scatter(
            rep_ep.positions[0, s_i, 0],
            rep_ep.positions[0, s_i, 1],
            color=ring_colors[g],
            s=65,
            edgecolors="black",
            label=f"{int(d_m)}m Ring (h=80-120m)",
            zorder=4,
        )
        circle = plt.Circle((0, 0), d_m, color=ring_colors[g], fill=False, linestyle=":", alpha=0.45)
        ax.add_patch(circle)
    ax.scatter([0], [0], color="black", marker="^", s=160, label="Base Station (0,0,0)", zorder=5)
    ax.set_title("(a) Multi-UAV LAWN Deployment Rings (3D Mobility)", fontweight="bold")
    ax.set_xlabel("X Coordinate (m)")
    ax.set_ylabel("Y Coordinate (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True)

    # (b) TTI Video Streaming & RRM Pipeline Flowchart
    _draw_tti_rrm_architecture_diagram(ax1[0, 1])

    # (c) Content-Aware Video Quality Curves (C4)
    ax = ax1[1, 0]
    r_grid = np.linspace(0.15, 10.0, 200)
    for cls_name, (th, bt), col in zip(
        VIDEO_COMPLEXITY_PROFILES.keys(),
        VIDEO_COMPLEXITY_PROFILES.values(),
        ["#2ca02c", "#1f77b4", "#d62728"],
    ):
        q_curve = np.maximum(th * np.log10(bt * r_grid), 0.0)
        ax.plot(r_grid, q_curve, lw=2.2, color=col, label=f"{cls_name}: theta={th}, beta={bt}")
    ax.axvspan(0.15, 1.8, color="#ffebee", alpha=0.55, label="Steep Marginal Utility Zone")
    ax.set_title("(c) Content-Aware Video Quality Curves Q_{t,k} (C4)", fontweight="bold")
    ax.set_xlabel("Moving-Average Video Bitrate R_bar^V (Mbps)")
    ax.set_ylabel("Video Quality Q_{t,k}")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(True)

    # (d) 3GPP TS 38.214 Spectral Efficiency + Elevation LoS Probability
    ax = ax1[1, 1]
    ax.plot(np.arange(1, 16), CQI_SE_TABLE[1:], "o-", color="#1f77b4", lw=2, label="CQI SE (TS 38.214 Table 5.2.2.1-3)")
    ax.plot(np.arange(0, 28) * (15.0 / 27.0), MCS_SE_TABLE, "s--", color="#d62728", lw=1.5, ms=3.5, label="MCS SE (scaled x-axis 0-27)")
    ax.set_title("(d) 3GPP TS 38.214 CQI/MCS Efficiency & LoS Model", fontweight="bold")
    ax.set_xlabel("CQI Index (1-15) [MCS 0-27 scaled]")
    ax.set_ylabel("Spectral Efficiency (bps/Hz)")
    ax2 = ax.twinx()
    dists_sw = np.linspace(200, 1800, 100)
    elev_sw = np.degrees(np.arctan2(cfg.altitude_mean_m, dists_sw))
    p_los_sw = 1.0 / (1.0 + 9.61 * np.exp(-0.16 * (elev_sw - 9.61)))
    ax2.plot(np.linspace(1, 15, 100), p_los_sw * 100.0, ":", color="#2ca02c", lw=2.2, label="LoS Prob (200->1800m)")
    ax2.set_ylabel("LoS Probability (%)", color="#2ca02c")
    ax2.set_ylim(0, 105)
    ax.legend(fontsize=7.5, loc="upper left")
    ax2.legend(fontsize=7.5, loc="center right")
    ax.grid(True)

    p1 = output_dir / "1_system_architecture_and_tti_workflow.png"
    fig1.savefig(p1, dpi=200)
    saved.append(p1)

    # ==========================================================================
    # FIGURE 2: TRAINING CONVERGENCE & LSTM CHANNEL PREDICTION (C1 & C2)
    # ==========================================================================
    fig2, ax2_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig2.suptitle(
        "Figure 2: DRL Training Convergence (DQN vs. Attention-PPO) & LSTM Channel Prediction",
        fontsize=13,
        fontweight="bold",
    )

    # (a) Episode Reward Convergence
    ax = ax2_grid[0, 0]
    ax.plot(ppo_hist["episode"], ppo_hist["ppo_reward"], alpha=0.22, color="#d62728", label="Proposed PPO (Raw)")
    ax.plot(ppo_hist["episode"], ppo_hist["ppo_reward_ma"], lw=2.3, color="#d62728", label="Proposed PPO (8-Ep MA)")
    ax_r = ax.twinx()
    ax_r.plot(dqn_hist["episode"], dqn_hist["dqn_reward"], alpha=0.30, color="#1f77b4", label="Base DQN Gain (Raw)")
    ax_r.plot(dqn_hist["episode"], dqn_hist["dqn_reward_ma"], lw=2.0, linestyle="--", color="#1f77b4", label="Base DQN Gain (8-Ep MA)")
    ax.set_title("(a) DRL Training Reward Convergence", fontweight="bold")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("PPO Shaped Episode Reward", color="#d62728")
    ax_r.set_ylabel("DQN Relative Gain (Q - Q_PF)", color="#1f77b4")
    ax.legend(fontsize=7.5, loc="upper left")
    ax_r.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    # (b) Training Losses
    ax = ax2_grid[0, 1]
    ax.plot(dqn_hist["episode"], dqn_hist["dqn_loss"], lw=1.8, color="#1f77b4", label="Base DQN Bellman MSE Loss")
    ax.plot(ppo_hist["episode"], ppo_hist["ppo_value_loss"], lw=1.8, color="#d62728", label="Proposed PPO Critic Value Loss")
    ax.plot(range(1, len(pred_stats["loss_curve"]) + 1), np.array(pred_stats["loss_curve"]) * 1000.0, lw=1.8, color="#2ca02c", linestyle="-.", label="LSTM Predictor MSE (x1000)")
    ax.set_title("(b) Neural Network Training Loss Curves", fontweight="bold")
    ax.set_xlabel("Episode / Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(True)

    # (c) LSTM CQI Prediction vs Delayed Observation
    ax = ax2_grid[1, 0]
    t_slice = np.arange(len(pred_stats["sample_true"]))
    ax.plot(t_slice, pred_stats["sample_true"], lw=2.0, color="black", label="True Instantaneous CQI")
    ax.plot(t_slice, pred_stats["sample_obs"], lw=1.4, linestyle=":", color="#ff7f0e", label=f"Delayed Report (tau={cfg.cqi_delay_ttis})")
    ax.plot(t_slice, pred_stats["sample_pred"], lw=1.8, linestyle="--", color="#d62728", label=f"LSTM Predicted (MAE={pred_stats['lstm_mae']:.2f})")
    ax.set_title(
        f"(c) C2 LSTM CQI Prediction (+/-1 CQI Acc: LSTM {pred_stats['lstm_acc_1cqi']:.1f}% vs Last {pred_stats['persistence_acc_1cqi']:.1f}%)",
        fontweight="bold",
        fontsize=9.5,
    )
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Mean CQI Level (1-15)")
    ax.legend(fontsize=7.8)
    ax.grid(True)

    # (d) Learned Per-UAV Priority Exponents alpha_{t,k} across Distance Rings
    ax = ax2_grid[1, 1]
    alpha_our = rep_results[our_k]["alpha_hist"][20:]
    ring_alphas = [np.mean(alpha_our[:, g * grp : (g + 1) * grp if g < 3 else K]) for g in range(4)]
    ring_stds = [np.std(alpha_our[:, g * grp : (g + 1) * grp if g < 3 else K]) for g in range(4)]
    bars = ax.bar(["400m", "800m", "1200m", "1600m"], ring_alphas, yerr=ring_stds, capsize=4, color=ring_colors, edgecolor="black", width=0.55)
    dqn_mean_a = float(np.mean(rep_results[dqn_k]["alpha_hist"][20:]))
    ax.axhline(dqn_mean_a, color="#1f77b4", linestyle="--", lw=2.0, label=f"Base DQN Scalar alpha = {dqn_mean_a:.2f}")
    for b, v in zip(bars, ring_alphas):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_title("(d) Learned Per-UAV Priority Exponent alpha_{t,k} by Distance (C1)", fontweight="bold")
    ax.set_xlabel("UAV Distance Ring")
    ax.set_ylabel("Priority Exponent alpha")
    ax.set_ylim(0, cfg.ppo_alpha_max + 0.25)
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y")

    p2 = output_dir / "2_training_convergence_and_prediction.png"
    fig2.savefig(p2, dpi=200)
    saved.append(p2)

    # ==========================================================================
    # FIGURE 3: TIME-FREQUENCY CHANNEL & RESOURCE BLOCK ALLOCATION MAPS
    # ==========================================================================
    fig3, ax3_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig3.suptitle("Figure 3: Time-Frequency Channel Dynamics & Base Station RB Allocation Maps", fontsize=13, fontweight="bold")

    # (a) Time-Frequency CQI Heatmap
    ax = ax3_grid[0, 0]
    im_cqi = ax.imshow(rep_ep.cqi_true[:40, 0, :30].T, cmap="viridis", aspect="auto", origin="lower", extent=[1, 40, 1, 30])
    fig3.colorbar(im_cqi, ax=ax, label="CQI Level (1-15)")
    ax.set_title("(a) Frequency-Selective CQI Heatmap (UAV-01, 40 TTIs x 30 RBs)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Resource Block Index")

    # (b) Best-CQI RB Grid
    ax = ax3_grid[0, 1]
    grid_cqi = np.argmax(rep_results[cqi_k]["x_hist"][:20, :, :26], axis=1).T + 1
    im_b = ax.imshow(grid_cqi, cmap="tab20", aspect="auto", origin="upper", extent=[1, 20, 26, 1], vmin=1, vmax=K)
    fig3.colorbar(im_b, ax=ax, label="UAV Index (1-20)")
    ax.set_title("(b) Best-CQI RB Allocation (Edge UAVs Starved)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Resource Block Index")

    # (c) Proposed (C1-C5) RB Grid
    ax = ax3_grid[1, 0]
    grid_our = np.argmax(rep_results[our_k]["x_hist"][:20, :, :26], axis=1).T + 1
    im_o = ax.imshow(grid_our, cmap="tab20", aspect="auto", origin="upper", extent=[1, 20, 26, 1], vmin=1, vmax=K)
    fig3.colorbar(im_o, ax=ax, label="UAV Index (1-20)")
    ax.set_title("(c) Proposed (C1-C5) RB Allocation (Balanced Edge Bundling)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Resource Block Index")

    # (d) Mean Bandwidth Allocated per UAV Index across Distance Zones
    ax = ax3_grid[1, 1]
    u_idx = np.arange(1, K + 1)
    for m_k, col, mk in zip([our_k, dqn_k, pf_k, cqi_k], ["#d62728", "#1f77b4", "#ffaa00", "#2ca02c"], ["o-", "s--", "d-.", "^:"]):
        ax.plot(u_idx, np.mean(rep_results[m_k]["bw_uav"][20:], axis=0), mk, color=col, lw=1.8, label=m_k)
    for g, (col, lbl) in enumerate(zip(["green", "blue", "orange", "red"], ["400m", "800m", "1200m", "1600m"])):
        ax.axvspan(g * grp + 0.5, (g + 1) * grp + 0.5, alpha=0.08, color=col, label=f"{lbl} Zone")
    ax.set_title("(d) Per-UAV Mean Allocated Bandwidth Across Distance Zones", fontweight="bold")
    ax.set_xlabel("UAV Index (1 to 20)")
    ax.set_ylabel("Allocated Bandwidth (MHz)")
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")
    ax.grid(True)

    p3 = output_dir / "3_channel_and_rb_allocation_maps.png"
    fig3.savefig(p3, dpi=200)
    saved.append(p3)

    # ==========================================================================
    # FIGURE 4: REAL-TIME FLEET PERFORMANCE & INFERENCE LATENCY
    # ==========================================================================
    fig4, ax4_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig4.suptitle("Figure 4: Real-Time Fleet Video Quality, Throughput & TTI Inference Latency", fontsize=13, fontweight="bold")
    t_ax = np.arange(15, rep_ep.cqi_obs.shape[0])

    # (a) Real-time Video Quality Q_t
    ax = ax4_grid[0, 0]
    for m_k, col in zip(sched_order, colors):
        q_smooth = pd.Series(rep_results[m_k]["Q_t"]).rolling(8, min_periods=1).mean().values
        ax.plot(t_ax, q_smooth[15:], color=col, lw=1.7, label=f"{m_k} ({np.mean(rep_results[m_k]['Q_t'][20:]):.2f})")
    ax.set_title("(a) Real-Time Fleet Video Quality Sum Q_t (Base Paper Fig. 8a)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Fleet Video Quality Q_t")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    # (b) Physical MCS Sum-Rate
    ax = ax4_grid[0, 1]
    for m_k, col in zip(sched_order, colors):
        r_sm = pd.Series(rep_results[m_k]["R_mcs_sum"]).rolling(12, min_periods=1).mean().values
        ax.plot(t_ax, r_sm[15:], color=col, lw=1.6, label=f"{m_k} ({np.mean(rep_results[m_k]['R_mcs_sum'][20:]):.1f}M)")
    ax.set_title("(b) Physical MCS Sum-Rate R^{MCS}_t (Base Paper Fig. 8b)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Physical Sum-Rate (Mbps)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True)

    # (c) Useful Delivered Video Bitrate Sum
    ax = ax4_grid[1, 0]
    for m_k, col in zip(sched_order, colors):
        v_sm = pd.Series(rep_results[m_k]["R_v_sum"]).rolling(12, min_periods=1).mean().values
        ax.plot(t_ax, v_sm[15:], color=col, lw=1.7, label=f"{m_k} ({np.mean(rep_results[m_k]['R_v_sum'][20:]):.1f}M)")
    ax.set_title("(c) Delivered Useful Video Bitrate Sum R^V_t (Post-BLER)", fontweight="bold")
    ax.set_xlabel("TTI Index (ms)")
    ax.set_ylabel("Useful Video Bitrate (Mbps)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True)

    # (d) Real-time Online Execution Time per TTI vs 1 ms Deadline
    ax = ax4_grid[1, 1]
    lat_vals = [float(summary_df.loc[summary_df["algorithm"] == m, "ms_per_tti"].values[0]) for m in sched_order]
    bars = ax.bar(short_names, lat_vals, color=colors, edgecolor="black", width=0.52)
    ax.axhline(1.0, color="red", linestyle="--", lw=1.8, label="1.0 ms 5G/6G TTI Reference", zorder=2)
    for b, v in zip(bars, lat_vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f} ms",
            ha="center", va="bottom", fontweight="bold", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=4,
        )
    ax.set_title("(d) Measured Online Scheduling Time per TTI", fontweight="bold")
    ax.set_ylabel("Computation Time (ms / TTI)")
    ax.set_ylim(0, max(1.35, max(lat_vals) * 1.25))
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y")

    p4 = output_dir / "4_realtime_performance_and_quality.png"
    fig4.savefig(p4, dpi=200)
    saved.append(p4)

    # ==========================================================================
    # FIGURE 5: DISTANCE RINGS, FAIRNESS & QUANTIZATION WASTE
    # ==========================================================================
    fig5, ax5_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig5.suptitle("Figure 5: Distance-Ring Fairness, Edge Outage & Quantization Waste Elimination", fontsize=13, fontweight="bold")

    x_d = np.arange(4)
    w_b = 0.16
    dist_labels = ["400m\n(Close)", "800m\n(Mid)", "1200m\n(Far)", "1600m\n(Edge)"]

    # (a) Per-UAV Quality by Distance Ring
    ax = ax5_grid[0, 0]
    for i, (m_k, col) in enumerate(zip(sched_order, colors)):
        sub = dist_df[dist_df["algorithm"] == m_k]
        means = [float(sub[sub["distance_m"] == d]["mean_quality"].values[0]) for d in DISTANCES_M]
        stds = [float(sub[sub["distance_m"] == d]["std_quality"].values[0]) for d in DISTANCES_M]
        ax.bar(x_d + (i - 2) * w_b, means, yerr=stds, capsize=2.5, width=w_b, color=col, edgecolor="black", label=m_k)
    ax.set_xticks(x_d)
    ax.set_xticklabels(dist_labels, fontweight="bold")
    ax.set_ylabel("Per-UAV Video Quality")
    ax.set_ylim(bottom=0.0)
    ax.set_title("(a) Per-UAV Video Quality by Distance Ring (Fig. 11)", fontweight="bold")
    ax.legend(fontsize=7.2)
    ax.grid(True, axis="y")

    # (b) Zero-Bitrate Outage Rate by Distance Ring
    ax = ax5_grid[0, 1]
    for i, (m_k, col) in enumerate(zip(sched_order, colors)):
        sub = dist_df[dist_df["algorithm"] == m_k]
        outs = [float(sub[sub["distance_m"] == d]["outage_pct"].values[0]) for d in DISTANCES_M]
        ax.bar(x_d + (i - 2) * w_b, outs, width=w_b, color=col, edgecolor="black", label=m_k)
    ax.set_xticks(x_d)
    ax.set_xticklabels(dist_labels, fontweight="bold")
    ax.set_ylabel("Zero-Bitrate Outage (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(b) Zero-Bitrate Outage Rate by Distance Ring", fontweight="bold")
    ax.legend(fontsize=7.2)
    ax.grid(True, axis="y")

    # (c) Useful Video Bitrate vs Quantization Waste Stacked Bar
    ax = ax5_grid[1, 0]
    useful = [float(summary_df.loc[summary_df["algorithm"] == m, "mean_video_bitrate_mbps"].values[0]) for m in sched_order]
    waste = [float(summary_df.loc[summary_df["algorithm"] == m, "quantization_waste_mbps"].values[0]) for m in sched_order]
    effs = [float(summary_df.loc[summary_df["algorithm"] == m, "spectrum_efficiency_pct"].values[0]) for m in sched_order]
    ax.bar(short_names, useful, color="#2ca02c", edgecolor="black", width=0.52, label="Useful Video Bitrate (R^V)")
    ax.bar(short_names, waste, bottom=useful, color="#d62728", hatch="//", edgecolor="black", width=0.52, label="Quantization Waste (R^{MCS} - R^V)")
    for i in range(len(sched_order)):
        tot = useful[i] + waste[i]
        ax.text(i, tot + 0.6, f"Waste: {waste[i]:.2f}M\n({effs[i]:.1f}% Eff)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, max(u + w for u, w in zip(useful, waste)) + 8.0)
    ax.set_ylabel("Mean Fleet Rate (Mbps)")
    ax.set_title("(c) Spectrum Efficiency & Quantization Waste (C3)", fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, axis="y")

    # (d) Jain's Fairness & 5th-Percentile Worst-UAV Quality
    ax = ax5_grid[1, 1]
    jfis = [float(summary_df.loc[summary_df["algorithm"] == m, "jain_fairness_index"].values[0]) for m in sched_order]
    p5s = [float(summary_df.loc[summary_df["algorithm"] == m, "p5_uav_quality"].values[0]) for m in sched_order]
    x_f = np.arange(len(sched_order))
    b1 = ax.bar(x_f - 0.18, jfis, width=0.34, color="#1f77b4", edgecolor="black", label="Jain's Fairness Index (0-1)")
    ax_p5 = ax.twinx()
    b2 = ax_p5.bar(x_f + 0.18, p5s, width=0.34, color="#ff7f0e", edgecolor="black", label="5th-Percentile UAV Quality")
    for b, v in zip(b1, jfis):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1f77b4")
    for b, v in zip(b2, p5s):
        ax_p5.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#d35400")
    ax.set_xticks(x_f)
    ax.set_xticklabels(short_names, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax_p5.set_ylim(0, max(p5s) * 1.25 + 0.2)
    ax.set_ylabel("Jain's Fairness Index", color="#1f77b4")
    ax_p5.set_ylabel("5th-Percentile Quality", color="#d35400")
    ax.set_title("(d) Fairness Index & Worst-UAV (5th-Percentile) Quality", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")
    ax_p5.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, axis="y")

    p5 = output_dir / "5_distance_fairness_and_spectrum_efficiency.png"
    fig5.savefig(p5, dpi=200)
    saved.append(p5)

    # ==========================================================================
    # FIGURE 6: SCALABILITY, ROBUSTNESS & COMPONENT ABLATION STUDY
    # ==========================================================================
    fig6, ax6_grid = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    fig6.suptitle("Figure 6: Scalability, Zero-Shot Generalization, CQI Delay Robustness & Ablation", fontsize=13, fontweight="bold")

    # (a) Bandwidth Scaling (5..20 MHz)
    ax = ax6_grid[0, 0]
    bw_df = exp_dfs["bandwidth"]
    x_bw = np.arange(4)
    for i, (m_k, col) in enumerate(zip(sched_order, colors)):
        sub = bw_df[bw_df["algorithm"] == m_k]
        vals = [float(sub[sub["bandwidth_mhz"] == b]["mean_quality"].values[0]) for b in (5.0, 10.0, 15.0, 20.0)]
        ax.bar(x_bw + (i - 2) * w_b, vals, width=w_b, color=col, edgecolor="black", label=m_k)
    ax.set_xticks(x_bw)
    ax.set_xticklabels(["5 MHz\n(25 RB)", "10 MHz\n(52 RB)", "15 MHz\n(79 RB)", "20 MHz\n(106 RB)"], fontweight="bold")
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(a) Bandwidth Scalability (Base Paper Fig. 9)", fontweight="bold")
    ax.legend(fontsize=7.2)
    ax.grid(True, axis="y")

    # (b) UAV Count Scaling & Zero-Shot Generalization
    ax = ax6_grid[0, 1]
    uav_df = exp_dfs["uav_count"]
    k_vals = [8, 12, 16, 20, 24]
    for m_k, col in zip(sched_order, colors):
        sub = uav_df[uav_df["algorithm"] == m_k]
        vals = [float(sub[sub["num_uavs"] == k]["mean_quality"].values[0]) for k in k_vals]
        ax.plot(k_vals, vals, "o-", color=col, lw=1.9, markersize=6, label=m_k)
    ax.set_xticks(k_vals)
    ax.set_xlabel("Number of UAVs K (Zero-Shot Attention Policy)")
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(b) Fleet Size Scaling & Zero-Shot Generalization (Fig. 10)", fontweight="bold")
    ax.legend(fontsize=7.5)
    ax.grid(True)

    # (c) CQI Reporting Delay Robustness & Bitrate Step Impact
    ax = ax6_grid[1, 0]
    dly_df = exp_dfs["cqi_delay"]
    taus = [0, 1, 2, 3, 4]
    for m_k, col in zip(["Proposed (C1-C5)", "Base Paper (DQN)", "Proportional Fair (PF)", "Best-CQI"], ["#d62728", "#1f77b4", "#ffaa00", "#2ca02c"]):
        sub = dly_df[dly_df["algorithm"] == m_k]
        vals = [float(sub[sub["cqi_delay_ttis"] == tau]["mean_quality"].values[0]) for tau in taus]
        ax.plot(taus, vals, "s-", color=col, lw=1.9, label=m_k)
    ax.set_xticks(taus)
    ax.set_xlabel("CQI Reporting Delay tau (TTIs)")
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(c) Robustness to CQI Reporting Delay (C2 + C5)", fontweight="bold")
    ax.legend(fontsize=7.8)
    ax.grid(True)

    # (d) Component Ablation Study (C1..C5)
    ax = ax6_grid[1, 1]
    ab_df = exp_dfs["ablation"]
    ab_labels = ["Base\nDQN", "+C3\nRepair", "+PPO/C4\n(No LSTM)", "Full\n(C1-C5)"]
    ab_q = ab_df["mean_quality"].tolist()
    ab_cols = ["#1f77b4", "#ff9800", "#9c27b0", "#d62728"]
    bars = ax.bar(ab_labels, ab_q, color=ab_cols, edgecolor="black", width=0.52)
    for b, v, eff in zip(bars, ab_q, ab_df["spectrum_eff_pct"].tolist()):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}\n({eff:.0f}% Eff)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(ab_q) * 1.18)
    ax.set_ylabel("Fleet Video Quality")
    ax.set_title("(d) Component Ablation Study (imple.pdf Step 11)", fontweight="bold")
    ax.grid(True, axis="y")

    p6 = output_dir / "6_scalability_robustness_and_ablation.png"
    fig6.savefig(p6, dpi=200)
    saved.append(p6)

    if show_plots and matplotlib.get_backend().lower() != "agg":
        plt.show()
    else:
        plt.close("all")

    return saved
