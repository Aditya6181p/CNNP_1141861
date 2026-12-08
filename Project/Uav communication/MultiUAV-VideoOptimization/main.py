"""Single Unified Entry Point for Multi-UAV Video Communication Simulation & Optimization.

================================================================================
HOW TO EXECUTE:
  Simply open this file (`main.py`) in PyCharm and click the green Run button!
  No manual multi-script runs or extra CLI flags are required.

WHAT THIS UNIFIED PIPELINE DOES (7 EFFECTIVE STEPS):
  Step 1: Initialize standardized 3GPP LAWN parameters, constraints & seeds
  Step 2: Train C2 Lightweight LSTM Channel Predictor (countering CQI delay)
  Step 3: Train Base Paper Two-Layer DQN Agent (scalar priority exponent alpha_t)
  Step 4: Train Proposed C1+C2+C4 Attention-PPO Agent (per-UAV continuous alpha_{t,k})
  Step 5: Run Multi-Seed Evaluation across all 5 Schedulers & Distance Rings
  Step 6: Run Scalability, Zero-Shot Generalization, Delay Robustness & Ablation Studies
  Step 7: Export Structured CSV Reports & Render 6 Matplotlib Figures (in `results/`)
================================================================================
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Sequence

import simulation


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse optional CLI overrides; defaults run the full pipeline out-of-the-box."""
    parser = argparse.ArgumentParser(
        description="Unified Multi-UAV Video Surveillance Simulation (Base Paper + C1-C5 Extensions).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num-uavs", type=int, default=20, help="Fleet size K across 4 distance rings.")
    parser.add_argument("--total-rbs", type=int, default=52, help="Total Resource Blocks N (52 = 10 MHz).")
    parser.add_argument("--bandwidth-mhz", type=float, default=10.0, help="System bandwidth in MHz.")
    parser.add_argument("--steps", type=int, default=300, help="TTIs per evaluation episode (1 TTI = 1 ms).")
    parser.add_argument("--episodes", type=int, default=45, help="Training episodes for DQN & Attention-PPO.")
    parser.add_argument("--cqi-delay", type=int, default=2, help="CQI feedback reporting delay in TTIs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Destination folder for generated CSVs and Matplotlib PNG figures.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save all Matplotlib figures without opening interactive plot windows.",
    )
    return parser.parse_args(argv)


def print_banner(cfg: simulation.SimConfig) -> None:
    """Print environment parameters, physical constraints, and optimization equations."""
    print("=" * 104)
    print(" UNIFIED MULTI-UAV LAWN VIDEO STREAMING & RRM SIMULATION PIPELINE")
    print(" Baseline: Mao et al. (IEEE JSTSP 2026)  |  Proposed Extension: C1-C5 (imple.pdf)")
    print("=" * 104)
    print("Environment & Physical Constraints:")
    print(f"  * Fleet & Spectrum : K={cfg.num_uavs} UAVs (400/800/1200/1600m, h~{cfg.altitude_mean_m:.0f}m) | "
          f"N={cfg.total_rbs} RBs ({cfg.bandwidth_mhz:.1f} MHz, B0={cfg.rb_bandwidth_mhz*1e3:.0f} kHz)")
    print(f"  * LAWN Channel (C5): 3GPP UMa-AV LoS/NLoS @ {cfg.carrier_freq_ghz:.1f} GHz | Speed={cfg.uav_speed_mps:.1f} m/s | "
          f"CQI Delay={cfg.cqi_delay_ttis} TTIs | BLER Enabled")
    print(f"  * Video Model  (C4): Discrete R^V in {{0.33..{cfg.max_bitrate_mbps:.1f}}} Mbps | T0={cfg.window_size_t0} TTIs | "
          f"3 Content Classes (Low/Med/High)")
    print("  * Hard Constraints : Sum_k x_{t,k,n} = 1 (OFDMA) | R^MCS <= R^CQI | R^V <= R^MCS | Uniform MCS/UAV")
    print(f"  * DRL Training     : DQN & Attention-PPO Episodes={cfg.dqn_episodes} | Eval Seeds={list(cfg.eval_seeds)}")
    print("-" * 104)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the complete unified training, simulation, analysis, and visualization flow."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args(argv)
    if args.num_uavs <= 0 or args.total_rbs <= 0 or args.steps <= 0 or args.episodes <= 0:
        print("Error: num-uavs, total-rbs, steps, and episodes must be positive.", file=sys.stderr)
        return 1

    t_pipeline_start = time.perf_counter()

    # --------------------------------------------------------------------------
    # STEP 1: Build Unified Configuration & Verify Clean Output Directory
    # --------------------------------------------------------------------------
    cfg = simulation.SimConfig(
        num_uavs=args.num_uavs,
        total_rbs=args.total_rbs,
        bandwidth_mhz=args.bandwidth_mhz,
        eval_steps=args.steps,
        dqn_episodes=args.episodes,
        ppo_episodes=args.episodes,
        cqi_delay_ttis=args.cqi_delay,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print_banner(cfg)

    # --------------------------------------------------------------------------
    # STEP 2: Train C2 Lightweight LSTM Channel Predictor
    # --------------------------------------------------------------------------
    print("\n[Step 1/6] Training C2 Lightweight LSTM CQI Predictor...")
    t0 = time.perf_counter()
    predictor, pred_stats = simulation.train_cqi_predictor(cfg, seed=42)
    print(
        f"           -> Done in {time.perf_counter() - t0:.2f}s | "
        f"LSTM MAE={pred_stats['lstm_mae']:.3f} (+/-1 CQI Acc={pred_stats['lstm_acc_1cqi']:.1f}%) "
        f"vs Persistence MAE={pred_stats['persistence_mae']:.3f} ({pred_stats['persistence_acc_1cqi']:.1f}%)"
    )

    # --------------------------------------------------------------------------
    # STEP 3: Train Base Paper Two-Layer DQN Agent (Scalar alpha_t)
    # --------------------------------------------------------------------------
    print(f"\n[Step 2/6] Training Base Paper PyTorch DQN ({cfg.dqn_episodes} episodes)...")
    t0 = time.perf_counter()
    dqn_agent, dqn_hist = simulation.train_base_dqn(cfg, seed=42)
    print(
        f"           -> Done in {time.perf_counter() - t0:.2f}s | "
        f"Final 8-Ep Avg Gain={dqn_hist['dqn_reward_ma'].iloc[-1]:.2f} | "
        f"Mean Alpha={dqn_hist['dqn_mean_alpha'].iloc[-5:].mean():.2f}"
    )

    # --------------------------------------------------------------------------
    # STEP 4: Train Proposed C1+C2+C4 Attention-PPO Agent (Per-UAV Continuous alpha_{t,k})
    # --------------------------------------------------------------------------
    print(f"\n[Step 3/6] Training Proposed Per-UAV Attention-PPO ({cfg.ppo_episodes} domain-randomized episodes)...")
    t0 = time.perf_counter()
    ppo_agent, ppo_hist = simulation.train_attention_ppo(cfg, predictor=predictor, seed=42)
    print(
        f"           -> Done in {time.perf_counter() - t0:.2f}s | "
        f"Final 8-Ep Avg Reward={ppo_hist['ppo_reward_ma'].iloc[-1]:.2f} | "
        f"Alpha Close={ppo_hist['ppo_alpha_close'].iloc[-5:].mean():.2f} vs Edge={ppo_hist['ppo_alpha_edge'].iloc[-5:].mean():.2f}"
    )

    # --------------------------------------------------------------------------
    # STEP 5: Multi-Seed Benchmark Evaluation Across All 5 Schedulers
    # --------------------------------------------------------------------------
    print(f"\n[Step 4/6] Evaluating All 5 Schedulers across {len(cfg.eval_seeds)} Independent Seeds...")
    t0 = time.perf_counter()
    rep_results, rep_ep, summary_df, dist_df = simulation.run_multi_seed_benchmark(
        cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor
    )
    print(f"           -> Done in {time.perf_counter() - t0:.2f}s")

    # --------------------------------------------------------------------------
    # STEP 6: Scalability, Zero-Shot Generalization, Delay Robustness & Ablation
    # --------------------------------------------------------------------------
    print("\n[Step 5/6] Running Bandwidth/UAV Scalability, CQI Delay Robustness & Ablation Studies...")
    t0 = time.perf_counter()
    exp_dfs = simulation.run_scalability_and_ablation(
        cfg, dqn_agent=dqn_agent, ppo_agent=ppo_agent, predictor=predictor
    )
    print(f"           -> Done in {time.perf_counter() - t0:.2f}s")

    # --------------------------------------------------------------------------
    # STEP 7: Print Consolidated Benchmark Tables & Export CSVs + Matplotlib Plots
    # --------------------------------------------------------------------------
    print("\n" + "=" * 104)
    print(f" MULTI-SEED BENCHMARK COMPARISON (Mean across {len(cfg.eval_seeds)} seeds)")
    print("=" * 104)
    print(summary_df.round(3).to_string(index=False))

    print("\n" + "=" * 104)
    print(" DISTANCE-RING QUALITY, BANDWIDTH & OUTAGE BREAKDOWN")
    print("=" * 104)
    print(dist_df.round(3).to_string(index=False))

    print("\n" + "=" * 104)
    print(" ABLATION STUDY (Contribution of C1, C2, C3, C4)")
    print("=" * 104)
    print(exp_dfs["ablation"].to_string(index=False))
    print("=" * 104)

    print("\n[Step 6/6] Exporting CSVs & Rendering 6 Publication-Quality Matplotlib Figures...")
    csv_paths = simulation.export_results_csvs(
        output_dir=args.output_dir,
        summary_df=summary_df,
        dist_df=dist_df,
        ablation_df=exp_dfs["ablation"],
        dqn_hist=dqn_hist,
        ppo_hist=ppo_hist,
        rep_results=rep_results,
        rep_ep=rep_ep,
    )
    for key, p in csv_paths.items():
        print(f"           * CSV [{key:18s}] -> {p.name}")

    plot_paths = simulation.generate_all_figures(
        output_dir=args.output_dir,
        cfg=cfg,
        rep_ep=rep_ep,
        rep_results=rep_results,
        summary_df=summary_df,
        dist_df=dist_df,
        dqn_hist=dqn_hist,
        ppo_hist=ppo_hist,
        pred_stats=pred_stats,
        exp_dfs=exp_dfs,
        show_plots=not args.no_show,
    )
    for p in plot_paths:
        print(f"           * Plot -> {p.name}")

    # Key Improvement Summary
    q_our = float(summary_df.loc[summary_df["algorithm"] == "Proposed (C1-C5)", "mean_video_quality"].values[0])
    q_dqn = float(summary_df.loc[summary_df["algorithm"] == "Base Paper (DQN)", "mean_video_quality"].values[0])
    q_pf = float(summary_df.loc[summary_df["algorithm"] == "Proportional Fair (PF)", "mean_video_quality"].values[0])
    eff_our = float(summary_df.loc[summary_df["algorithm"] == "Proposed (C1-C5)", "spectrum_efficiency_pct"].values[0])
    eff_dqn = float(summary_df.loc[summary_df["algorithm"] == "Base Paper (DQN)", "spectrum_efficiency_pct"].values[0])
    out_our = float(summary_df.loc[summary_df["algorithm"] == "Proposed (C1-C5)", "mean_outage_pct"].values[0])
    out_dqn = float(summary_df.loc[summary_df["algorithm"] == "Base Paper (DQN)", "mean_outage_pct"].values[0])
    ms_our = float(summary_df.loc[summary_df["algorithm"] == "Proposed (C1-C5)", "ms_per_tti"].values[0])

    print("\nKEY FINDINGS:")
    print(f"  * Video Quality Gain : {q_our:.2f} (Proposed C1-C5) vs {q_dqn:.2f} (Base DQN) [+{(q_our/q_dqn - 1)*100:.1f}%] "
          f"& {q_pf:.2f} (PF) [+{(q_our/q_pf - 1)*100:.1f}%]")
    print(f"  * Spectrum Efficiency: {eff_our:.1f}% (Proposed) vs {eff_dqn:.1f}% (Base DQN) via C3 Bitrate-Aware Repair")
    print(f"  * Fleet Outage Rate  : {out_our:.2f}% (Proposed) vs {out_dqn:.2f}% (Base DQN)")
    tti_note = "< 1.0 ms 5G/6G TTI deadline" if ms_our < 1.0 else "near-1 ms TTI on pure-Python CPU"
    print(f"  * Real-Time TTI Speed: {ms_our:.3f} ms/TTI ({tti_note})")
    print(f"  * Total Runtime      : {time.perf_counter() - t_pipeline_start:.2f} seconds")
    print(f"  * Output Directory   : {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
