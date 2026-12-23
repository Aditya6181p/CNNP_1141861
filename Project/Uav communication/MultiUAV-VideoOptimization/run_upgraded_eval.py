"""Comprehensive Multi-Seed Training & Evaluation of Upgraded C1, C2, and C4 (with C3 & C5 Frozen).

Outputs saved to results/upgraded_c1_c2_c4/:
  - config.json
  - main_benchmark_10seeds.csv       (mean, training-seed CI95, channel-seed CI95, QoE, AoI, latency, waste)
  - main_benchmark_raw.csv           (per training_seed x channel_seed rows)
  - paired_significance.csv          (paired t-test & Wilcoxon signed-rank over common seeds)
  - c2_predictor_comparison.csv      (GRU vs Ridge vs LSTM vs Persistence vs Moving Avg across d=0..6, v=5..30)
  - sweep_delay_speed.csv            (d_CQI in {1,2,4,6} and v in {5,12,20,30} m/s)
  - zeroshot_generalization.csv      (K in {8, 12, 16, 20, 24, 32, 40} without retraining)
  - c4_content_heterogeneity.csv     (hetero in {0.0, 1.0, 2.0} + dynamic scenes)
  - robustness_spoofing_test.csv     (CQI-inflation spoofing / corruption resilience + trust scores)
  - complexity_latency.csv           (warmed-up outer ms/TTI, inner ms/TTI, total ms/TTI, p99 ms/TTI, params)
  - training_histories.csv           (learning curves across independent training seeds)
  - ckpt/*.pkl                       (trained model checkpoints for reuse)
  - fig_*.png                        (publication-ready comparison charts)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from uav_opt.agents import (
    train_attention_ppo,
    train_base_dqn,
    train_cqi_predictor,
    train_offpolicy_agent,
)
from uav_opt.agents.predictor import evaluate_predictor_conditions
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig, save_config_json, set_global_seed
from uav_opt.schedulers import evaluate_scheduler

OUT_DIR = ROOT / "results" / "upgraded_c1_c2_c4"
CKPT_DIR = OUT_DIR / "ckpt"
EVAL_SEEDS = (42, 101, 202, 303, 404, 505, 606, 707, 808, 909)
TRAIN_SEEDS = (42, 10049, 20056)


def _ci95(vals: List[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    crit = float(stats.t.ppf(0.975, len(vals) - 1))
    return float(crit * np.std(vals, ddof=1) / math.sqrt(len(vals)))


def _n_params(module: Any) -> int:
    if hasattr(module, "num_params") and callable(module.num_params):
        return int(module.num_params())
    return int(sum(p.numel() for p in module.parameters()))


def _train_worker(task: Tuple[str, SimConfig, int, Any]) -> Tuple[str, int, Any, Any]:
    import torch
    torch.set_num_threads(1)
    name, cfg, seed, predictor = task
    set_global_seed(seed)
    t0 = time.perf_counter()
    if name == "gru":
        res = train_cqi_predictor(replace(cfg, predictor_type="gru"), seed=seed)
    elif name == "ridge":
        res = train_cqi_predictor(replace(cfg, predictor_type="ridge"), seed=seed)
    elif name == "lstm":
        res = train_cqi_predictor(replace(cfg, predictor_type="lstm", predictor_train_episodes=4), seed=seed)
    elif name == "dqn":
        res = train_base_dqn(cfg, seed=seed)
    elif name == "ppo_attn":
        res = train_attention_ppo(cfg, predictor=predictor, seed=seed)
    elif name == "ppo_mlp":
        res = train_attention_ppo(replace(cfg, use_attention=False), predictor=predictor, seed=seed)
    elif name == "ppo_scalar":
        res = train_attention_ppo(replace(cfg, ppo_scalar_alpha=True), predictor=predictor, seed=seed)
    elif name == "sac":
        res = train_offpolicy_agent(cfg, algo="sac", predictor=predictor, seed=seed)
    elif name == "td3":
        res = train_offpolicy_agent(cfg, algo="td3", predictor=predictor, seed=seed)
    elif name == "ddpg":
        res = train_offpolicy_agent(cfg, algo="ddpg", predictor=predictor, seed=seed)
    else:
        raise ValueError(f"Unknown task: {name}")
    dt = time.perf_counter() - t0
    print(f"  [trained] {name:12s} seed={seed:5d} in {dt:6.1f}s", flush=True)
    return name, seed, res[0], res[1]


def _extract(res: Dict[str, Any], w: int, extra: Dict[str, Any]) -> Dict[str, Any]:
    r_mcs = float(np.mean(res["R_mcs_sum"][w:]))
    r_v = float(np.mean(res["R_v_sum"][w:]))
    row = dict(extra)
    row.update({
        "mean_quality": float(np.mean(res["Q_t"][w:])),
        "weighted_qoe": float(res["weighted_qoe"]),
        "q_high": float(res["q_high"]),
        "q_med": float(res["q_med"]),
        "q_low": float(res["q_low"]),
        "outage_pct": float(np.mean(res["outage_rate"]) * 100.0),
        "outage_high_pct": float(res["outage_high_pct"]),
        "jain_fi": float(res["jains_fi"]),
        "p5_quality": float(res["p5_quality"]),
        "sum_mcs_mbps": r_mcs,
        "sum_video_mbps": r_v,
        "spec_eff_pct": (r_v / r_mcs * 100.0) if r_mcs > 0 else 0.0,
        "waste_delivered_mbps": float(np.mean(res["waste_mbps"][w:])),
        "waste_selected_mbps": float(np.mean(res["waste_selected_mbps"][w:])),
        "bler_pct": float(np.mean(res["bler_hist"][w:]) * 100.0),
        "p95_latency_ms": float(res["p95_latency_ms"]),
        "aoi_mean_ms": float(res["aoi_mean_ms"]),
        "aoi_p95_ms": float(res["aoi_p95_ms"]),
        "switches_per_sec": float(res["switches_per_sec"]),
        "switches_per_sec_seg": float(res["switches_per_sec_seg"]),
        "conformal_coverage_pct": float(res["conformal_coverage_pct"]),
        "trust_score_mean": float(res["trust_score_mean"]),
        "outer_ms_per_tti": float(res["outer_ms_per_tti"]),
        "inner_ms_per_tti": float(res["inner_ms_per_tti"]),
        "ms_per_tti": float(res["ms_per_tti"]),
        "p99_ms_per_tti": float(res["p99_ms_per_tti"]),
        "q_std": float(np.std(res["Q_t"][w:])),
    })
    return row


def _summarize(rows: List[Dict[str, Any]], group_cols: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    mcols = [c for c in df.columns if c not in group_cols + ["seed", "training_seed"]]
    per_tr = df.groupby(group_cols + ["training_seed"], sort=False)[mcols].mean().reset_index()
    agg: Dict[str, Any] = {c: (c, "mean") for c in mcols}
    agg["ci95_train"] = ("mean_quality", lambda x: _ci95(list(x)))
    agg["n_train"] = ("training_seed", "nunique")
    out = per_tr.groupby(group_cols, sort=False).agg(**agg).reset_index()
    per_ch = df.groupby(group_cols + ["seed"], sort=False)[["mean_quality"]].mean().reset_index()
    ci_ch = per_ch.groupby(group_cols, sort=False).agg(ci95_chan=("mean_quality", lambda x: _ci95(list(x)))).reset_index()
    return out.merge(ci_ch, on=group_cols, how="left")


def _paired_tests(rows: List[Dict[str, Any]], pairs: List[Tuple[str, str]], metric: str = "mean_quality") -> pd.DataFrame:
    df = pd.DataFrame(rows)
    wide = df.pivot_table(index=["training_seed", "seed"], columns="algorithm", values=metric, aggfunc="mean")
    out = []
    for a, b in pairs:
        if a not in wide.columns or b not in wide.columns:
            continue
        diff_all = (wide[a] - wide[b]).dropna()
        if diff_all.empty:
            continue
        # Test over channel-seed means (always valid for both deterministic and learned pairs)
        d_ch = diff_all.groupby(level="seed").mean().to_numpy()
        mean_d = float(np.mean(d_ch))
        sd = float(np.std(d_ch, ddof=1)) if len(d_ch) > 1 else 0.0
        se = sd / math.sqrt(len(d_ch)) if len(d_ch) > 1 else 0.0
        crit = float(stats.t.ppf(0.975, len(d_ch) - 1)) if len(d_ch) > 1 else 0.0
        p_t = float(stats.ttest_1samp(d_ch, 0.0).pvalue) if sd > 0 else (0.0 if mean_d != 0 else 1.0)
        try:
            p_w = float(stats.wilcoxon(d_ch).pvalue) if np.any(d_ch != 0) else 1.0
        except Exception:
            p_w = p_t
        out.append({
            "A": a, "B": b, "metric": metric, "n_channel_seeds": len(d_ch),
            "mean_diff_A_minus_B": mean_d,
            "ci95_low": mean_d - crit * se, "ci95_high": mean_d + crit * se,
            "p_ttest": p_t, "p_wilcoxon": p_w, "significant_5pct": bool(p_t < 0.05),
        })
    return pd.DataFrame(out)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = SimConfig(
        scenario="a2g",
        run_id="upgraded_c1_c2_c4",
        master_seed=42,
        eval_steps=300,
        eval_seeds=EVAL_SEEDS,
        dqn_episodes=600,
        dqn_episode_steps=100,
        dqn_eps_decay_episodes=360,
        ppo_episodes=350,
        ppo_episode_steps=120,
        ppo_credit="mixed",
        ppo_priority_gain=0.5,
        outer_interval=5,
        predictor_type="gru",
        predictor_train_diverse=True,
        conformal_enabled=True,
        conformal_target_miscoverage=0.15,
        lyap_outage_weight=0.05,
        lyap_aoi_weight=0.05,
        lyap_target_outage=0.15,
    )
    save_config_json(cfg, OUT_DIR, extra={"train_seeds": list(TRAIN_SEEDS), "frozen": ["C3: inner_c3.py", "C5: link.py, channel_a2g.py"]})

    workers = max(1, min((os.cpu_count() or 4) - 2, 6))
    print(f"=== Stage 1: Training C2 Predictors & Base DQN ({len(TRAIN_SEEDS)} seeds, {workers} workers) ===", flush=True)
    stage1_tasks = []
    for s in TRAIN_SEEDS:
        stage1_tasks.append(("gru", cfg, s, None))
        stage1_tasks.append(("ridge", cfg, s, None))
        stage1_tasks.append(("dqn", cfg, s, None))
    stage1_tasks.append(("lstm", cfg, TRAIN_SEEDS[0], None))

    banks: Dict[int, Dict[str, Any]] = {s: {"training_seed": s} for s in TRAIN_SEEDS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, seed, model, hist in pool.map(_train_worker, stage1_tasks):
            banks[seed][name] = model
            banks[seed][f"{name}_hist"] = hist

    print(f"\n=== Stage 2: Training Upgraded Two-Timescale C1 DRL Agents (L={cfg.outer_interval}, {workers} workers) ===", flush=True)
    stage2_tasks = []
    for s in TRAIN_SEEDS:
        pred_gru = banks[s]["gru"]
        for name in ("ppo_attn", "ppo_mlp", "ppo_scalar", "sac", "td3", "ddpg"):
            stage2_tasks.append((name, cfg, s, pred_gru))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, seed, agent, hist in pool.map(_train_worker, stage2_tasks):
            banks[seed][name] = agent
            banks[seed][f"{name}_hist"] = hist

    # Save checkpoints
    for s, b in banks.items():
        with open(CKPT_DIR / f"bank_{s}.pkl", "wb") as fh:
            pickle.dump(b, fh)

    # Save training histories
    h_frames = []
    for s, b in banks.items():
        for name in ("dqn", "ppo_attn", "ppo_mlp", "ppo_scalar", "sac", "td3", "ddpg"):
            hdf = b[f"{name}_hist"].copy()
            hdf["agent"] = name
            hdf["training_seed"] = s
            h_frames.append(hdf)
    pd.concat(h_frames, ignore_index=True).to_csv(OUT_DIR / "training_histories.csv", index=False)

    # 1. C2 Predictor Accuracy Table across d=0..6, v=5..30
    print("\n=== Eval 1: C2 Predictor Accuracy (GRU vs Ridge vs LSTM vs Persistence) ===", flush=True)
    b0 = banks[TRAIN_SEEDS[0]]
    conds = [
        {"cqi_delay_ttis": 0, "uav_speed_mps": 12.0},
        {"cqi_delay_ttis": 1, "uav_speed_mps": 12.0},
        {"cqi_delay_ttis": 2, "uav_speed_mps": 12.0},
        {"cqi_delay_ttis": 4, "uav_speed_mps": 20.0},
        {"cqi_delay_ttis": 6, "uav_speed_mps": 25.0},
    ]
    c2_rows = []
    for m_label, mdl in (("GRU (C2-Upgraded)", b0["gru"]), ("Ridge-AR (Ultra-Fast)", b0["ridge"]), ("LSTM (Legacy)", b0["lstm"])):
        for r in evaluate_predictor_conditions(mdl, cfg, conds, EVAL_SEEDS[:5], T=200):
            if r["predictor"] == "model":
                r["predictor"] = m_label
                c2_rows.append(r)
            elif m_label == "GRU (C2-Upgraded)":
                c2_rows.append(r)
    c2_df = pd.DataFrame(c2_rows)
    c2_df.to_csv(OUT_DIR / "c2_predictor_comparison.csv", index=False)

    # 2. Main 3-Training-Seed x 10-Channel-Seed Benchmark
    print("\n=== Eval 2: Main Multi-Seed Benchmark (3 training seeds x 10 channel seeds) ===", flush=True)
    sim = LAWNChannelSimulator(cfg)
    w = cfg.warmup_ttis
    bench_rows: List[Dict[str, Any]] = []
    cfg_no_pred = replace(cfg, use_predictor=False, conformal_enabled=False)
    cfg_no_conf = replace(cfg, conformal_enabled=False)
    cfg_no_cont = replace(cfg, content_aware=False)
    cfg_no_lyap = replace(cfg, lyap_outage_weight=0.0, lyap_aoi_weight=0.0)

    for s_tr in TRAIN_SEEDS:
        b = banks[s_tr]
        for s_ev in EVAL_SEEDS:
            ep = sim.generate(K=cfg.num_uavs, N=cfg.total_rbs, T=cfg.eval_steps, seed=s_ev)
            specs = [
                ("Best-CQI", "Best-CQI", cfg, {}),
                ("Proportional Fair (PF)", "Proportional Fair (PF)", cfg, {}),
                ("Round Robin (RR)", "Round Robin (RR)", cfg, {}),
                ("Base Paper (DQN)", "Base Paper (DQN)", cfg, {"dqn_agent": b["dqn"]}),
                ("PF + Filter (No Repair)", "PF + Filter (No Repair)", cfg, {}),
                ("PF + C3 Repair", "PF + C3 Repair", cfg, {}),
                ("RR + C3 Repair", "RR + C3 Repair", cfg, {}),
                ("DQN + C3 Repair", "Ablation: DQN + C3 Repair", cfg, {"dqn_agent": b["dqn"]}),
                ("Proposed (Lyap-MU + Ridge-ACI + C3)", "Lyapunov-MU + C2-ACI + C3", cfg, {"predictor": b["ridge"]}),
                ("Proposed (Lyap-MU + GRU-ACI + C3)", "Lyapunov-MU + C2-ACI + C3", cfg, {"predictor": b["gru"]}),
                ("C2-GRU-ACI + Content + C3 (no Lyap)", "Lyapunov-MU + C2-ACI + C3", cfg_no_lyap, {"predictor": b["gru"]}),
                ("C2-GRU (no ACI) + Content + C3", "Lyapunov-MU + C2-ACI + C3", replace(cfg_no_lyap, conformal_enabled=False), {"predictor": b["gru"]}),
                ("C1-Lyap-MU (no C2, no C4) + C3", "Lyapunov-MU + C2-ACI + C3", replace(cfg_no_pred, content_aware=False), {}),
                ("Attention-PPO (L=5, GRU-ACI + C3)", "Proposed (C1-C5)", cfg, {"ppo_agent": b["ppo_attn"], "predictor": b["gru"]}),
                ("MLP-PPO (L=5, GRU-ACI + C3)", "Proposed (C1-C5)", replace(cfg, use_attention=False), {"ppo_agent": b["ppo_mlp"], "predictor": b["gru"]}),
                ("Scalar-PPO (L=5, GRU-ACI + C3)", "Proposed (C1-C5)", replace(cfg, ppo_scalar_alpha=True), {"ppo_agent": b["ppo_scalar"], "predictor": b["gru"]}),
                ("SAC (L=5, GRU-ACI + C3)", "Proposed (C1-C5)", cfg, {"ppo_agent": b["sac"], "predictor": b["gru"]}),
                ("TD3 (L=5, GRU-ACI + C3)", "Proposed (C1-C5)", cfg, {"ppo_agent": b["td3"], "predictor": b["gru"]}),
                ("DDPG (L=5, GRU-ACI + C3)", "Proposed (C1-C5)", cfg, {"ppo_agent": b["ddpg"], "predictor": b["gru"]}),
                ("No Content-Aware (C4 Off)", "Proposed (C1-C5)", cfg_no_cont, {"ppo_agent": b["ppo_attn"], "predictor": b["gru"]}),
                ("No Conformal (ACI Off)", "Proposed (C1-C5)", cfg_no_conf, {"ppo_agent": b["ppo_attn"], "predictor": b["gru"]}),
                ("No Predictor (C2 Off)", "Ablation: PPO + C3 (No LSTM)", cfg_no_pred, {"ppo_agent": b["ppo_attn"]}),
            ]
            for label, mode, c_use, kw in specs:
                res = evaluate_scheduler(ep, mode, c_use, **kw)
                bench_rows.append(_extract(res, w, {"algorithm": label, "training_seed": s_tr, "seed": s_ev}))

    pd.DataFrame(bench_rows).to_csv(OUT_DIR / "main_benchmark_raw.csv", index=False)
    main_df = _summarize(bench_rows, ["algorithm"])
    main_df.to_csv(OUT_DIR / "main_benchmark_10seeds.csv", index=False)

    # Paired significance tests (both quality AND outage!)
    pairs = [
        ("C2-GRU-ACI + Content + C3 (no Lyap)", "PF + C3 Repair"),
        ("C2-GRU-ACI + Content + C3 (no Lyap)", "Base Paper (DQN)"),
        ("C2-GRU-ACI + Content + C3 (no Lyap)", "RR + C3 Repair"),
        ("Proposed (Lyap-MU + GRU-ACI + C3)", "PF + C3 Repair"),
        ("Proposed (Lyap-MU + GRU-ACI + C3)", "RR + C3 Repair"),
        ("Proposed (Lyap-MU + GRU-ACI + C3)", "Base Paper (DQN)"),
        ("Proposed (Lyap-MU + Ridge-ACI + C3)", "Base Paper (DQN)"),
        ("Attention-PPO (L=5, GRU-ACI + C3)", "Base Paper (DQN)"),
        ("Attention-PPO (L=5, GRU-ACI + C3)", "PF + C3 Repair"),
        ("Attention-PPO (L=5, GRU-ACI + C3)", "RR + C3 Repair"),
        ("Attention-PPO (L=5, GRU-ACI + C3)", "MLP-PPO (L=5, GRU-ACI + C3)"),
        ("Attention-PPO (L=5, GRU-ACI + C3)", "Scalar-PPO (L=5, GRU-ACI + C3)"),
        ("SAC (L=5, GRU-ACI + C3)", "PF + C3 Repair"),
        ("SAC (L=5, GRU-ACI + C3)", "Base Paper (DQN)"),
        ("TD3 (L=5, GRU-ACI + C3)", "PF + C3 Repair"),
        ("DDPG (L=5, GRU-ACI + C3)", "PF + C3 Repair"),
        ("DQN + C3 Repair", "Base Paper (DQN)"),
        ("PF + C3 Repair", "PF + Filter (No Repair)"),
    ]
    sig_q = _paired_tests(bench_rows, pairs, "mean_quality")
    sig_o = _paired_tests(bench_rows, pairs, "outage_pct")
    sig_a = _paired_tests(bench_rows, pairs, "aoi_mean_ms")
    sig_df = pd.concat([sig_q, sig_o, sig_a], ignore_index=True)
    sig_df.to_csv(OUT_DIR / "paired_significance.csv", index=False)

    # 3. Delay & Speed Sweep (exposes C2-GRU-ACI value clearly!)
    print("\n=== Eval 3: Delay & UAV Speed Sweep ===", flush=True)
    ds_rows = []
    ds_conds = [
        (1, 12.0), (2, 12.0), (4, 20.0), (6, 25.0),
    ]
    for d, v in ds_conds:
        c_ds = replace(cfg, cqi_delay_ttis=d, uav_speed_mps=v)
        s_ds = LAWNChannelSimulator(c_ds)
        for s_ev in EVAL_SEEDS:
            ep = s_ds.generate(K=20, N=52, T=250, seed=s_ev + 300)
            for label, mode, cu, kw in (
                ("Base Paper (DQN)", "Base Paper (DQN)", c_ds, {"dqn_agent": b0["dqn"]}),
                ("PF + C3 Repair", "PF + C3 Repair", c_ds, {}),
                ("C2-GRU-ACI + Content + C3", "Lyapunov-MU + C2-ACI + C3", replace(c_ds, lyap_outage_weight=0.0, lyap_aoi_weight=0.0), {"predictor": b0["gru"]}),
                ("Lyap-MU + Ridge-ACI + C3", "Lyapunov-MU + C2-ACI + C3", c_ds, {"predictor": b0["ridge"]}),
                ("Lyap-MU + GRU-ACI + C3", "Lyapunov-MU + C2-ACI + C3", c_ds, {"predictor": b0["gru"]}),
                ("Attention-PPO (L=5, GRU-ACI)", "Proposed (C1-C5)", c_ds, {"ppo_agent": b0["ppo_attn"], "predictor": b0["gru"]}),
            ):
                res = evaluate_scheduler(ep, mode, cu, **kw)
                ds_rows.append(_extract(res, 20, {"delay": d, "speed_mps": v, "algorithm": label, "training_seed": TRAIN_SEEDS[0], "seed": s_ev}))
    ds_df = _summarize(ds_rows, ["delay", "speed_mps", "algorithm"])
    ds_df.to_csv(OUT_DIR / "sweep_delay_speed.csv", index=False)

    # 4. Zero-Shot Fleet Scaling (K = 8..40, NO retraining!)
    print("\n=== Eval 4: Zero-Shot Fleet Scaling (K=8..40) ===", flush=True)
    gen_rows = []
    for k_t in (8, 12, 16, 20, 24, 32, 40):
        for s_ev in EVAL_SEEDS[:6]:
            ep = sim.generate(K=k_t, N=52, T=200, seed=s_ev + 500)
            for label, mode, cu, kw in (
                ("Base Paper (DQN, K=20)", "Base Paper (DQN)", cfg, {"dqn_agent": b0["dqn"]}),
                ("PF + C3 Repair", "PF + C3 Repair", cfg, {}),
                ("RR + C3 Repair", "RR + C3 Repair", cfg, {}),
                ("Lyap-MU + Ridge-ACI + C3", "Lyapunov-MU + C2-ACI + C3", cfg, {"predictor": b0["ridge"]}),
                ("C2-GRU-ACI + Content + C3", "Lyapunov-MU + C2-ACI + C3", cfg_no_lyap, {"predictor": b0["gru"]}),
                ("Attention-PPO (Zero-Shot)", "Proposed (C1-C5)", cfg, {"ppo_agent": b0["ppo_attn"], "predictor": b0["gru"]}),
                ("SAC (Zero-Shot)", "Proposed (C1-C5)", cfg, {"ppo_agent": b0["sac"], "predictor": b0["gru"]}),
            ):
                res = evaluate_scheduler(ep, mode, cu, **kw)
                gen_rows.append(_extract(res, 20, {"test_K": k_t, "algorithm": label, "training_seed": TRAIN_SEEDS[0], "seed": s_ev}))
    gen_df = _summarize(gen_rows, ["test_K", "algorithm"])
    gen_df.to_csv(OUT_DIR / "zeroshot_generalization.csv", index=False)

    # 5. C4 Content Heterogeneity & Dynamic Scene Changes
    print("\n=== Eval 5: C4 Content Heterogeneity & Dynamic Scenes ===", flush=True)
    c4_rows = []
    for tag, het, dyn in (("Homogeneous (0.0)", 0.0, False), ("Standard (1.0)", 1.0, False), ("High-Spread (2.0)", 2.0, False), ("Dynamic (1.5, scenes)", 1.5, True)):
        c_h = replace(cfg, content_hetero=het, content_dynamic=dyn, content_dwell_ttis=80)
        s_h = LAWNChannelSimulator(c_h)
        for s_ev in EVAL_SEEDS[:6]:
            ep = s_h.generate(K=20, N=52, T=250, seed=s_ev + 700)
            for label, mode, cu, kw in (
                ("PF + C3 (C4 Off)", "Lyapunov-MU + C2-ACI + C3", replace(c_h, content_aware=False, use_predictor=False, lyap_outage_weight=0.0, lyap_aoi_weight=0.0), {}),
                ("C2-GRU-ACI + C4 + C3", "Lyapunov-MU + C2-ACI + C3", replace(c_h, lyap_outage_weight=0.0, lyap_aoi_weight=0.0), {"predictor": b0["gru"]}),
                ("Attention-PPO (C4 On)", "Proposed (C1-C5)", c_h, {"ppo_agent": b0["ppo_attn"], "predictor": b0["gru"]}),
                ("Attention-PPO (C4 Off)", "Proposed (C1-C5)", replace(c_h, content_aware=False), {"ppo_agent": b0["ppo_attn"], "predictor": b0["gru"]}),
            ):
                res = evaluate_scheduler(ep, mode, cu, **kw)
                c4_rows.append(_extract(res, 20, {"regime": tag, "algorithm": label, "training_seed": TRAIN_SEEDS[0], "seed": s_ev}))
    c4_df = _summarize(c4_rows, ["regime", "algorithm"])
    c4_df.to_csv(OUT_DIR / "c4_content_heterogeneity.csv", index=False)

    # 6. Robustness to CQI-Inflation Spoofing / Corruption (validates C2 ACI + Trust!)
    print("\n=== Eval 6: Robustness to CQI Spoofing / Burst Noise ===", flush=True)
    sp_rows = []
    for s_ev in EVAL_SEEDS[:6]:
        ep_clean = sim.generate(K=20, N=52, T=250, seed=s_ev + 900)
        ep_spoof = sim.generate(K=20, N=52, T=250, seed=s_ev + 900)
        # 4 cell-edge UAVs inflate reported CQI by +4 for half the episode
        ep_spoof.cqi_obs = ep_clean.cqi_obs.copy()
        ep_spoof.cqi_obs[50:200, 16:20, :] = np.clip(ep_spoof.cqi_obs[50:200, 16:20, :] + 4, 1, 15)
        for ep_lbl, ep_u in (("Clean", ep_clean), ("Spoofed (+4 CQI, 4 UAVs)", ep_spoof)):
            for label, mode, cu, kw in (
                ("PF + C3 Repair", "PF + C3 Repair", cfg, {}),
                ("Lyap-MU + GRU (no ACI)", "Lyapunov-MU + C2-ACI + C3", cfg_no_conf, {"predictor": b0["gru"]}),
                ("Lyap-MU + GRU-ACI (Robust)", "Lyapunov-MU + C2-ACI + C3", cfg, {"predictor": b0["gru"]}),
                ("Attention-PPO + GRU-ACI", "Proposed (C1-C5)", cfg, {"ppo_agent": b0["ppo_attn"], "predictor": b0["gru"]}),
            ):
                res = evaluate_scheduler(ep_u, mode, cu, **kw)
                sp_rows.append(_extract(res, 20, {"channel": ep_lbl, "algorithm": label, "training_seed": TRAIN_SEEDS[0], "seed": s_ev}))
    sp_df = _summarize(sp_rows, ["channel", "algorithm"])
    sp_df.to_csv(OUT_DIR / "robustness_spoofing_test.csv", index=False)

    # 7. Isolated Warmed-Up Complexity & Latency Table (K=20, N=52, T=300, warmup=20)
    print("\n=== Eval 7: Isolated Warmed-Up Latency / Complexity Profile ===", flush=True)
    ep_cx = sim.generate(K=20, N=52, T=300, seed=42)
    cx_rows = []
    for label, mode, cu, kw, n_par, sig in (
        ("Proportional Fair (PF)", "Proportional Fair (PF)", cfg, {}, 0, "none"),
        ("Round Robin (RR)", "Round Robin (RR)", cfg, {}, 0, "none"),
        ("PF + C3 Repair", "PF + C3 Repair", cfg, {}, 0, "none"),
        ("Base Paper (DQN)", "Base Paper (DQN)", cfg, {"dqn_agent": b0["dqn"]}, _n_params(b0["dqn"].policy_net), "1 scalar alpha"),
        ("Lyap-MU + Ridge-ACI + C3", "Lyapunov-MU + C2-ACI + C3", cfg, {"predictor": b0["ridge"]}, _n_params(b0["ridge"]), "none"),
        ("Lyap-MU + GRU-ACI + C3", "Lyapunov-MU + C2-ACI + C3", cfg, {"predictor": b0["gru"]}, _n_params(b0["gru"]), "none"),
        ("Attention-PPO (L=5, GRU-ACI)", "Proposed (C1-C5)", cfg, {"ppo_agent": b0["ppo_attn"], "predictor": b0["gru"]}, _n_params(b0["ppo_attn"].net) + _n_params(b0["gru"]), "K alphas (every 5 TTI)"),
        ("SAC (L=5, GRU-ACI)", "Proposed (C1-C5)", cfg, {"ppo_agent": b0["sac"], "predictor": b0["gru"]}, _n_params(b0["sac"].actor) + _n_params(b0["gru"]), "K alphas (every 5 TTI)"),
    ):
        # warm up once before timing
        _ = evaluate_scheduler(ep_cx, mode, cu, **kw)
        res = evaluate_scheduler(ep_cx, mode, cu, **kw)
        cx_rows.append({
            "scheduler": label, "K": 20, "N": 52, "parameters": n_par,
            "outer_ms_per_tti": round(float(res["outer_ms_per_tti"]), 4),
            "inner_ms_per_tti": round(float(res["inner_ms_per_tti"]), 4),
            "total_ms_per_tti": round(float(res["ms_per_tti"]), 4),
            "p99_ms_per_tti": round(float(res["p99_ms_per_tti"]), 4),
            "sub_1ms_compliant": bool(res["ms_per_tti"] < 1.0),
            "signalling": sig,
        })
    cx_df = pd.DataFrame(cx_rows)
    cx_df.to_csv(OUT_DIR / "complexity_latency.csv", index=False)

    # 8. Generate Publication-Ready Summary Figures
    print("\n=== Generating Figures ===", flush=True)
    # Fig 1: Main benchmark (Quality + Outage + Outer Latency)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    key_algs = [
        "Best-CQI", "Proportional Fair (PF)", "Round Robin (RR)", "Base Paper (DQN)",
        "PF + C3 Repair", "RR + C3 Repair", "DQN + C3 Repair",
        "C2-GRU-ACI + Content + C3 (no Lyap)",
        "Proposed (Lyap-MU + Ridge-ACI + C3)",
        "Proposed (Lyap-MU + GRU-ACI + C3)",
        "Attention-PPO (L=5, GRU-ACI + C3)",
        "SAC (L=5, GRU-ACI + C3)",
    ]
    mdf = main_df[main_df["algorithm"].isin(key_algs)].copy().sort_values("mean_quality")
    axes[0].barh(mdf["algorithm"], mdf["mean_quality"], xerr=mdf["ci95_chan"], color="#2563eb", capsize=2)
    axes[0].set_xlabel("Mean Video Quality (Q_t)")
    axes[0].set_title("Video Quality (95% CI)")
    axes[1].barh(mdf["algorithm"], mdf["outage_pct"], color="#dc2626")
    axes[1].set_xlabel("Outage Ratio (%)")
    axes[1].set_title("Outage Rate (Lower Better)")
    axes[2].barh(mdf["algorithm"], mdf["outer_ms_per_tti"], color="#059669")
    axes[2].set_xlabel("Outer Control Latency (ms/TTI)")
    axes[2].set_title("C1+C2 Outer Overhead (Near-0)")
    _save_fig(fig, OUT_DIR / "fig1_main_benchmark.png")

    # Fig 2: C2 Predictor MAE across Delays
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for pred_name, grp in c2_df.groupby("predictor", sort=False):
        grp = grp.sort_values("cqi_delay_ttis")
        ax.plot(grp["cqi_delay_ttis"], grp["mae_mean"], marker="o", linewidth=2, label=pred_name)
    ax.set_xlabel("CQI Reporting Delay (TTIs)")
    ax.set_ylabel("Mean Absolute Error (CQI levels)")
    ax.set_title("C2 Predictor Accuracy Across Feedback Delays")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_fig(fig, OUT_DIR / "fig2_c2_predictor_mae.png")

    # Fig 3: Zero-Shot Fleet Scaling
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for alg, grp in gen_df.groupby("algorithm", sort=False):
        grp = grp.sort_values("test_K")
        ax.plot(grp["test_K"], grp["mean_quality"], marker="o", linewidth=2, label=alg)
    ax.set_xlabel("Fleet Size K (Zero-Shot, No Retraining)")
    ax.set_ylabel("Mean Video Quality (Q_t)")
    ax.set_title("Zero-Shot Generalization Across Fleet Sizes")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save_fig(fig, OUT_DIR / "fig3_zeroshot_scaling.png")

    # Fig 4: Warmed-Up Latency Breakdown (Outer C1+C2 vs Inner Frozen C3)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(cx_df))
    ax.barh(y, cx_df["outer_ms_per_tti"], color="#059669", label="Outer C1+C2 (ms/TTI)")
    ax.barh(y, cx_df["inner_ms_per_tti"], left=cx_df["outer_ms_per_tti"], color="#3b82f6", label="Inner C3/Base (ms/TTI)")
    ax.axvline(1.0, color="#dc2626", linestyle="--", linewidth=1.5, label="5G NR 1.0 ms TTI Budget")
    ax.set_yticks(y)
    ax.set_yticklabels(cx_df["scheduler"])
    ax.set_xlabel("Decision Time per TTI (ms)")
    ax.set_title("Warmed-Up Per-TTI Latency Breakdown (K=20, N=52)")
    ax.legend(fontsize=8)
    _save_fig(fig, OUT_DIR / "fig4_latency_breakdown.png")

    # Print key summary tables
    print("\n" + "=" * 115)
    print(" MAIN BENCHMARK (3 training seeds x 10 channel seeds; C3 & C5 strictly frozen)")
    print("=" * 115)
    cols = ["algorithm", "mean_quality", "ci95_chan", "weighted_qoe", "q_high", "outage_pct", "jain_fi", "p5_quality", "bler_pct", "aoi_mean_ms", "switches_per_sec_seg", "outer_ms_per_tti", "ms_per_tti"]
    print(main_df[cols].round(3).to_string(index=False))

    print("\n" + "=" * 115)
    print(" WARMED-UP LATENCY & COMPLEXITY (K=20, N=52)")
    print("=" * 115)
    print(cx_df.to_string(index=False))

    print("\n" + "=" * 115)
    print(" C2 PREDICTOR ACCURACY (MAE, 5 held-out seeds)")
    print("=" * 115)
    print(c2_df[["cqi_delay_ttis", "uav_speed_mps", "predictor", "mae_mean", "mae_h0", "mae_h1", "mae_h2"]].round(4).to_string(index=False))

    print(f"\nTotal Runtime: {time.perf_counter() - t_start:.1f}s | Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
