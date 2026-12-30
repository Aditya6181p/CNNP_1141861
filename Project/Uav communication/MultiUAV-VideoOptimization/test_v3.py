"""Checks for the v3 scheduler: python -m pytest test_v3.py -q"""
import copy
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from uav_opt.config import SimConfig
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.upgrade import fastsim, kernels
from uav_opt.upgrade.controller import mission_weights
from uav_opt.upgrade.online import OnlineScheduler
from uav_opt.upgrade.predictor import PerRBPredictor
from uav_opt.upgrade.worlds import make_world

CFG = SimConfig(eval_steps=80, num_uavs=20, total_rbs=52)
NET = PerRBPredictor().eval()
POLICY = np.random.default_rng(0).normal(0, 0.2, kernels.N_LINEAR)
MODE = "Upgraded (C1-C5)"


def episode(world="random", T=80, seed=7, cfg=CFG, K=20, N=52):
    ep = make_world(world, cfg).generate(K=K, N=N, T=T, seed=seed)
    return ep, mission_weights(ep.theta_k, cfg)


def test_c3_and_c5_files_are_unchanged():
    frozen = {"inner_c3.py": "c8793e2471b2e5d46bf061051018c95b", "link.py": "91df60e00a83d8c6b5264959f4f30499", "channel_a2g.py": "4c5fca5c267275ebb58fadce0efd2432"}
    for name, md5 in frozen.items():
        assert hashlib.md5((Path(fastsim.__file__).parents[1] / name).read_bytes()).hexdigest() == md5


@pytest.mark.parametrize("policy", [None, POLICY])
def test_compiled_loop_equals_the_original_loop(policy):
    ep, ms = episode()
    a = evaluate_scheduler(ep, MODE, CFG, controller=OnlineScheduler(CFG, NET, policy))
    b = fastsim.run(ep, ep.theta_k, ep.beta_k, ms, forecast=NET.predict_episode(ep), policy=policy)
    np.testing.assert_allclose(a["R_v_hist"], b["R"], atol=1e-9)
    np.testing.assert_allclose(a["Q_t"][20:].mean(), b["quality"], atol=1e-9)
    np.testing.assert_allclose(100 * a["outage_rate"].mean(), b["outage"], atol=1e-9)
    np.testing.assert_allclose(a["weighted_qoe"], b["weighted_qoe"], atol=1e-9)


def test_round_robin_equals_the_original_loop():
    ep, ms = episode("rings")
    a = evaluate_scheduler(ep, "Round Robin (RR)", CFG)
    b = fastsim.run(ep, ep.theta_k, ep.beta_k, ms, rule="rr")
    np.testing.assert_allclose(a["R_v_hist"], b["R"], atol=1e-9)


def test_decision_uses_only_the_past():
    ep, _ = episode()
    alt = copy.deepcopy(ep)
    alt.cqi_obs[41:] = 1
    alt.cqi_true[:] = 1
    R = np.random.default_rng(1).uniform(0, 2, (80, 20))
    alt_R = R.copy()
    alt_R[40:] = 0
    s = OnlineScheduler(CFG, NET, POLICY)
    for x, y in zip(s.decide(ep, 40, R, 2, np.zeros(20), ep.theta_k, 0.33, 30), s.decide(alt, 40, alt_R, 2, np.zeros(20), ep.theta_k, 0.33, 30)):
        np.testing.assert_array_equal(x, y)


def test_rb_limit():
    ep, ms = episode()
    fc = NET.predict_episode(ep)
    for lim in (2, 4, 6):
        assert fastsim.run(ep, ep.theta_k, ep.beta_k, ms, forecast=fc, max_rb=lim)["X"].max() <= lim
        assert fastsim.run(ep, ep.theta_k, ep.beta_k, ms, rule="pf", per_rb=True, max_rb=lim)["X"].max() <= lim


def test_lower_mcs_for_the_same_video_rate():
    """The chosen MCS is the lowest one that carries the chosen ladder rate."""
    ctx = (np.ones(1), np.ones(1), np.full(1, 5.0), np.ones(1), np.full(1, 0.05), 5.0, 0.15, 2, 0.33, 30, kernels.MCS, 1.5, 4.0, 0.18, np.zeros(1))
    thr, gain, level = kernels.build_tables(ctx, 4)
    seen = 0
    for se in np.linspace(0.6, 5.0, 40):
        for n in (1, 2, 3, 4):
            u, i, ps = kernels.best_mcs(0, n, n * np.exp(-(2 ** se - 1) / 1.5), n * se, n * 0.4 ** 2, thr, gain, level, kernels.MCS, ctx[4], 0.15, 4.0, np.zeros(1))
            if i > 0:
                seen += 1
                assert level[n, i - 1] < level[n, i] and 0 < ps <= 1 and u > 0
    assert seen > 50


@pytest.mark.parametrize("world", ["rings", "random", "random_jakes", "random_umaav"])
def test_worlds_run_and_differ(world):
    ep, ms = episode(world)
    assert 1 <= ep.cqi_true.min() and ep.cqi_true.max() <= 15
    assert np.isfinite(fastsim.run(ep, ep.theta_k, ep.beta_k, ms, rule="pf", per_rb=True, max_rb=4)["quality"])
    if world != "rings":
        assert not np.array_equal(ep.cqi_true, episode("rings")[0].cqi_true)


def test_random_placement_leaves_the_channel_module_as_it_was():
    import uav_opt.channel_a2g as base
    before = base.DISTANCES_M
    episode("random")
    assert base.DISTANCES_M is before


@pytest.mark.parametrize("K,N,over", [(3, 25, {}), (32, 25, {}), (20, 52, {"cqi_delay_ttis": 0}), (20, 52, {"olla_enabled": False})])
def test_unusual_sizes(K, N, over):
    cfg = replace(CFG, **over)
    ep, ms = episode(cfg=cfg, K=K, N=N)
    r = evaluate_scheduler(ep, MODE, cfg, controller=OnlineScheduler(cfg, NET, POLICY))
    assert np.isfinite(r["Q_t"]).all() and r["x_hist"].sum(axis=1).max() <= 1


def test_c3_option_runs_and_respects_the_limit():
    ep, _ = episode()
    r = evaluate_scheduler(ep, MODE, CFG, controller=OnlineScheduler(CFG, NET, POLICY, use_c3=True))
    assert r["x_hist"].sum(axis=2).max() <= 4
