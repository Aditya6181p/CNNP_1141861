"""Checks for the upgraded C1/C2/C4 path."""
import copy

import numpy as np

from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.config import SimConfig
from uav_opt.schedulers import evaluate_scheduler
from uav_opt.upgrade.controller import N_PARAMS, POLICY_IN, UpgradedController, UpgradeOptions, policy_forward
from uav_opt.upgrade.predictor import PerRBPredictor

CFG = SimConfig(eval_steps=60, num_uavs=12, total_rbs=36)
NET = PerRBPredictor().eval()
POLICY = np.random.default_rng(0).normal(0, 0.3, N_PARAMS)


def _controller(**kw):
    return UpgradedController(CFG, NET, POLICY, UpgradeOptions(**kw))


def test_allocation_is_feasible_for_every_switch():
    ep = LAWNChannelSimulator(CFG).generate(K=12, N=36, T=60, seed=3)
    for kw in ({}, {"use_c1_allocator": False}, {"use_predictor": False}, {"use_content": False, "use_outage_price": False}, {"per_uav": False}):
        r = evaluate_scheduler(ep, "Upgraded (C1-C5)", CFG, controller=_controller(**kw))
        assert r["x_hist"].sum(axis=1).max() <= 1
        assert (r["Q_tk"] >= 0).all()


def test_decisions_do_not_use_the_future_or_the_true_channel():
    ep = LAWNChannelSimulator(CFG).generate(K=12, N=36, T=60, seed=4)
    alt = copy.deepcopy(ep)
    alt.cqi_obs[31:] = 1
    alt.cqi_true[:] = 1
    R = np.random.default_rng(1).uniform(0, 2, (60, 12))
    alt_R = R.copy()
    alt_R[30:] = 0
    a = _controller().decide(ep, 30, R, 2, np.zeros(12), ep.theta_k, 0.33, 30)
    b = _controller().decide(alt, 30, alt_R, 2, np.zeros(12), ep.theta_k, 0.33, 30)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_policy_is_permutation_equivariant():
    x = np.random.default_rng(2).normal(size=(9, POLICY_IN))
    p = np.random.default_rng(3).permutation(9)
    np.testing.assert_allclose(policy_forward(POLICY, x, True)[p], policy_forward(POLICY, x[p], True))


def test_very_narrow_band_after_harq():
    ep = LAWNChannelSimulator(CFG).generate(K=12, N=36, T=40, seed=5)
    out = _controller().decide(ep, 20, np.zeros((40, 12)), 34, np.zeros(12), ep.theta_k, 0.33, 30)
    assert out[2].shape == (2,)
