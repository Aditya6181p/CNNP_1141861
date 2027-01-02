"""python -m pytest -q test_system.py"""
import copy

import numpy as np
import pytest

import channel
import engine as E
import step3_base_paper as base
import step4_upgraded as up
from metrics import playback, quality
from settings import LEVELS, SEEDS, STEP, World, seeds

NET = base.new_net(np.random.default_rng(0), E.F_IN, (32, 32), 2)
MODEL = dict(net=tuple(x * 0.1 for x in NET), fit=up.FIT0)
EP = channel.tr36777(World(), 200, seeds("demo", 1)[0])


def test_seed_ranges_are_disjoint():
    r = sorted((a, a + n) for a, n in SEEDS.values())
    assert all(x[1] <= y[0] for x, y in zip(r, r[1:]))
    with pytest.raises(ValueError):
        seeds("test", 5000)


def test_base_rule_is_equation_30():
    avg = np.random.default_rng(1).uniform(0, 2, 20)
    owner, plan = E.base_rule(EP.seen[50], 0, 1, avg, 0.75, 0.33)
    want = np.argmax(np.maximum(avg, 0.33)[:, None] ** -0.75 * E.SE[EP.seen[50]], axis=0)
    np.testing.assert_array_equal(owner, want)


def test_ideal_link_is_equations_31_and_33():
    owner, plan = E.base_rule(EP.seen[50], 0, 1, np.ones(20), 0.0, 0.1)
    cnt, rate, video, bler = E.link(owner, plan, EP.seen[50], 0, 1, np.full(20, 1e9), np.zeros(20), STEP, LEVELS, True)
    for k in range(20):
        r = E.SE[EP.seen[50][k, owner == k]]
        if len(r) == 0:
            assert video[k] == 0
            continue
        ok = E.MCS[E.MCS <= r.mean() + 1e-9]
        want = ok[-1] * len(r) * E.B0 if len(ok) else 0.0
        assert abs(rate[k] - want) < 1e-9
        assert abs(video[k] - min(np.floor((want + 1e-9) / STEP), LEVELS) * STEP) < 1e-9
    assert bler.max() == 0


def test_dqn_update_matches_torch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    net = base.new_net(rng, 6, (8, 8), 9)
    ref = [torch.tensor(x.copy(), requires_grad=True) for x in net]
    S, S2 = rng.normal(size=(2, 64, 6)).astype(np.float32)
    A, R = rng.integers(0, 9, 64), (0.1 * rng.normal(size=64)).astype(np.float32)
    f = lambda w, x: torch.relu(torch.relu(x @ w[0] + w[1]) @ w[2] + w[3]) @ w[4] + w[5]
    with torch.no_grad():
        y = torch.tensor(R) + 0.95 * f(ref, torch.tensor(S2)).max(1).values
    loss = torch.nn.functional.smooth_l1_loss(f(ref, torch.tensor(S))[range(64), A], y)
    opt = torch.optim.Adam(ref, lr=1e-3)
    loss.backward()
    opt.step()
    z = lambda: tuple(np.zeros_like(x) for x in net)
    E.dqn_update(net, tuple(x.copy() for x in net), z(), z(), S, A, R, S2, 1e-3, 0.95, 1)
    for a, b in zip(net, ref):
        np.testing.assert_allclose(a, b.detach().numpy(), atol=2e-5)


@pytest.mark.parametrize("which", ["base", "up"])
def test_no_look_into_the_future(which):
    f = (lambda e: base.play(e, -1.0, 0.33, keep=True)) if which == "base" else (lambda e: up.play(e, MODEL, keep=True))
    other = copy.deepcopy(EP)
    other.seen[121:] = 1
    other.true[121:] = 1
    a, b = f(EP), f(other)
    np.testing.assert_array_equal(a[4][:121], b[4][:121])
    np.testing.assert_array_equal(a[0][:121], b[0][:121])


@pytest.mark.parametrize("K,N,unit", [(20, 52, 1), (40, 25, 1), (3, 52, 1), (20, 52, 4)])
def test_upgraded_allocation_is_valid(K, N, unit):
    e = channel.tr36777(World(K=K, N=N), 120, 7_000_001)
    R, X, B, P, own = up.play(e, MODEL, unit=unit, keep=True)
    limit = max(int(np.clip(np.ceil(1.5 * N / K), 4, N)) // unit, 1) * unit
    assert X.max() <= limit and X.sum(axis=1).max() <= N
    assert np.isfinite(R).all() and (R >= 0).all() and ((P >= 0) & (P <= 1)).all()
    for t in range(120):
        np.testing.assert_array_equal(np.bincount(own[t][own[t] >= 0], minlength=K), X[t])


def test_chosen_mcs_is_the_safest_for_its_bitrate():
    thr, gain, lev = E.tables(np.ones(1), np.full(1, 5.0), np.zeros(1), STEP, LEVELS, 4, 1)
    seen = 0
    for se in np.linspace(0.6, 5, 50):
        for n in (1, 2, 3, 4):
            u, i, p = E.utility(0, n, n * np.exp(-(2 ** se - 1) / E.EESM), n * se, n * 0.16, thr, gain, lev, np.full(1, 0.05), 0.15, 1, np.full(1, 99.0), np.append(up.FIT0, 0.0), 1)
            if i > 0:
                seen += 1
                assert lev[n, i - 1] < lev[n, i]
    assert seen > 50


def test_playback_buffer():
    good = np.full((4000, 1), 2.0)
    s, d, w, c = playback(good, 200, 0.85, STEP, LEVELS)
    assert s[0] == 0 and 1.3 < c[0] <= 1.7 and d[0] <= 201
    bad = good.copy()
    bad[2000:2800] = 0          # 0.8 s without delivery: 0.2 s are buffered, about 0.6 s freeze
    s, d, w, c = playback(bad, 200, 0.85, STEP, LEVELS)
    assert 0.55 < s[0] * 3.0 < 0.65


def test_quality_formula():
    R = np.random.default_rng(0).uniform(0, 2, (50, 3))
    q = quality(R)
    np.testing.assert_allclose(q[30], np.maximum(0.976 * np.log10(143.2 * R[21:31].mean(axis=0)), 0))


OFF = dict(rule="pf", update=False, share=99, safe=False, use_net=False, price=0.0, late=0.0, z=0.0, eta=0.0, guard=0.0)


@pytest.mark.parametrize("K", [20, 40])
def test_first_rung_of_the_ablation_is_exactly_the_base_paper(K):
    e = channel.tr36777(World(K=K), 600, 7_000_002)
    a = base.play(e, 0.25, 0.5, seed=3)
    b = up.play(e, MODEL, seed=3, alpha=0.25, floor=0.5, **OFF)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("rule", ["pf", "rr", "maxweight", "deadline"])
def test_rb_limit_holds_for_every_rule(rule):
    R, X, B, P, own = up.play(EP, MODEL, **{**OFF, "rule": rule, "share": 1.0, "alpha": 0.5, "floor": 0.5})
    assert X.max() <= int(np.ceil(52 / 20)) and X.sum(axis=1).max() <= 52


def test_reliability_floor_blocks_risky_transmissions():
    P, X = (lambda o: (o[3], o[1]))(up.play(EP, MODEL, pmin=0.6))
    assert (P[P > 0] >= 0.6).all() and (X[P == 0] == 0).mean() > 0.9
