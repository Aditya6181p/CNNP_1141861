"""Evaluation and training worlds. The base channel (channel_a2g.py, C5) is used unchanged; only its inputs vary.

channel_a2g.py puts UAVs on four fixed rings at evenly spaced angles. `RandomPlacementChannel` calls the same `generate` code
but replaces the ring radii by random ones, so results do not depend on one geometry.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import uav_opt.channel_a2g as base
from uav_opt.channel_a2g import LAWNChannelSimulator
from uav_opt.upgrade.channels import VariantChannel


def random_radii(rng, K, r_min=200.0, r_max=1700.0):
    """Uniform over the disc area between r_min and r_max."""
    return np.sqrt(rng.uniform(r_min ** 2, r_max ** 2, K))


class _Radii:
    """Stands in for the constant ring table while one episode is generated: index k*4//K is mapped back to per-UAV radii."""

    def __init__(self, radii):
        self.radii, self.i = radii, 0

    def __getitem__(self, _):
        r = self.radii[self.i % len(self.radii)]
        self.i += 1
        return float(r)


class RandomPlacementChannel:
    """Unmodified C5 channel with random UAV distances."""

    def __init__(self, cfg, inner=None):
        self.cfg, self.inner = cfg, inner or LAWNChannelSimulator(cfg)

    def generate(self, K=None, N=None, T=None, seed=42, **kw):
        K = K or self.cfg.num_uavs
        import uav_opt.upgrade.channels as ch
        old = base.DISTANCES_M
        radii = _Radii(random_radii(np.random.default_rng(seed + 777), K))
        base.DISTANCES_M = radii
        had = hasattr(ch, "DISTANCES_M")
        if had:
            ch.DISTANCES_M = radii
        try:
            return self.inner.generate(K=K, N=N, T=T, seed=seed, **kw)
        finally:
            base.DISTANCES_M = old
            if had:
                ch.DISTANCES_M = old


def make_world(name, cfg):
    """name: rings | random | jakes | umaav | random_jakes | random_umaav."""
    kind = name.replace("random_", "")
    inner = {"jakes": lambda: VariantChannel(cfg, fading="jakes"), "umaav": lambda: VariantChannel(cfg, pathloss="umaav")}.get(kind, lambda: LAWNChannelSimulator(cfg))()
    return RandomPlacementChannel(cfg, inner) if name.startswith("random") else inner


WORLDS = ("rings", "random", "random_jakes", "random_umaav")


def mixed_world(cfg, i):
    """Channel type cycled over predictor-training episodes."""
    return make_world(WORLDS[i % 4], cfg)


mixed_world.per_episode = True
