"""STEP 1: the corrected simulator. Checks that the channel really behaves as claimed."""
import numpy as np
import pandas as pd

import channel
import logbook as log
from settings import World, seeds


def measured_doppler(sinr_db):
    """Highest frequency with noticeable power in the fading of one UAV without line of sight (envelope: up to 2 x Doppler)."""
    x = 10 ** (sinr_db / 20)
    x = x - x.mean(axis=0)
    p = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).mean(axis=1)
    c = np.cumsum(p) / p.sum()
    return np.fft.rfftfreq(len(x), 1e-3)[np.searchsorted(c, 0.99)] / 2


def main():
    ok = True
    log.step(1, "Corrected simulator")
    log.issue("motion ran 25 times faster than the fading, shadowing changed within milliseconds, and link direction was unclear")
    log.cause("the old channel used mobility_time_scale = 25, a Doppler term scaled by 0.25 and a shadowing correlation of 0.92 per TTI")
    log.fix("one speed for both: position moves by v t and fading uses v fc / c; shadowing decorrelates over 50 m of flight")
    log.fix("uplink made explicit: the base station measures sounding signals (SRS), every UAV has a 23 dBm limit and open-loop power control")
    log.fix("path loss, line-of-sight probability, shadowing and K factor of 3GPP TR 36.777 UMa-AV are the main case, not a side test")
    w = World()
    e = channel.tr36777(w, 2000, seeds("demo", 1)[0], keep_sinr=True)
    moved = np.hypot(*(e.pos[-1] - e.pos[0]).T).mean()
    ok &= log.check("UAVs move at the real speed", abs(moved - 12 * 1.999) < 0.1, f"{moved:.1f} m in 2 s at 12 m/s")
    ok &= log.check("Doppler from the same speed", abs(e.doppler_hz - 140) < 1, f"{e.doppler_hz:.1f} Hz at 12 m/s and 3.5 GHz")
    slow = [channel.tr36777(World(speed=v, K=40, iot_std=0.0), 2000, s, True) for v in (6.0, 12.0) for s in seeds("demo", 4)]
    f = [measured_doppler(np.concatenate([x.sinr[:, ~x.los][:, :, ::8].reshape(2000, -1) for x in slow[i:i + 4]], axis=1)) for i in (0, 4)]
    ok &= log.check("fading speed follows the UAV speed", 1.6 < f[1] / f[0] < 2.4, f"measured {f[0]:.0f} Hz at 6 m/s and {f[1]:.0f} Hz at 12 m/s (99 % of the envelope spectrum, halved; interference held constant)")
    jumps = np.mean([(np.abs(np.diff(x.sinr.mean(axis=2)[:, x.los], axis=0)) > 6).mean() for x in slow])
    ok &= log.check("no flicker of the line-of-sight state", jumps < 1e-3, f"{1e3 * jumps:.2f} jumps above 6 dB per second and UAV")
    rows = []
    for s in seeds("demo", 40):
        x = channel.tr36777(w, 200, s, True)
        for k in range(w.K):
            rows.append((x.dist[0, k], x.los[k], x.sinr[:, k].mean(), x.pref[0, k], (x.true[:, k] != x.seen[:, k]).mean(), x.true[:, k].std(axis=1).mean()))
    d = pd.DataFrame(rows, columns=["distance", "los", "sinr_db", "full_power_rbs", "wrong_cqi", "cqi_spread_over_rbs"])
    d["ring"] = pd.cut(d.distance, [0, 600, 1000, 1400, 1800], labels=["<600 m", "600-1000 m", "1000-1400 m", ">1400 m"])
    log.table(d.groupby("ring", observed=True)[["los", "sinr_db", "full_power_rbs", "wrong_cqi", "cqi_spread_over_rbs"]].agg({"los": "mean", "sinr_db": "median", "full_power_rbs": "median", "wrong_cqi": "mean", "cqi_spread_over_rbs": "mean"}).round(2), "link statistics by distance")
    log.result(f"line of sight for {100 * d.los.mean():.0f} % of the UAVs; the reported CQI differs from the CQI at transmission in {100 * d.wrong_cqi.mean():.0f} % of the cases")
    log.note("do RBs have to be contiguous? Not with CP-OFDM: TS 38.214 resource allocation type 0 allows any set of RB groups (4 RBs per group at 52 RBs). "
             "Single RBs are the base paper's model and the main case; step 5 also tests groups of 4")
    return ok


if __name__ == "__main__":
    main()
