"""STEP 2: video quality model from real UAV footage (issue 7).

data/video_rate_quality.csv holds VMAF scores of 16 720p views from four real drone clips (urban intersection, street crossing,
savanna, river with vegetation), each encoded at eight bitrates
(measure_video.py). Here the base paper's formula  Q = theta * log10(beta * R)  is fitted to every view.
Scale: VMAF 100 corresponds to the quality of the base paper at its highest bitrate (9.9 Mbps, Q = 3.08).
"""
import numpy as np
import pandas as pd

import logbook as log
from settings import BETA, DATA, THETA

Q_TOP = THETA * np.log10(BETA * 9.9)
FIT_UP_TO = 4.2  # Mbps: a logarithm cannot follow the saturation of VMAF above this; no UAV gets more here (about 1.4 Mbps on average)


def model(r, theta, beta):
    return np.maximum(theta * np.log10(np.maximum(beta * r, 1e-9)), 0.0)


def fit_all():
    from scipy.optimize import curve_fit
    d = pd.read_csv(DATA / "video_rate_quality.csv")
    rows = []
    for (clip, view), g in d.groupby(["clip", "view"]):
        x, y = g["measured_mbps"].to_numpy(), g["vmaf"].to_numpy() / 100 * Q_TOP
        m = x <= FIT_UP_TO
        (t, b), _ = curve_fit(model, x[m], y[m], p0=(1.5, 10.0), bounds=((0.1, 0.05), (20.0, 1e4)))
        rows.append(dict(clip=clip, view=view, theta=t, beta=b, error=float(np.sqrt(np.mean((model(x[m], t, b) - y[m]) ** 2))), paper_error=float(np.sqrt(np.mean((model(x[m], THETA, BETA) - y[m]) ** 2)))))
    return d, pd.DataFrame(rows)


_CURVES = None


def vmaf(rate, view):
    """Measured VMAF at a bitrate (Mbps), linear in log(bitrate) between the measured points; 0 without video."""
    global _CURVES
    if _CURVES is None:
        d = pd.read_csv(DATA / "video_rate_quality.csv")
        _CURVES = [(np.log(g["measured_mbps"].to_numpy()), np.maximum.accumulate(g["vmaf"].to_numpy())) for _, g in d.groupby(["clip", "view"])]
    out = np.empty(len(rate))
    for k, r in enumerate(rate):
        x, y = _CURVES[int(view[k]) % len(_CURVES)]
        out[k] = np.interp(np.log(max(r, 1e-6)), x, y) * min(r / np.exp(x[0]), 1.0)
    return out


VIEWS = 16


def main():
    log.step(2, "Video quality model from real UAV footage")
    log.issue("earlier versions assumed three content classes with invented (theta, beta)")
    log.fix("measured: 4 real drone clips from 4 scene types (Songdo, street crossing, savanna: MIT licence; river: CC BY 4.0), 16 views, 8 bitrates each, scored with VMAF")
    d, f = fit_all()
    log.table(d.pivot_table(index=["clip", "view"], columns="target_mbps", values="vmaf").round(1), "VMAF by bitrate (Mbps)")
    log.table(f.round(3), "fit of Q = theta * log10(beta * R), and the error of the base paper's fixed values")
    f.to_csv(DATA / "video_fit.csv", index=False)
    log.check("the logarithmic model of the base paper describes real UAV video below 4 Mbps", f.error.mean() < 0.15, f"mean error {f.error.mean():.3f} on a scale of 0 to 3.08")
    log.check("the base paper's fixed values fit this footage", f.paper_error.mean() < 0.15, f"mean error {f.paper_error.mean():.2f}; step 5 therefore also scores both models with the measured VMAF curves themselves")
    return f


if __name__ == "__main__":
    main()
