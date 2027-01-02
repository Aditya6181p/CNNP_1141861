"""Rate-quality measurement on real UAV footage (optional: the results are already stored in data/video_rate_quality.csv).

What it does, step by step
  1. cut 1280x720 views out of each clip (a 4K drone frame contains several different scenes),
  2. encode every view at eight bitrates with H.264 in low-latency mode, as a live UAV encoder would,
  3. score every encoding against the original with VMAF (0-100, the usual perceptual video score).

Use your own footage:  python measure_video.py my_clip1.mp4 my_clip2.mp4
Needs: ffmpeg on the PATH and  pip install vmaf-torch
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

RATES = (0.33, 0.66, 0.99, 1.65, 2.64, 3.96, 5.94, 9.9)  # Mbps, all on the ladder of the base paper
W, H, FRAMES = 1280, 720, 96
VIEWS = {"whole scene": "scale=1280:720", "top left": "crop=1280:720:200:150", "centre": "crop=1280:720:1280:720", "bottom right": "crop=1280:720:2400:1350"}
VIEWS_HD = {"whole scene": "scale=1280:720", "top left": "crop=1280:720:0:0", "centre": "crop=1280:720:320:180", "bottom right": "crop=1280:720:640:360"}  # 1080p clips
VIEWS_SAVANNA = {"whole scene": "scale=1280:720", "top left": "crop=1280:720:0:620", "centre": "crop=1280:720:2000:700", "bottom right": "crop=1280:720:2400:1350"}  # views that avoid the drawn boxes


def ff(*args):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, capture_output=True).stdout


def luma(path):
    raw = ff("-i", str(path), "-frames:v", str(FRAMES), "-f", "rawvideo", "-pix_fmt", "gray", "-")
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def main(clips):
    import torch
    from vmaf_torch import VMAF
    torch.set_num_threads(1)
    vmaf = VMAF()
    vmaf.eval()
    out = Path(__file__).parent / "data" / "video_rate_quality.csv"
    out.parent.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for clip in clips:
            a, b = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", clip], capture_output=True, text=True).stdout.strip().strip(",").split("/")
            fps = float(a) / float(b)
            wide = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width", "-of", "csv=p=0", clip], capture_output=True, text=True).stdout.strip().strip(","))
            for view, flt in (VIEWS_HD if wide < 3000 else VIEWS_SAVANNA if "DJI_0001" in clip else VIEWS).items():
                ref = Path(tmp) / "ref.y4m"
                ff("-i", clip, "-vf", flt, "-frames:v", str(FRAMES), "-pix_fmt", "yuv420p", str(ref))
                r = luma(ref)
                for rate in RATES:
                    enc = Path(tmp) / "enc.mp4"
                    k = f"{int(rate * 1000)}k"
                    ff("-i", str(ref), "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-g", "30", "-b:v", k, "-maxrate", k, "-bufsize", f"{int(rate * 500)}k", str(enc))
                    d = luma(enc)
                    n = min(len(r), len(d), 72)  # skip the first second, where rate control settles
                    to = lambda a: torch.from_numpy(a.astype(np.float32))[:, None]
                    with torch.no_grad():
                        score = float(np.mean([float(vmaf(to(r[i:i + 14]), to(d[i:i + 14])).mean()) for i in range(30, n - 13, 14)]))
                    real = enc.stat().st_size * 8 / 1e6 / (len(d) / fps)
                    rows.append((Path(clip).stem, view, rate, round(real, 3), round(min(score, 100.0), 2)))
                    print(f"  {Path(clip).stem:12s} {view:13s} {rate:5.2f} Mbps (measured {real:5.2f})  VMAF {score:5.1f}", flush=True)
    add = "--add" in sys.argv
    with open(out, "a" if add else "w", newline="") as f:
        w = csv.writer(f)
        if not add:
            w.writerow(("clip", "view", "target_mbps", "measured_mbps", "vmaf"))
        w.writerows(rows)
    print("saved", out)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a != "--add"])
