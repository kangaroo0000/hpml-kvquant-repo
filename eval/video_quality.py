"""
M6 quality: compare a quantized-cache video to the BF16 reference video
(same prompt, same seed). Reports PSNR / SSIM / LPIPS overall and per time
bin, because quantization error in a streaming model shows up as drift that
grows with video length.

  python eval/video_quality.py --ref-dir results/a100_bf16_30s \
      --test-dirs results/a100_fp8_30s results/a100_int4_30s --out results/quality_30s.csv

Videos are matched by file name (same prompt index and seed).
"""
import argparse, csv, glob, os

import numpy as np
import torch
import imageio.v3 as iio
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim


def load(path):
    return iio.imread(path, plugin="pyav")          # [T, H, W, 3] uint8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--test-dirs", nargs="+", required=True)
    ap.add_argument("--bin-seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--out", default="results/quality.csv")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = None
    if not a.no_lpips:
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).to(dev)

    rows = []
    refs = {os.path.basename(p): p for p in glob.glob(os.path.join(a.ref_dir, "videos", "*.mp4"))}
    assert refs, f"no reference videos in {a.ref_dir}/videos"
    for tdir in a.test_dirs:
        tag = os.path.basename(os.path.normpath(tdir))
        for tpath in sorted(glob.glob(os.path.join(tdir, "videos", "*.mp4"))):
            name = os.path.basename(tpath)
            if name not in refs:
                print("no reference for", tpath); continue
            ref, vid = load(refs[name]), load(tpath)
            T = min(len(ref), len(vid))
            per = []
            for t in range(T):
                r, x = ref[t], vid[t]
                row = dict(psnr=psnr(r, x, data_range=255), ssim=ssim(r, x, channel_axis=2, data_range=255))
                if lp is not None:
                    to = lambda im: torch.from_numpy(im).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
                    with torch.no_grad():
                        row["lpips"] = lp(to(r), to(x)).item()
                per.append(row)
            bin_f = int(a.bin_seconds * a.fps)
            for b0 in range(0, T, bin_f):
                chunk = per[b0:b0 + bin_f]
                rec = dict(test=tag, video=name, t_start_s=b0 / a.fps, t_end_s=min(T, b0 + bin_f) / a.fps)
                for k in chunk[0]:
                    rec[k] = round(float(np.mean([c[k] for c in chunk])), 4)
                rows.append(rec)
            overall = {k: np.mean([c[k] for c in per]) for k in per[0]}
            print(f"{tpath}: " + "  ".join(f"{k}={v:.4f}" for k, v in overall.items()) + f"  ({T} frames)")
            rows.append(dict(test=tag, video=name, t_start_s="all", t_end_s=T / a.fps,
                             **{k: round(float(v), 4) for k, v in overall.items()}))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("saved", a.out)


if __name__ == "__main__":
    main()
