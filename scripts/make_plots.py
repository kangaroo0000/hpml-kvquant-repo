"""Make report figures from whatever CSV/JSON results exist in results/.
   python scripts/make_plots.py     -> results/figs/*.png"""
import glob, json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

plt.rcParams["axes.prop_cycle"] = cycler(color=plt.cm.tab20.colors)   # >10 methods: no repeated colors
import pandas as pd

R = os.path.join(os.path.dirname(__file__), "..", "results")
F = os.path.join(R, "figs"); os.makedirs(F, exist_ok=True)


def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(F, name), dpi=150); plt.close(); print("wrote", name)


# M3/M4: kernel time vs cache length
for path in glob.glob(os.path.join(R, "m34_fused*.csv")):
    df = pd.read_csv(path)
    for nq, d in df.groupby("nq"):
        plt.figure(figsize=(6, 4))
        for m, g in d.groupby("method"):
            plt.plot(g.ncache / 1560, g.ms, marker="o", label=m)
        plt.xlabel("cached latent frames"); plt.ylabel("ms per attention call (1 layer)")
        plt.title(f"{d.gpu.iloc[0]}, query {nq} tokens"); plt.legend(fontsize=7); plt.grid(alpha=.3)
        save(f"{os.path.basename(path)[:-4]}_nq{nq}.png")

# M5: per-chunk attention time over the video
for path in glob.glob(os.path.join(R, "m5_stream*.csv")):
    df = pd.read_csv(path)
    plt.figure(figsize=(6, 4))
    for m, g in df.groupby("method"):
        plt.plot(g.video_s, g.attn_ms_per_chunk, label=m)
    plt.xlabel("video time (s)"); plt.ylabel("self-attn ms per chunk (30 layers x 5 passes)")
    plt.title(f"{df.gpu.iloc[0]}, policy={df.policy.iloc[0]}"); plt.legend(fontsize=7); plt.grid(alpha=.3)
    save(f"{os.path.basename(path)[:-4]}.png")

# M6: max video length before OOM
for path in glob.glob(os.path.join(R, "m6_oom*.csv")):
    df = pd.read_csv(path)
    plt.figure(figsize=(4.5, 3.5))
    plt.bar(df["mode"], df.max_video_s)
    plt.ylabel("longest video before OOM (s)"); plt.title(f"{df.gpu.iloc[0]}, global attention")
    save(f"{os.path.basename(path)[:-4]}.png")

# M6: quality drift
for path in glob.glob(os.path.join(R, "quality*.csv")):
    df = pd.read_csv(path)
    df = df[df.t_start_s.astype(str) != "all"].copy(); df["t"] = df.t_start_s.astype(float)
    for metric in [c for c in ("psnr", "lpips") if c in df]:
        plt.figure(figsize=(6, 4))
        for t, g in df.groupby("test"):
            g = g.groupby("t")[metric].mean()          # average over prompts
            plt.plot(g.index, g.values, marker="o", label=t)
        plt.xlabel("video time (s)"); plt.ylabel(f"{metric} vs BF16"); plt.legend(fontsize=7); plt.grid(alpha=.3)
        save(f"{os.path.basename(path)[:-4]}_{metric}.png")

# M1: time breakdown
rows = []
for path in glob.glob(os.path.join(R, "*", "timing.json")):
    j = json.load(open(path))
    if j.get("breakdown_pct"):
        rows.append(dict(tag=j["tag"], **j["breakdown_pct"]))
if rows:
    df = pd.DataFrame(rows).set_index("tag")
    df.plot.barh(stacked=True, figsize=(8, 0.6 * len(df) + 2))
    plt.xlabel("% of GPU time"); plt.legend(fontsize=7, loc="lower right")
    save("m1_breakdown.png")
