"""
Put our measurements next to the numbers reported in the referenced papers.
   python scripts/compare_to_literature.py   -> results/literature_comparison.md

Reads whatever exists in results/ (missing experiments show as "-").
Paper numbers: baselines/literature_baselines.csv (see baselines/LITERATURE.md for caveats:
different GPUs and, for TempoKV quality, possibly different window settings).
"""
import glob, json, os, re

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
lit = pd.read_csv(os.path.join(ROOT, "baselines", "literature_baselines.csv"), dtype=str)


def L(paper, method, metric, setting=None):
    d = lit[(lit.paper.str.startswith(paper)) & (lit.method == method) & (lit.metric == metric)]
    if setting:
        d = d[d.setting.fillna("").str.contains(setting, regex=False)]
    return d.value.iloc[0] if len(d) else "-"


def csvs(pat):
    fs = glob.glob(os.path.join(R, pat))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def timings():
    out = {}
    for f in glob.glob(os.path.join(R, "*", "timing.json")):
        j = json.load(open(f)); out[j["tag"]] = j
    return out


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


lines = ["# Our results vs. the referenced papers\n",
         "Paper numbers are from other GPUs/models where noted; compare ratios and trends, not absolute values.\n"]
T = timings()

# 1. compression
m34 = csvs("m34_fused_*.csv")
m34f = csvs("m34_flex_*.csv")
lines += ["## KV-cache compression (INT4, group 32)\n", "| | paper | ours |", "|---|---|---|"]
ours = None
if m34 is not None:
    row = m34.groupby("method").cache_mb.max()
    bcol = "sdpa_cudnn" if "sdpa_cudnn" in row else "sdpa_bf16"
    if "fused_int4" in row and bcol in row:
        ours = row[bcol] / row["fused_int4"]
lines.append(f"| RTN/KIVI INT4 compression (TempoKV) | {L('TempoKV', 'RTN/KIVI/QuaRot', 'compression_x', 'INT4')}x | {fmt(ours)}x |")
if m34 is not None and "fused_fp8" in row:
    lines.append(f"| FP8 compression | - | {fmt(row[bcol] / row['fused_fp8'])}x |")

# 2. latency overhead of unfused vs fused (streaming schedule) + e2e estimate
lines += ["\n## Latency overhead vs BF16\n",
          "Baseline: BF16 with cuDNN attention (fastest BF16 on this GPU). `bf16` = our Triton kernel at BF16. "
          "Attention-only numbers are from the streaming simulation (LongLive schedule, real quantized cache). "
          "The end-to-end estimate scales them by the self-attention share of GPU time measured in the BF16 run "
          "(`e2e ~= share x (t_method / t_bf16 - 1)`).\n",
          "| method | paper e2e overhead | ours: attention-only | ours: e2e estimate |", "|---|---|---|---|"]
m5 = csvs("m5_stream_*.csv")
share = None
for tag, j in T.items():
    if j.get("kv_mode") == "bf16" and j.get("model") == "longlive" and j.get("breakdown_pct"):
        share = j["breakdown_pct"].get("self_attn_kernel", 0) / 100
        break
paper = {"unfused_int4": L("TempoKV", "RTN/KIVI", "latency_overhead_pct"), "unfused_fp8": "-",
         "int4": "goal: <= 0", "fp8": "goal: < 0", "fp8dot": "goal: < 0", "fp8blk": "goal: < 0", "int4bc": "-"}
if m5 is not None:
    for pol, d in m5.groupby("policy"):
        bm = "bf16_cudnn" if (d.method == "bf16_cudnn").any() else "bf16"
        base = d[d.method == bm].attn_ms_per_chunk.iloc[1:].mean()
        for m in ["bf16", "unfused_fp8", "unfused_int4", "fp8", "fp8dot", "fp8blk", "int4", "int4bc"]:
            x = d[d.method == m].attn_ms_per_chunk.iloc[1:]
            if len(x) == 0:
                continue
            ov = 100 * (x.mean() / base - 1)
            e2e = f"{share * ov:+.1f}%" if share else "(run e2e first)"
            lines.append(f"| {m} ({pol}) | {paper.get(m, '-')}{'%' if paper.get(m, '-')[0].isdigit() else ''} | {ov:+.1f}% | {e2e} |")
else:
    lines.append("| (run m5) | | | |")

# 3. bias correction overhead
lines += ["\n## Jensen-bias correction overhead (Tuncer et al.)\n",
          "| implementation | overhead vs same path without correction |", "|---|---|",
          f"| paper: FlexAttention, MAGI-1, e2e | {L('Quantized Keys', 'bias correction (FlexAttention)', 'latency_overhead_pct')}% |"]
bc_src = pd.concat([d for d in (m34, m34f) if d is not None], ignore_index=True) if (m34 is not None or m34f is not None) else None
if bc_src is not None:
    big = bc_src[bc_src.ncache == bc_src.ncache.max()].drop_duplicates(["nq", "method"], keep="last")
    for nq, d in big.groupby("nq"):
        ms = d.set_index("method").ms
        if {"flex_int4", "flex_int4_bc"} <= set(ms.index):
            lines.append(f"| ours, FlexAttention unfused, kernel (Nq={nq}) | {100 * (ms.flex_int4_bc / ms.flex_int4 - 1):+.1f}% |")
        if {"fused_int4", "fused_int4_bc"} <= set(ms.index):
            lines.append(f"| ours, fused Triton, kernel (Nq={nq}) | {100 * (ms.fused_int4_bc / ms.fused_int4 - 1):+.1f}% |")

# 4. frames/s
lines += ["\n## Frames/s (BF16, full KV)\n",
          "Forcing-KV: H200, DiT-only FPS. LongLive paper: H100 (variant not stated), video FPS. Ours: H100 PCIe.\n",
          "| model, length | paper | ours DiT fps | ours video fps | run |", "|---|---|---|---|---|"]
for model, secs, key in [("longlive", 5, "5 s VBench"), ("longlive", 30, "30 s"), ("longlive", 60, "60 s"),
                         ("selfforcing", 5, "5 s VBench")]:
    paper_v = L("Forcing-KV", "Full KV", "dit_fps", key) if model == "longlive" else \
        L("Forcing-KV", "Full KV", "dit_fps", key)
    pl = lit[(lit.paper == "Forcing-KV") & (lit.method == "Full KV") & (lit.metric == "dit_fps") &
             (lit.model == ("LongLive" if model == "longlive" else "Self Forcing")) &
             (lit.setting.str.startswith(f"{secs} s"))]
    paper_v = pl.value.iloc[0] if len(pl) else "-"
    hit = [j for j in T.values() if j.get("model") == model and j.get("seconds") == secs and j.get("kv_mode") == "bf16"
           and "h100" in j["tag"]]
    j = hit[0] if hit else {}
    lines.append(f"| {model} {secs}s | {paper_v} | {fmt(j.get('dit_fps'))} | {fmt(j.get('video_fps'))} | {j.get('tag', '-')} |")
lines.append(f"| LongLive (paper, video fps) | {L('LongLive', 'BF16', 'video_fps')} | | | |")

# 5. memory / OOM
oom = csvs("m6_oom_*.csv")
lines += ["\n## Longest video before OOM (global attention)\n", "| format | paper (TempoKV, Self Forcing) | ours (H100 80 GB, LongLive shapes) |", "|---|---|---|"]
for mode in ["bf16", "fp8", "fp8blk", "int4"]:
    o = "-"
    if oom is not None and (oom["mode"] == mode).any():
        r = oom[oom["mode"] == mode].iloc[0]
        o = f"{int(r.max_latent_frames) * 4} video frames ({r.max_video_s:.0f} s)"
    p = f"~{L('TempoKV', 'BF16', 'oom_video_frames')} video frames" if mode == "bf16" else "-"
    lines.append(f"| {mode} | {p} | {o} |")

# 6. quality
q = csvs("quality*.csv")
lines += ["\n## Quality vs BF16 video (PSNR / LPIPS)\n",
          "TempoKV: Self Forcing, 717 frames, MovieGen-128. Ours: see run tag (tempokv_* runs follow TempoKV's "
          "setting; LongLive runs use LongLive's sink+window).\n",
          "| ours (tag) | PSNR | LPIPS | paper method | paper PSNR | paper LPIPS |", "|---|---|---|---|---|---|"]
if q is not None:
    allr = q[q.t_start_s.astype(str) == "all"].groupby("test")[["psnr", "lpips"]].mean()
    for tag, r in allr.iterrows():
        m = re.search(r"_(int[248])_(rtn|kivi|quarot)", tag)
        pm, pp, plp = "-", "-", "-"
        if m:
            bits, meth = m.group(1).upper(), {"rtn": "RTN", "kivi": "KIVI", "quarot": "QuaRot"}[m.group(2)]
            pm = f"{meth} {bits}" + (" (paper has no bias corr.)" if "_bc" in tag else "")
            pp = L("TempoKV", meth, "psnr", bits); plp = L("TempoKV", meth, "lpips", bits)
        lines.append(f"| {tag} | {r.psnr:.2f} | {r.lpips:.3f} | {pm} | {pp} | {plp} |")
vb = os.path.join(R, "vbench_summary.csv")
if os.path.exists(vb):
    lines += ["\n## VBench-Long, mean of 6 dimensions (TempoKV's Visual Quality)\n", "| tag | ours | ", "|---|---|"]
    for _, r in pd.read_csv(vb).iterrows():
        lines.append(f"| {r.tag} | {r.get('visual_quality_mean6', '-')} |")
    lines.append(f"\nTempoKV BF16 {L('TempoKV', 'BF16', 'visual_quality')}, RTN INT4 {L('TempoKV', 'RTN', 'visual_quality')}, "
                 f"KIVI INT4 {L('TempoKV', 'KIVI', 'visual_quality')}, QuaRot INT4 {L('TempoKV', 'QuaRot', 'visual_quality')}.")

out = os.path.join(R, "literature_comparison.md")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print("\nsaved", out)
