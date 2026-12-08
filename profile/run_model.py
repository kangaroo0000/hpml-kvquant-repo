"""
Run LongLive 1.0 or Self Forcing inference with (a) per-component GPU timing
(M1) and (b) the cached-KV attention swapped for a quantized variant (M6).

It patches the model code in-process, then runs the authors' own inference.py,
so the generated videos and pipeline are theirs.

  --kv-mode bf16                 unchanged model (baseline, reference videos)
  --kv-mode fp8|int8|int4|int2   quantize the cached K/V
     --kv-method rtn|kivi|quarot   literature quantizer for integer modes (kvq/baselines.py)
     --bias-corr                   Jensen-bias correction (Tuncer et al.) on cached scores
     --kv-impl fakequant  quantize+dequantize, then exact attention: quality only (any method)
     --kv-impl fused      our fused Triton kernel (fp8, int4 rtn [+bias-corr]): checks the
                          kernel end-to-end; time includes per-call re-quantization, so do
                          NOT report it as a speedup
  (Keeping the cache quantized in memory across steps is bench/streaming_sim.py.)

The current chunk's keys (and the sink frames, with --sink-bf16) stay BF16.

Outputs  results/<tag>/timing.json   GPU ms per component, video and DiT frames/s, peak memory
         results/<tag>/videos/*.mp4  the videos

Examples
  python profile/run_model.py --model longlive --model-dir /workspace/LongLive/LongLive1.0 \
      --tag h100_ll_bf16_30s --seconds 30
  python profile/run_model.py --model selfforcing --model-dir /workspace/Self-Forcing \
      --tag a100_sf_int4_rtn_5s --seconds 5 --kv-mode int4 --prompt-file prompts/vbench_subset.txt
"""
import argparse, atexit, json, os, runpy, sys, tempfile, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["longlive", "selfforcing"], default="longlive")
ap.add_argument("--model-dir", "--longlive-dir", dest="model_dir", required=True)
ap.add_argument("--config", default=None, help="default: the model's standard inference config")
ap.add_argument("--tag", required=True)
ap.add_argument("--seconds", type=int, default=30, help="video length; 4 latent frames per second")
ap.add_argument("--prompt", default="A red fox trots through a snowy pine forest at sunrise, cinematic, steady tracking shot.")
ap.add_argument("--prompt-file", help="one prompt per line (overrides --prompt)")
ap.add_argument("--local-attn", type=int, default=None, help="override local_attn_size (frames); -1 = global attention")
ap.add_argument("--sink", type=int, default=None, help="override sink_size (frames)")
ap.add_argument("--kv-mode", choices=["bf16", "fp8", "fp8blk", "int8", "int4", "int2"], default="bf16")
ap.add_argument("--kv-method", choices=["rtn", "kivi", "quarot"], default="rtn")
ap.add_argument("--bias-corr", action="store_true")
ap.add_argument("--kv-impl", choices=["fakequant", "fused"], default="fakequant")
ap.add_argument("--group", type=int, default=32)
ap.add_argument("--sink-bf16", action="store_true", help="keep sink frames in BF16")
ap.add_argument("--no-timing", action="store_true", help="skip per-module CUDA events")
ap.add_argument("--trace", action="store_true", help="also dump a torch.profiler chrome trace (use short videos)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if a.prompt_file:                      # resolve before we chdir into the model repo
    a.prompt_file = os.path.abspath(a.prompt_file)

out_dir = os.path.abspath(os.path.join(HERE, "..", "results", a.tag))
os.makedirs(out_dir, exist_ok=True)
ll = os.path.abspath(a.model_dir)
os.chdir(ll)
sys.path.insert(0, ll)
if a.kv_mode == "fp8blk":
    a.kv_impl = "fused"   # its error comes from the kernel (FP8 Q and P), so only the kernel measures it
if a.kv_impl == "fused" and not (a.kv_mode in ("fp8", "fp8blk") or (a.kv_mode == "int4" and a.kv_method == "rtn")):
    sys.exit("--kv-impl fused supports fp8, fp8blk and int4 rtn only")
if a.bias_corr and a.kv_mode in ("bf16", "fp8", "fp8blk"):
    sys.exit("--bias-corr applies to integer key quantization")

import torch
from omegaconf import OmegaConf

# ---------------- config overrides ----------------
if a.config is None:
    a.config = "configs/longlive_inference.yaml" if a.model == "longlive" else "configs/self_forcing_dmd.yaml"
cfg = OmegaConf.load(a.config)
# 4 latent frames per second + the first frame, rounded down to whole chunks:
# 5 s -> 21 (the standard Self Forcing / VBench clip), 30 s -> 120, 60 s -> 240
frames = a.seconds * 4 + 1
frames -= frames % cfg.num_frame_per_block
if a.model == "selfforcing":
    if frames > 21 and int(cfg.get("model_kwargs", {}).get("local_attn_size", -1)) == -1 and a.local_attn in (None, -1):
        sys.exit("Self Forcing's cache holds 21 latent frames (~5 s); use --seconds 5 or set --local-attn")
cfg.num_output_frames = frames
cfg.output_folder = os.path.join(out_dir, "videos")
cfg.seed = a.seed
if a.local_attn is not None or a.sink is not None:
    if "model_kwargs" not in cfg:
        cfg.model_kwargs = {}
if a.local_attn is not None:
    cfg.model_kwargs.local_attn_size = a.local_attn
if a.sink is not None:
    cfg.model_kwargs.sink_size = a.sink
if a.prompt_file:
    prompt_path = os.path.abspath(a.prompt_file)
else:
    prompt_path = os.path.join(out_dir, "prompt.txt")
    open(prompt_path, "w").write(a.prompt + "\n")
cfg.data_path = prompt_path
cfg_path = os.path.join(out_dir, "config.yaml")
OmegaConf.save(cfg, cfg_path)
sink_tokens = int(cfg.get("model_kwargs", {}).get("sink_size", 0)) * 1560

# ---------------- patches ----------------
import wan.modules.causal_model as cm
import wan.modules.model as wm
import utils.wan_wrapper as ww
import pipeline.causal_inference as ci

events = defaultdict(list)   # name -> [(start, end)]
counts = defaultdict(int)


def timed(name, fn):
    if a.no_timing:
        return fn

    def wrapper(*args, **kw):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn(*args, **kw)
        e.record()
        events[name].append((s, e)); counts[name] += 1
        return out
    wrapper.__wrapped__ = fn
    return wrapper


orig_attention = cm.attention


BITS = {"int8": 8, "int4": 4, "int2": 2}


def kv_attention(q, k, v, *args, **kw):
    nq = q.shape[1]
    if a.kv_mode == "bf16" or k.shape[1] <= nq or args or kw:
        return orig_attention(q, k, v, *args, **kw)
    s0 = sink_tokens if a.sink_bf16 else 0
    cached_k, cached_v = k[:, s0:-nq], v[:, s0:-nq]
    if cached_k.shape[1] == 0:
        return orig_attention(q, k, v)
    fresh_k = torch.cat([k[:, :s0], k[:, -nq:]], 1) if s0 else k[:, -nq:]
    fresh_v = torch.cat([v[:, :s0], v[:, -nq:]], 1) if s0 else v[:, -nq:]
    if a.kv_impl == "fused":
        from kvq import QuantKV
        from kvq.triton_attn import fused_kv_attention
        cache = QuantKV.from_bf16(cached_k, cached_v, a.kv_mode, a.group,
                                  v_transposed=a.kv_mode == "fp8blk", block_tokens=128)
        return fused_kv_attention(q.to(torch.bfloat16), cache, fresh_k, fresh_v,
                                  bias_corr=a.bias_corr).to(q.dtype)
    from kvq.baselines import fake_quant_kv, attention_with_cache
    method = "fp8" if a.kv_mode == "fp8" else a.kv_method
    fq = fake_quant_kv(cached_k, cached_v, method, BITS.get(a.kv_mode, 8), a.group)
    if a.bias_corr:
        return attention_with_cache(q, fq.k, fq.v, fresh_k, fresh_v, fq.k_step, fq.rot, bias_corr=True)
    return orig_attention(q, torch.cat([fq.k, fresh_k], 1), torch.cat([fq.v, fresh_v], 1))


cm.attention = timed("attn_kernel", kv_attention)
cm.CausalWanSelfAttention.forward = timed("self_attn_total", cm.CausalWanSelfAttention.forward)
cm.CausalWanAttentionBlock.forward = timed("block_total", cm.CausalWanAttentionBlock.forward)
for cls in set(wm.WAN_CROSSATTENTION_CLASSES.values()):
    cls.forward = timed("cross_attn", cls.forward)
ww.WanVAEWrapper.decode_to_pixel = timed("vae_decode", ww.WanVAEWrapper.decode_to_pixel)
if hasattr(ww.WanVAEWrapper, "decode_to_pixel_chunk"):
    ww.WanVAEWrapper.decode_to_pixel_chunk = timed("vae_decode", ww.WanVAEWrapper.decode_to_pixel_chunk)
ww.WanTextEncoder.forward = timed("text_encoder", ww.WanTextEncoder.forward)

wall = {}
orig_inference = ci.CausalInferencePipeline.inference


def inference(self, *args, **kw):
    # keep only the LAST video's timing (the first one includes warm-up); peak memory is over all
    torch.cuda.synchronize()
    events.clear(); counts.clear()
    t0 = time.perf_counter()
    if a.trace:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            out = orig_inference(self, *args, **kw)
        prof.export_chrome_trace(os.path.join(out_dir, "trace.json"))
        with open(os.path.join(out_dir, "top_kernels.txt"), "w") as f:
            f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40))
    else:
        out = orig_inference(self, *args, **kw)
    torch.cuda.synchronize()
    wall["inference_s"] = time.perf_counter() - t0
    wall["videos"] = wall.get("videos", 0) + 1
    wall["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
    wall["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
    return out


ci.CausalInferencePipeline.inference = inference


@atexit.register
def dump():
    if not wall:
        return
    torch.cuda.synchronize()
    ms = {k: sum(s.elapsed_time(e) for s, e in v) for k, v in events.items()}
    res = dict(
        tag=a.tag, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        model=a.model, kv_mode=a.kv_mode, kv_method=a.kv_method if a.kv_mode not in ("bf16", "fp8", "fp8blk") else "",
        bias_corr=a.bias_corr, kv_impl=a.kv_impl, sink_bf16=a.sink_bf16,
        latent_frames=frames, video_frames=frames * 4, seconds=a.seconds,
        local_attn_size=cfg.get("model_kwargs", {}).get("local_attn_size"),
        sink_size=cfg.get("model_kwargs", {}).get("sink_size"),
        videos_generated=wall.get("videos"), timing_from="last video",
        inference_s=round(wall["inference_s"], 2),
        video_fps=round(frames * 4 / wall["inference_s"], 2),
        peak_alloc_gb=round(wall["peak_alloc_gb"], 2), peak_reserved_gb=round(wall["peak_reserved_gb"], 2),
        gpu_ms={k: round(v, 1) for k, v in ms.items()}, calls=dict(counts),
    )
    if ms.get("block_total"):
        # DiT-only frames/s (Forcing-KV reports FPS "within the DiT"): transformer blocks only
        res["dit_fps"] = round(frames * 4 / (ms["block_total"] / 1000), 2)
    if ms:
        blk = ms.get("block_total", 0)
        sa, ca, ak = ms.get("self_attn_total", 0), ms.get("cross_attn", 0), ms.get("attn_kernel", 0)
        split = {
            "self_attn_kernel": ak,
            "self_attn_other (qkv proj, rope, cache clone/roll)": sa - ak,
            "cross_attn": ca,
            "ffn_norm_modulation": blk - sa - ca,
            "vae_decode": ms.get("vae_decode", 0),
            "text_encoder": ms.get("text_encoder", 0),
        }
        tot = sum(split.values())
        res["breakdown_pct"] = {k: round(100 * v / tot, 1) for k, v in split.items()} if tot else {}
    with open(os.path.join(out_dir, "timing.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("\n==== run_model summary ====")
    print(json.dumps({k: res.get(k) for k in ("gpu", "model", "kv_mode", "kv_method", "bias_corr", "kv_impl",
                                              "seconds", "inference_s", "video_fps", "dit_fps", "peak_alloc_gb")}, indent=1))
    for k, v in res.get("breakdown_pct", {}).items():
        print(f"  {v:5.1f}%  {k}")
    print(f"saved {out_dir}/timing.json")


torch.manual_seed(a.seed)
if a.model == "longlive":
    sys.argv = ["inference.py", "--config_path", cfg_path]
else:
    sys.argv = ["inference.py", "--config_path", cfg_path, "--checkpoint_path", "checkpoints/self_forcing_dmd.pt",
                "--data_path", prompt_path, "--output_folder", cfg.output_folder,
                "--num_output_frames", str(frames), "--use_ema", "--save_with_index", "--seed", str(a.seed)]
runpy.run_path(os.path.join(ll, "inference.py"), run_name="__main__")
