"""Print and save the software/hardware environment. Run on every machine before benchmarking."""
import json, os, platform, subprocess, sys
import torch
info = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda)
try:
    import triton; info["triton"] = triton.__version__
except Exception as e:
    info["triton"] = f"missing ({e})"
try:
    import flash_attn; info["flash_attn"] = flash_attn.__version__
except Exception:
    info["flash_attn"] = "missing"
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1),
                capability=f"{p.major}.{p.minor}", fp8_tensor_cores=(p.major, p.minor) >= (8, 9))
    try:
        info["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,power.limit", "--format=csv,noheader"], text=True).strip()
    except Exception:
        pass
else:
    info["gpu"] = "none"
print(json.dumps(info, indent=1))
out = os.path.join(os.path.dirname(__file__), "..", "results",
                   f"env_{info['gpu'].replace(' ', '_')}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(info, open(out, "w"), indent=1)
print("saved", os.path.normpath(out))
if "H100" in info.get("gpu", "") and "PCIe" not in info["gpu"]:
    print("WARNING: not an H100 PCIe -> numbers are not comparable with the midpoint checkpoint")
