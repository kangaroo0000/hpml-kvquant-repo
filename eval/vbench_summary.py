"""Collect VBench-Long results for one or more run dirs into results/vbench_summary.csv.
   python eval/vbench_summary.py results/a100_ll_bf16_30s results/a100_ll_int4_rtn_30s ..."""
import csv, glob, json, os, sys

DIMS = ["subject_consistency", "background_consistency", "motion_smoothness",
        "dynamic_degree", "aesthetic_quality", "imaging_quality"]
out = os.path.join(os.path.dirname(__file__), "..", "results", "vbench_summary.csv")
rows = {}
if os.path.exists(out):
    rows = {r["tag"]: r for r in csv.DictReader(open(out))}
for d in sys.argv[1:]:
    tag = os.path.basename(os.path.normpath(d))
    r = {"tag": tag}
    for f in glob.glob(os.path.join(d, "vbench", "**", "*eval_results*.json"), recursive=True):
        for k, v in json.load(open(f)).items():
            if k in DIMS:
                r[k] = round(100 * float(v[0] if isinstance(v, list) else v), 2)
    got = [r[k] for k in DIMS if k in r]
    if len(got) == len(DIMS):
        r["visual_quality_mean6"] = round(sum(got) / 6, 2)
    rows[tag] = r
    print(r)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["tag"] + DIMS + ["visual_quality_mean6"])
    w.writeheader(); [w.writerow(r) for r in rows.values()]
print("saved", os.path.normpath(out))
