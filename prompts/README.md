Prompt sets (one prompt per line; a run's video k comes from line k).

| File | Lines | Source | Used by |
|---|---|---|---|
| moviegen_128_extended.txt | 128 | first 128 of Self Forcing's `MovieGenVideoBench_extended.txt` | TempoKV main tables, Forcing-KV 30/60 s (VBench-Long) |
| moviegen_128.txt | 128 | first 128 of MovieGenBench `MovieGenVideoBench.txt` (original wording) | same prompts, short form |
| moviegen_16_extended.txt | 16 | first 16 of the above | sweeps (proposal: prompt subset, 60 s only for final configs) |
| vbench_946.txt / _extended | 946 | VBench `all_dimension.txt` (Self Forcing's extended version) | Forcing-KV 5 s clips |
| vbench_subset*.txt | 106 | every 9th VBench prompt | 5 s sweeps |
| eval_prompts.txt | 5 | ours | smoke tests |

Self Forcing and LongLive generate from the extended prompts in their own scripts, so use the
`_extended` files for anything you compare against the papers.
