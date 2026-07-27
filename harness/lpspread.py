#!/usr/bin/env python3
"""lpspread.py -- does a kvdiv capture actually have resolution?

The smoke capture showed every top-1 logprob at -0.0: greedy decoding on a retrieval task is
saturated, so "top-1 agreement" and "mean |dlogprob| on the chosen token" may both be trivially
identical between arms regardless of KV precision. That would be a THIRD ceilinged metric.

The sensitive channel is the RUNNER-UP distribution: ranks 2-5 are far from saturation and move with
any perturbation of the attention state. This script reports whether that channel has usable dynamic
range before the comparison is trusted.
"""
import json, statistics, sys

d = json.load(open(sys.argv[1]))
for cap in d["captures"]:
    st = cap["steps"]
    sat = sum(1 for s in st if s["lp"] is not None and s["lp"] > -1e-4)
    print(f"ctx={cap['prompt_tokens']} steps={len(st)} top1_saturated={sat}/{len(st)}")
    margins = [s["top"][0]["lp"] - s["top"][1]["lp"] for s in st if len(s["top"]) > 1]
    alts = [t["lp"] for s in st for t in s["top"][1:]]
    if margins:
        print(f"  margin(top1-top2): min={min(margins):.4f} "
              f"median={statistics.median(margins):.4f} max={max(margins):.4f}")
    if alts:
        print(f"  rank2-5 logprobs : min={min(alts):.3f} max={max(alts):.3f} "
              f"median={statistics.median(alts):.3f}")
    for i, s in enumerate(st[:6]):
        tops = "  ".join(f"{t['lp']:.3f}" for t in s["top"])
        print(f"    step{i:>2} tok={s['tok']!r:>10}  {tops}")
    if margins and min(margins) > 5.0:
        print("  !! every step is decided by >5 nats. Top-1 agreement CANNOT discriminate here;")
        print("     the runner-up logprobs are the only channel with resolution.")
