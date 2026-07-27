#!/usr/bin/env python3
"""kvdiv.py -- measure KV-cache precision loss WITHOUT a ceiling.

The needle test answers "can it still find the code?". Both arms are expected to say yes, and a tie
at 5/5 cannot distinguish "fp8 KV is lossless" from "the test is too easy" -- exactly the trap
Phase 15 fell into. This instrument has no ceiling: it reads the model's raw token-level logprobs
over a long-context prompt and asks how far the fp8-KV distribution sits from the bf16-KV one.

WHAT IS AND IS NOT CLAIMED HERE
  bf16 KV is the higher-precision arm, so it is used as the REFERENCE, not as ground truth. This
  measures DIVERGENCE, not correctness. The inference is one-directional and that is enough for the
  decision at hand:
    - divergence ~= 0  ->  fp8 KV is not materially degrading attention state at 180k, so bf16 has
                           no precision to buy back. That is a real finding, not a null result.
    - divergence large ->  fp8 IS losing state; then the needle tie only meant the task was easy,
                           and bf16 deserves a harder task before any rollback.

Deterministic by construction: temperature 0, fixed seed, and the prompt is built by importing
needle-hard.py's own generator so both arms see byte-identical input. Run this on ONE arm at a time
and compare the two JSON files with --compare.
"""
import argparse, importlib.util, json, math, os, sys, urllib.request

# Override for a remote engine: VLLM_BASE=http://host:8000
# NOTE: use 127.0.0.1, not localhost -- under podman pasta, localhost resolves to IPv6
# and is refused, which looks exactly like "the server never came up".
BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:8000")


def load_needle():
    """Import the doc generator from needle-hard.py so both arms get a byte-identical prompt."""
    p = os.path.expanduser("~/needle-hard.py")
    spec = importlib.util.spec_from_file_location("needle_hard", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def post(path, payload, timeout=1200):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def capture(model, length, ntokens, think=False):
    nh = load_needle()
    doc, ptok = nh.calibrate(model, length)
    body = {"model": model,
            "messages": [{"role": "user", "content": doc + "\n\n" + nh.QUESTION}],
            "max_tokens": ntokens, "temperature": 0, "seed": 7,
            "logprobs": True, "top_logprobs": 5}
    if not think:
        # Match needle-hard2: compare logprobs over the ANSWER, not over a chain of thought.
        # With thinking on, a 64-token window lands entirely inside reasoning and `content` is None.
        body["chat_template_kwargs"] = {"enable_thinking": False}
    r = post("/v1/chat/completions", body)
    ch = r["choices"][0]
    lp = (ch.get("logprobs") or {}).get("content")
    if not lp:
        raise SystemExit("server returned no logprobs -- cannot measure divergence; "
                         "do NOT substitute a proxy metric here")
    steps = []
    for e in lp:
        top = [{"t": d.get("token"), "lp": d.get("logprob")} for d in (e.get("top_logprobs") or [])]
        steps.append({"tok": e.get("token"), "lp": e.get("logprob"), "top": top})
    return {"length": length, "prompt_tokens": r.get("usage", {}).get("prompt_tokens"),
            "n_steps": len(steps), "steps": steps,
            "text": ((ch.get("message") or {}).get("content") or "")[:400]}


def compare(a, b):
    """Divergence between two captures.

    ⚠️ TOP-1 AGREEMENT IS A CEILINGED METRIC ON THIS WORKLOAD and must not be used as the verdict.
    Measured on the live engine: every greedy step is decided by 8.4-17.1 nats (`~/lpspread.py`), so
    top-1 stays pinned under any perturbation KV precision could plausibly cause. It is reported
    below only as a sanity check, never as evidence of equivalence.

    The channel with actual resolution is the RUNNER-UP distribution: ranks 2-5 sit at -8 to -20
    nats, far from saturation, and move with any perturbation of the attention state. `rank2_5` below
    is the discriminating number.
    """
    out = []
    for la in a["captures"]:
        lb = next((x for x in b["captures"] if x["length"] == la["length"]), None)
        if not lb:
            continue
        n = min(la["n_steps"], lb["n_steps"])
        if n == 0:
            continue
        agree = sum(1 for i in range(n) if la["steps"][i]["tok"] == lb["steps"][i]["tok"])
        d1, alt, setmatch = [], [], 0
        for i in range(n):
            sa, sb = la["steps"][i], lb["steps"][i]
            if sa["tok"] == sb["tok"] and sa["lp"] is not None and sb["lp"] is not None:
                d1.append(abs(sa["lp"] - sb["lp"]))
            ma = {t["t"]: t["lp"] for t in sa["top"]}
            mb = {t["t"]: t["lp"] for t in sb["top"]}
            if set(ma) == set(mb):
                setmatch += 1
            # Compare only the runner-ups (rank 2+), matched by TOKEN not by rank, so a reordering
            # inside the tail does not masquerade as a magnitude change.
            top_a = sa["top"][0]["t"] if sa["top"] else None
            for t in set(ma) & set(mb):
                if t != top_a and ma[t] is not None and mb[t] is not None:
                    alt.append(abs(ma[t] - mb[t]))
        div = next((i for i in range(n) if la["steps"][i]["tok"] != lb["steps"][i]["tok"]), None)
        out.append({"length": la["length"], "n": n,
                    "top1_pct": round(100.0 * agree / n, 1),
                    "top5_set_pct": round(100.0 * setmatch / n, 1),
                    "chosen_mean_dlp": round(sum(d1) / len(d1), 5) if d1 else None,
                    "rank2_5_mean_dlp": round(sum(alt) / len(alt), 5) if alt else None,
                    "rank2_5_max_dlp": round(max(alt), 5) if alt else None,
                    "rank2_5_n": len(alt),
                    "first_divergence_step": div,
                    "same_text": la["text"].strip() == lb["text"].strip()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--lengths", default="20000,180000")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out")
    ap.add_argument("--compare", nargs=2, metavar=("FP8_JSON", "BF16_JSON"))
    ap.add_argument("--think", action="store_true",
                    help="leave thinking ENABLED (default off, to match needle-hard2)")
    ap.add_argument("--floor", type=float,
                    help="same-arm repeat divergence, i.e. the nondeterminism noise floor. Without "
                         "it no verdict is printed, because a raw delta means nothing on its own.")
    a = ap.parse_args()

    if a.compare:
        A, B = (json.load(open(p)) for p in a.compare)
        rows = compare(A, B)
        print(f"KV divergence: {A.get('label','?')} vs {B.get('label','?')}")
        print(f"  {'ctx':>8} {'n':>4} {'top1':>7} {'top5set':>8} "
              f"{'rank2-5 mean|dlp|':>18} {'rank2-5 max':>12}  same text")
        for r in rows:
            print(f"  {r['length']:>8} {r['n']:>4} {r['top1_pct']:>6.1f}% {r['top5_set_pct']:>7.1f}% "
                  f"{str(r['rank2_5_mean_dlp']):>18} {str(r['rank2_5_max_dlp']):>12}  {r['same_text']}")
        if a.floor is None:
            print("\n  No --floor given. A raw delta is NOT interpretable: two runs of the SAME arm")
            print("  differ because reduction order is nondeterministic. Capture fp8 twice, compare")
            print("  those to get the noise floor, then pass it as --floor.")
            return
        mx = max((r["rank2_5_mean_dlp"] or 0) for r in rows) if rows else 0
        # Measured 2026-07-26: the same-arm repeat floor is EXACTLY 0.0 at 20k/150k/180k -- this
        # engine is bitwise deterministic on this workload. A zero floor cannot be scaled, so the
        # yardstick becomes the reporting resolution instead: served logprobs land on a bf16 grid
        # (values are multiples of 2^-4 near magnitude 16), so ~0.0625 nats is one ulp. A delta below
        # one ulp is not a difference anyone can act on.
        ULP = 0.0625
        print(f"\n  noise floor (same-arm repeat) = {a.floor}   observed = {round(mx, 5)}")
        if a.floor == 0:
            print(f"  floor is exactly 0 (deterministic engine), so the yardstick is the logprob")
            print(f"  reporting resolution, ~{ULP} nats (one bf16 ulp at this magnitude).")
        thresh = max(a.floor * 1.5, ULP)
        if mx == 0:
            print("  => BITWISE IDENTICAL at every context. bf16 KV changes literally nothing in the")
            print("     output distribution here. It buys no precision. Roll back to fp8.")
        elif mx <= thresh:
            print("  => Divergence is BELOW THE REPORTING RESOLUTION. fp8 KV and bf16 KV are")
            print("     numerically indistinguishable on this workload -- bf16 has no precision to")
            print("     buy back. Roll back to fp8. This is a real finding, not a null result.")
        elif mx <= thresh * 8:
            print("  => Small but resolvable. Weigh against ~2.2% decode and an out-of-tree kernel")
            print("     patch that must be re-applied on every image rebuild.")
        else:
            print("  => MATERIAL divergence, well above resolution. fp8 KV IS altering the")
            print("     distribution here; the needle tie only meant that task was too easy.")
        return

    caps = []
    for L in [int(x) for x in a.lengths.split(",")]:
        c = capture(a.model, L, a.tokens, a.think)
        caps.append(c)
        print(f"  {a.label} ctx={c['prompt_tokens']:>7} steps={c['n_steps']}", flush=True)
    doc = {"label": a.label, "captures": caps, "think": bool(a.think)}
    if a.json_out:
        json.dump(doc, open(a.json_out, "w"))
        print(f"  wrote {a.json_out}")


if __name__ == "__main__":
    main()
