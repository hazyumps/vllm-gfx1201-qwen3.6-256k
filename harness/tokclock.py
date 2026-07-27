#!/usr/bin/env python3
"""tokclock.py -- measure DECODE only, by timing the token stream.

curve.py computed decode_tok_s = completion_tokens / whole_request_wall_clock. That is only decode
if the prefix cache fully hits on the warm pass. If it does not, a 60k-96k re-prefill (35-55s) gets
charged to decode and crushes the reported rate. This tool cannot make that mistake: it streams and
measures from the FIRST token to the LAST, so prefill lands in TTFT and is reported separately.
"""
import os
import argparse, json, time, urllib.request

# Override for a remote engine: VLLM_BASE=http://host:8000
# NOTE: use 127.0.0.1, not localhost -- under podman pasta, localhost resolves to IPv6
# and is refused, which looks exactly like "the server never came up".
BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:8000")

def ntok(model, text):
    req = urllib.request.Request(BASE + "/tokenize", data=json.dumps(
        {"model": model, "prompt": text}).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())["count"]

FILLER = ("Entry: the northern relay station logged routine sensor observations and the duty "
          "technician confirmed all equipment nominal with power draw inside the expected envelope. ")

def build(model, target):
    if target < 50:
        return "Count slowly from one to two hundred, one number per line."
    words = FILLER.split(); body = []
    while len(body) < int(target * 0.9):
        body.extend(words)
    doc = " ".join(body)
    for _ in range(5):
        c = ntok(model, doc)
        if abs(c - target) <= max(200, target * 0.01):
            break
        body = body[:max(16, int(len(body) * target / c))]
        doc = " ".join(body)
    return doc + "\n\nSummarise the log above, then count slowly from one to one hundred."

def run(model, prompt, gen, label):
    # include_usage is NOT optional here. With MTP-3 the server emits ONE SSE chunk per engine
    # step carrying ~3 tokens, so counting chunks undercounts the token rate by exactly the MTP
    # acceptance factor (measured: 3.06x). Only `usage.completion_tokens` is a token count.
    payload = {"model": model, "prompt": prompt, "max_tokens": gen, "temperature": 0,
               "seed": 7, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; last = None; n = 0; usage = None
    with urllib.request.urlopen(req, timeout=2400) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            ch = (j.get("choices") or [None])[0]
            if not ch:
                continue
            if ch.get("text"):
                now = time.time()
                if first is None:
                    first = now
                last = now
                n += 1
    if first is None or n < 2:
        print(f"  {label}: no tokens streamed"); return
    ttft = first - t0
    decode_s = last - first
    ctok = (usage or {}).get("completion_tokens")
    if not ctok:
        print(f"  {label}: no usage returned -- REFUSING to report a rate from chunk counts")
        return
    per_chunk = ctok / n
    # The first chunk's cost is TTFT, not decode, so subtract the tokens it carried.
    rate = (ctok - per_chunk) / decode_s if decode_s > 0 else 0
    whole = last - t0
    print(f"  {label:>16}  ttft={ttft:7.2f}s  decode={decode_s:6.2f}s  tok={ctok:4d} "
          f"({per_chunk:.2f}/step)  DECODE={rate:6.1f} t/s"
          f"   [chunk-count would say {(n-1)/decode_s:5.1f}; whole-request {ctok/whole:5.1f}]")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--lengths", default="0,8000,60000")
    ap.add_argument("--gen", type=int, default=200)
    a = ap.parse_args()
    print("tokclock: TTFT (prefill) and DECODE measured separately from the token stream")
    for L in [int(x) for x in a.lengths.split(",")]:
        p = build(a.model, L)
        real = ntok(a.model, p)
        # cold pass populates the prefix cache; warm pass is the one curve.py trusted
        run(a.model, p, a.gen, f"{real}tok cold")
        run(a.model, p, a.gen, f"{real}tok warm")

main()
