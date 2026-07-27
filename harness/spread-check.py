#!/usr/bin/env python3
"""spread-check.py -- the NON-HEURISTIC coherence test.

`coherence-gate.py` judges the generated *text* (degeneracy, garbage heuristics). That catches the
"!" flood, but it is still a heuristic on an output string. This checks the thing that actually
defines the failure: a BAD engine emits an EXACT uniform distribution over the vocabulary, so every
prompt logprob equals -ln(vocab_size) = -12.4225 for vocab 248320 and the spread is exactly 0.

Two independent assertions, either of which failing means BAD:
  1. spread (stdev) of prompt logprobs is ~0  -> constant logits -> dead residual stream
  2. the mean sits at -ln(vocab_size)          -> specifically the uniform distribution
A healthy engine has a wide spread and a mean nowhere near -12.4225.

Exit 0 = PASS, 1 = measured-BAD, 2 = COULD NOT MEASURE.

The 1-vs-2 distinction is load-bearing. This runs as a blocking gate in `ensure-serving.sh`, so an
API-shape mismatch that fails closed would tear down a perfectly healthy engine and leave :8000
empty -- strictly worse than not checking at all. Only a *measured* uniform distribution is a
failure; anything this script could not read reports UNKNOWN and does not veto.
"""
import os
import json, math, sys, urllib.request

# Override for a remote engine: VLLM_BASE=http://host:8000
# NOTE: use 127.0.0.1, not localhost -- under podman pasta, localhost resolves to IPv6
# and is refused, which looks exactly like "the server never came up".
BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:8000")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.6-27b"
VOCAB = 248320
UNIFORM = -math.log(VOCAB)

def post(path, payload, timeout=300):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

try:
    PROMPT = "The capital of France is Paris, and the capital of Germany is Berlin."
    vals, how = [], None
    # vLLM exposes prompt-token logprobs two ways depending on build; try the native field first,
    # then the OpenAI echo form. Whichever yields numbers wins.
    for payload, how_ in (
        ({"model": MODEL, "prompt": PROMPT, "max_tokens": 1, "temperature": 0,
          "prompt_logprobs": 0}, "prompt_logprobs"),
        ({"model": MODEL, "prompt": PROMPT, "max_tokens": 1, "temperature": 0,
          "echo": True, "logprobs": 1}, "echo+logprobs"),
    ):
        try:
            d = post("/v1/completions", payload)
        except Exception:
            continue
        ch = (d.get("choices") or [{}])[0]
        pl = ch.get("prompt_logprobs")
        if isinstance(pl, list):
            for ent in pl:
                if isinstance(ent, dict):
                    for v in ent.values():
                        lp = v.get("logprob") if isinstance(v, dict) else v
                        if isinstance(lp, (int, float)):
                            vals.append(lp)
        if not vals:
            tl = ((ch.get("logprobs") or {}).get("token_logprobs")) or []
            vals = [v for v in tl if isinstance(v, (int, float))]
        if vals:
            how = how_
            break
    if len(vals) < 4:
        print(f"SPREAD: UNKNOWN -- could not read prompt logprobs "
              f"(got {len(vals)}); NOT treating as a failure")
        sys.exit(2)
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    sd = math.sqrt(var)
    near_uniform = sum(1 for v in vals if abs(v - UNIFORM) < 1e-3)
    ok = sd > 0.05 and near_uniform < len(vals) * 0.5
    print(f"SPREAD: {'PASS' if ok else 'FAIL'} -- via={how} n={len(vals)} mean={mean:.4f} "
          f"sd={sd:.4f} uniform_ref={UNIFORM:.4f} at_uniform={near_uniform}/{len(vals)}")
    sys.exit(0 if ok else 1)
except Exception as e:
    print(f"SPREAD: UNKNOWN -- {type(e).__name__}: {str(e)[:200]}; NOT treating as a failure")
    sys.exit(2)
