#!/usr/bin/env python3
"""needle-hard2.py -- needle-hard.py with the truncation artifact closed.

WHY v2 EXISTS
  v1's 150k rung scored 0/5 with finish_reason=length, completion_tokens=2048 and an EMPTY answer:
  the model spent its whole output budget inside `reasoning` and never reached the answer line. That
  is an output-budget artifact, not KV precision loss -- and it scored identically to a real failure.
  Silently scoring it 0/5 would be the fifth time in this campaign that an instrument failed to arm
  and reported a confident wrong number.

TWO CHANGES, both aimed at making the arms comparable rather than at making scores look better:

  1. VOID, not zero. A row that ends with finish_reason == "length" without producing all five
     answers is marked VOID and EXCLUDED from totals. A truncation must never be counted as a miss.
     If the arms truncate at different rates that is itself reported, not hidden.

  2. --no-think (default ON). Thinking is disabled via chat_template_kwargs.enable_thinking=false.
     This is not just a budget dodge: chain-of-thought lets the model re-derive an answer it only
     half-remembers, which MASKS exactly the KV degradation this test is trying to detect. Direct
     retrieval reads the cache. It also removes reasoning-length variance, which is the single
     largest confound between two arms of a paired comparison, and cuts run time ~3x.
     enable_thinking is silently ignored by templates that do not implement it, so the flag is
     VERIFIED at runtime: if reasoning still comes back non-empty, that is reported loudly.

Everything else -- the 5 targets, the 10 confusable distractors, exact-match scoring, the separate
CONFUSION count, and the mandatory 20k positive control -- is unchanged and imported from v1 so the
two versions cannot drift apart.
"""
import argparse, importlib.util, json, os, sys, time, urllib.request

# Override for a remote engine: VLLM_BASE=http://host:8000
# NOTE: use 127.0.0.1, not localhost -- under podman pasta, localhost resolves to IPv6
# and is refused, which looks exactly like "the server never came up".
BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:8000")

_p = os.path.expanduser("~/needle-hard.py")
_spec = importlib.util.spec_from_file_location("needle_hard", _p)
NH = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NH)
TARGETS, QUESTION, calibrate, score = NH.TARGETS, NH.QUESTION, NH.calibrate, NH.score


def post(path, payload, timeout=2400):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--lengths", default="20000,120000,150000,180000")
    ap.add_argument("--gen", type=int, default=1500)
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out")
    ap.add_argument("--think", action="store_true",
                    help="leave thinking ENABLED (default is disabled; see module docstring)")
    a = ap.parse_args()

    lengths = [int(x) for x in a.lengths.split(",")]
    print(f"needle-hard2 {a.label}: 5 targets + {len(NH.DISTRACTORS)} confusable distractors, "
          f"thinking={'on' if a.think else 'OFF'}, gen={a.gen}")
    print(f"{'ptok':>8} {'ctok':>5} {'rsn':>5} {'finish':>8} {'secs':>7}  score  conf  detail", flush=True)

    rows, control = [], None
    for L in lengths:
        try:
            doc, _ = calibrate(a.model, L)
        except Exception as e:
            print(f"{L:>8} CALIBRATE-ERROR {e!r:.70}", flush=True)
            rows.append({"target": L, "error": "calibrate " + repr(e)[:150]})
            continue
        body = {"model": a.model,
                "messages": [{"role": "user", "content": doc + "\n\n" + QUESTION}],
                "max_tokens": a.gen, "temperature": 0, "seed": 7}
        if not a.think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        try:
            r = post("/v1/chat/completions", body)
        except Exception as e:
            print(f"{L:>8} REQUEST-ERROR {e!r:.70}", flush=True)
            rows.append({"target": L, "error": repr(e)[:200]})
            continue
        el = time.time() - t0
        ch = r["choices"][0]
        msg = ch.get("message", {}) or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        u = r.get("usage", {})
        fin = ch.get("finish_reason")

        c1, x1, d1 = score(content)
        c2, x2, d2 = score(content + "\n" + reasoning)
        correct, confused, detail = (c1, x1, d1) if c1 >= c2 else (c2, x2, d2)

        # A truncated generation that never produced all five answers tells us about the output
        # budget, not about the KV cache. Void it rather than scoring it.
        void = (fin == "length" and correct < 5)
        row = {"target": L, "prompt_tokens": u.get("prompt_tokens"),
               "completion_tokens": u.get("completion_tokens"),
               "reasoning_chars": len(reasoning), "finish_reason": fin,
               "elapsed_s": round(el, 1), "correct": correct, "confused": confused,
               "detail": detail, "void": void, "answer": content[:300]}
        rows.append(row)
        tag = "VOID(truncated)" if void else f"{correct}/5   {confused}"
        print(f"{row['prompt_tokens']:>8} {row['completion_tokens']:>5} {len(reasoning):>5} "
              f"{str(fin):>8} {el:>7.1f}   {tag}  {' '.join(detail)}", flush=True)
        if not a.think and reasoning:
            print("   !! enable_thinking=False was IGNORED by the chat template -- reasoning is "
                  "still being emitted; arms are not budget-comparable", flush=True)
        if control is None and not void:
            control = (correct == 5)
        if a.json_out:
            json.dump({"rows": rows, "label": a.label, "think": bool(a.think)},
                      open(a.json_out, "w"), indent=2)

    ok = [r for r in rows if "error" not in r and not r.get("void")]
    voided = [r for r in rows if r.get("void")]
    tot = sum(r["correct"] for r in ok)
    conf = sum(r["confused"] for r in ok)
    print(f"\nNEEDLE-HARD2 {a.label}: {tot}/{5 * len(ok)} exact, {conf} confusions "
          f"({len(voided)} rungs VOID by truncation, excluded)")
    if voided:
        print(f"   voided rungs: {[r['target'] for r in voided]} -- raise --gen to score these")
    if control is False:
        print("!! POSITIVE CONTROL FAILED at the shallowest scored length -- KV precision cannot")
        print("   explain a miss there. Do NOT read a verdict from this run.")
    sys.exit(0)


if __name__ == "__main__":
    main()
