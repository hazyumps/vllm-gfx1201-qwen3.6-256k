#!/usr/bin/env python3
"""toolcall-probe.py -- WHAT was the tight step deciding?

toolcall-ab.py found exactly one generated step (of 526) with a top1-top2 margin under 1 nat, at
150k, in the one task whose tool call failed to parse. That number alone cannot justify a bf16 boot,
because a tight margin is only decision-relevant if the step is choosing a TOOL NAME or an
IDENTIFIER character. A coin-flip between two whitespace/JSON-punctuation tokens changes nothing no
matter which way it lands.

This re-runs a single task and dumps the lowest-margin steps with their token and full top-5, so the
tight step can be read directly instead of inferred. The engine was shown bitwise deterministic on
this workload (Phase 16 noise floor = exactly 0.0), so a re-run reproduces the original capture.

Also filters vLLM's -9999 sentinel, which appears as top2 when a step has only one real candidate
and otherwise inflates any margin statistic it lands in.
"""
import argparse, importlib.util, json, os, sys

SENTINEL = -9000.0


def load_ab():
    p = os.path.expanduser("~/toolcall-ab.py")
    spec = importlib.util.spec_from_file_location("toolcall_ab", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--length", type=int, default=150000)
    ap.add_argument("--task", default="log")
    ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--show", type=int, default=8)
    a = ap.parse_args()

    ab = load_ab()
    t = next(x for x in ab.TASKS if x["id"] == a.task)
    doc, ptok = ab.calibrate(a.model, a.length)
    body = {"model": a.model,
            "messages": [{"role": "user", "content": doc + "\n\n" + t["ask"] + ab.SUFFIX}],
            "tools": ab.TOOLS, "tool_choice": "auto",
            "max_tokens": a.gen, "temperature": 0, "seed": 7,
            "logprobs": True, "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = ab.post("/v1/chat/completions", body)
    ch = r["choices"][0]
    msg = ch.get("message") or {}
    print(f"ctx={ptok} task={a.task} finish={ch.get('finish_reason')} "
          f"tool_calls={bool(msg.get('tool_calls'))}")
    print("--- raw content (what the parser was handed) ---")
    print((msg.get("content") or "")[:1200])
    print("--- end raw ---")

    lp = (ch.get("logprobs") or {}).get("content") or []
    steps = []
    for i, e in enumerate(lp):
        tl = e.get("top_logprobs") or []
        cand = [(d.get("token"), d.get("logprob")) for d in tl
                if d.get("logprob") is not None and d.get("logprob") > SENTINEL]
        if len(cand) > 1:
            steps.append((cand[0][1] - cand[1][1], i, e.get("token"), cand))

    real = [s[0] for s in steps]
    if real:
        real_sorted = sorted(real)
        print(f"\n{len(real)} steps with >1 real candidate (sentinel-filtered). "
              f"min={real_sorted[0]:.4f} median={real_sorted[len(real_sorted)//2]:.4f} "
              f"max={real_sorted[-1]:.4f}")
        print(f"steps under 1 nat: {sum(1 for m in real if m < 1.0)}; "
              f"under 2 nats: {sum(1 for m in real if m < 2.0)}")

    print(f"\n--- {a.show} tightest steps (this is the decision-relevance check) ---")
    for margin, i, tok, cand in sorted(steps)[:a.show]:
        alts = "  ".join(f"{t!r}={lpv:.3f}" for t, lpv in cand)
        print(f"  step{i:>4} margin={margin:.4f} chose={tok!r}")
        print(f"          {alts}")


if __name__ == "__main__":
    main()
