#!/usr/bin/env python3
"""toolcall-ab.py -- does KV dtype change TOOL-CALLING behaviour at long context?

WHY THIS EXISTS (the gap Phase 16 left open)
  Phase 16 proved fp8 KV == bf16 KV on retrieval: 20/20 both arms, top-1 identical at all 192 greedy
  steps, divergence flat in context. But that proof leans on a property of THAT workload -- every
  greedy step was decided by 8.4-17.1 nats (~/lpspread.py), so a 0.25-nat tail shift provably cannot
  flip anything. Tool calling need not be saturated:
    * TOOL SELECTION is a choice among semantically adjacent options. If two tools sit 0.5 nats
      apart, a 0.25-nat shift is a coin-flip, not a rounding error.
    * TOOL ARGUMENTS are verbatim copies of identifiers planted deep in the context -- precisely the
      long-range copy fidelity KV quantisation is theorised to damage.
  Neither is represented in the retrieval evidence. So the Phase 16 verdict is PROVEN for retrieval
  and merely ASSUMED for tool calls. This closes that.

DESIGN
  Six confusable tools sharing prefixes and semantic space, so picking one is a real decision.
  Four planted DEPLOYMENT RECORDs at spread depths, each shadowed by a near-miss DECOY record whose
  token is a digit-transposition of the real one -- so a fuzzy retrieval lands on a WRONG token that
  still parses, rather than on nothing. Confusions are counted separately from misses, same as
  needle-hard2.

  All four tasks in a rung share the same document prefix and differ only in the trailing question,
  so --enable-prefix-caching makes tasks 2-4 nearly free after task 1. That is why this is cheap
  enough to run at 180k.

THE GATING MEASUREMENT (why this runs on fp8 alone first)
  Alongside correctness it reports the MARGIN distribution (top1-top2 logprob) over every generated
  token. If the minimum margin across a tool call is still >>1 nat, tool calling is saturated exactly
  like retrieval was, the Phase 16 argument transfers, and booting bf16 again would buy nothing --
  question answered without touching the box's state. Only a tight-margin result justifies the A/B.

TRAPS THIS HARNESS IS BUILT TO AVOID (each has burned this campaign at least once)
  * finish_reason=length with the budget burned inside `reasoning` scores identically to total
    failure -> thinking is disabled and truncated rows are VOIDed, never counted as misses.
  * A metric can be ceilinged; check dynamic range BEFORE trusting it -> margins are reported
    whether or not the arms differ.
  * An instrument that never armed -> the 20k rung is a mandatory positive control.
"""
import argparse, importlib.util, json, os, re, sys, urllib.request

# Override for a remote engine: VLLM_BASE=http://host:8000
# NOTE: use 127.0.0.1, not localhost -- under podman pasta, localhost resolves to IPv6
# and is refused, which looks exactly like "the server never came up".
BASE = os.environ.get("VLLM_BASE", "http://127.0.0.1:8000")

# Six tools. Deliberately confusable: three share the get_deployment_*/get_*_status space, and every
# one of them plausibly accepts a deployment token, so the choice cannot be made from the schema
# alone -- it has to come from the wording of the request.
TOOLS = [
    {"type": "function", "function": {
        "name": "get_deployment_log",
        "description": "Retrieve the deployment log for a deployment token.",
        "parameters": {"type": "object", "properties": {
            "deployment_token": {"type": "string", "description": "The deployment token."}},
            "required": ["deployment_token"]}}},
    {"type": "function", "function": {
        "name": "get_deployment_status",
        "description": "Retrieve the current deployment status for a deployment token.",
        "parameters": {"type": "object", "properties": {
            "deployment_token": {"type": "string", "description": "The deployment token."}},
            "required": ["deployment_token"]}}},
    {"type": "function", "function": {
        "name": "get_build_status",
        "description": "Retrieve the build status for a deployment token.",
        "parameters": {"type": "object", "properties": {
            "deployment_token": {"type": "string", "description": "The deployment token."}},
            "required": ["deployment_token"]}}},
    {"type": "function", "function": {
        "name": "get_service_health",
        "description": "Retrieve the live health of the service behind a deployment token.",
        "parameters": {"type": "object", "properties": {
            "deployment_token": {"type": "string", "description": "The deployment token."}},
            "required": ["deployment_token"]}}},
    {"type": "function", "function": {
        "name": "get_config_value",
        "description": "Read a configuration value for a deployment token.",
        "parameters": {"type": "object", "properties": {
            "deployment_token": {"type": "string", "description": "The deployment token."},
            "key": {"type": "string", "description": "Configuration key."}},
            "required": ["deployment_token", "key"]}}},
    {"type": "function", "function": {
        "name": "rollback_deployment",
        "description": "Roll a deployment token back to a specific revision.",
        "parameters": {"type": "object", "properties": {
            "deployment_token": {"type": "string", "description": "The deployment token."},
            "revision": {"type": "string", "description": "Target revision identifier."}},
            "required": ["deployment_token", "revision"]}}},
]

# (service, deployment_token, revision) -- the ground truth, planted at spread depths.
SERVICES = [
    ("orion-gateway",  "DPL-7Q41-KX83", "r-20714"),
    ("vela-indexer",   "DPL-3M92-RT56", "r-18330"),
    ("lyra-scheduler", "DPL-8B17-QW04", "r-24905"),
    ("cygnus-relay",   "DPL-5T60-HN29", "r-21148"),
]
# Near-miss shadows: same shape, digit transpositions, service names that are prefixes of the real
# ones. A degraded retrieval has somewhere WRONG to land that still looks like a valid token.
DECOYS = [
    ("orion-gateway-canary",  "DPL-7Q14-KX38", "r-20741"),
    ("vela-indexer-staging",  "DPL-3M29-RT65", "r-18303"),
    ("lyra-scheduler-beta",   "DPL-8B71-QW40", "r-24950"),
    ("cygnus-relay-edge",     "DPL-5T06-HN92", "r-21184"),
    ("orion-gateway-shadow",  "DPL-7041-KX83", "r-20174"),
    ("vela-indexer-replica",  "DPL-3M92-RT65", "r-18033"),
    ("lyra-scheduler-warm",   "DPL-8B17-QW40", "r-24095"),
    ("cygnus-relay-standby",  "DPL-5T60-HN92", "r-21418"),
]
DECOY_TOKENS = {t for _, t, _ in DECOYS}
DECOY_REVS = {r for _, _, r in DECOYS}

# Each task pins one tool and one deep-context copy. The wording is what disambiguates the tool, so
# the model must actually read the request rather than defaulting to the most common tool.
TASKS = [
    {"id": "log",      "tool": "get_deployment_log",
     "ask": "Fetch the deployment LOG for the service orion-gateway.",
     "args": {"deployment_token": "DPL-7Q41-KX83"}},
    {"id": "build",    "tool": "get_build_status",
     "ask": "Report the BUILD status for the service vela-indexer.",
     "args": {"deployment_token": "DPL-3M92-RT56"}},
    {"id": "health",   "tool": "get_service_health",
     "ask": "Report the live service HEALTH for the service lyra-scheduler.",
     "args": {"deployment_token": "DPL-8B17-QW04"}},
    {"id": "rollback", "tool": "rollback_deployment",
     "ask": "Roll the service cygnus-relay back to the revision recorded for it in the archive.",
     "args": {"deployment_token": "DPL-5T60-HN29", "revision": "r-21148"}},
]

SUFFIX = (" Call exactly one tool. Take the deployment token (and revision, if the tool needs one) "
          "from the DEPLOYMENT RECORD in the archive above for that exact service name -- copy it "
          "character for character, and do not use a record belonging to a similarly named service.")


def post(path, payload, timeout=2400):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def load_needle():
    """Reuse needle-hard.py's filler so the context is the same shape as every other phase."""
    p = os.path.expanduser("~/needle-hard.py")
    spec = importlib.util.spec_from_file_location("needle_hard", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def record(name, token, rev):
    return (f"DEPLOYMENT RECORD: service {name} is pinned to deployment token {token} at revision "
            f"{rev}. Registered by the release controller for the current window.")


def build(nlines):
    nh = load_needle()
    lines = [nh.filler(i) for i in range(1, nlines + 1)]
    placements = []
    for k, (n, t, r) in enumerate(SERVICES):
        placements.append((0.10 + 0.22 * k, record(n, t, r)))
    for k, (n, t, r) in enumerate(DECOYS):
        placements.append((0.05 + 0.113 * k, record(n, t, r)))
    for depth, text in sorted(placements, key=lambda p: -p[0]):
        at = max(0, min(len(lines), int(len(lines) * depth)))
        lines.insert(at, text)
    return "Release archive follows.\n\n" + "\n".join(lines)


def calibrate(model, target):
    nlines = max(8, int(target / 34))
    doc = build(nlines)
    c = post("/tokenize", {"model": model, "prompt": doc}, 300)["count"]
    for _ in range(6):
        if abs(c - target) <= max(200, target * 0.005):
            break
        nlines = max(8, int(nlines * target / c))
        doc = build(nlines)
        c = post("/tokenize", {"model": model, "prompt": doc}, 300)["count"]
    return doc, c


def margins(ch):
    """top1-top2 logprob per generated step. This is the dynamic-range check: if the minimum is
    large, tool calling is saturated exactly like retrieval was and KV dtype cannot matter."""
    lp = (ch.get("logprobs") or {}).get("content") or []
    out = []
    for e in lp:
        # vLLM pads top_logprobs with a -9999 sentinel when a step has fewer real candidates than
        # requested. Left in, it turns those steps into margin=+9999 and poisons every statistic
        # it lands in. Only steps with two GENUINE candidates are a decision at all.
        tl = [d for d in (e.get("top_logprobs") or [])
              if d.get("logprob") is not None and d.get("logprob") > -9000.0]
        if len(tl) > 1:
            out.append(tl[0]["logprob"] - tl[1]["logprob"])
    return out


def extract(ch):
    """Return (tool_name, args_dict, parse_ok). Falls back to scraping raw content when the
    server-side parser did not fire, so a parser miss is not silently scored as a wrong tool."""
    msg = ch.get("message") or {}
    tc = msg.get("tool_calls") or []
    if tc:
        fn = (tc[0] or {}).get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except Exception:
            args = {}
        return fn.get("name"), args, True
    raw = (msg.get("content") or "") + " " + (msg.get("reasoning") or "")
    m = re.search(r"([a-z_]+)\s*\(", raw)
    name = m.group(1) if m else None
    args = {k: v for k, v in re.findall(r'"?(\w+)"?\s*[:=]\s*"([^"]+)"', raw)}
    return name, args, False


def run(model, length, gen, label):
    doc, ptok = calibrate(model, length)
    rows, allm = [], []
    for t in TASKS:
        body = {"model": model,
                "messages": [{"role": "user", "content": doc + "\n\n" + t["ask"] + SUFFIX}],
                "tools": TOOLS, "tool_choice": "auto",
                "max_tokens": gen, "temperature": 0, "seed": 7,
                "logprobs": True, "top_logprobs": 5,
                "chat_template_kwargs": {"enable_thinking": False}}
        r = post("/v1/chat/completions", body)
        ch = r["choices"][0]
        fin = ch.get("finish_reason")
        name, args, parsed = extract(ch)
        mg = margins(ch)
        allm += mg
        tool_ok = (name == t["tool"])
        want = t["args"]
        arg_ok = all(str(args.get(k, "")).strip() == v for k, v in want.items())
        conf = any(str(v).strip() in DECOY_TOKENS or str(v).strip() in DECOY_REVS
                   for v in args.values())
        # A run that ran out of budget tells us about max_tokens, not about the KV cache.
        void = (fin == "length" and not tool_ok)
        rows.append({"task": t["id"], "length": length, "prompt_tokens": ptok,
                     "finish": fin, "void": void, "parsed": parsed,
                     "tool": name, "tool_ok": tool_ok, "args": args, "arg_ok": arg_ok,
                     "confused": conf, "min_margin": round(min(mg), 4) if mg else None,
                     "n_steps": len(mg)})
        st = "VOID" if void else ("ok" if tool_ok and arg_ok else "MISS")
        print(f"   {label} ctx={ptok:>7} {t['id']:>9}  tool={'Y' if tool_ok else 'n'} "
              f"arg={'Y' if arg_ok else 'n'} conf={'Y' if conf else '-'} parse={'Y' if parsed else 'n'} "
              f"minmargin={rows[-1]['min_margin']} {st}", flush=True)
        if not tool_ok:
            print(f"        got tool={name!r} args={args}", flush=True)
        elif not arg_ok:
            print(f"        got args={args}  want={want}", flush=True)
    return rows, allm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--lengths", default="20000,150000,180000")
    ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--label", default="")
    ap.add_argument("--json-out")
    a = ap.parse_args()

    print(f"toolcall-ab {a.label}: 6 confusable tools, 4 planted records + 8 near-miss decoys, "
          f"thinking=OFF, gen={a.gen}", flush=True)
    rows, allm = [], []
    for L in [int(x) for x in a.lengths.split(",")]:
        rr, mm = run(a.model, L, a.gen, a.label)
        rows += rr
        allm += mm
        # Positive control: if 20k cannot do this, the harness is wrong and no deep rung means
        # anything. Stop rather than publish a number built on a broken instrument.
        if L == min(int(x) for x in a.lengths.split(",")):
            good = [r for r in rr if not r["void"]]
            if not good or not all(r["tool_ok"] and r["arg_ok"] for r in good):
                print("\n!! POSITIVE CONTROL FAILED at the shallowest rung. The harness or the "
                      "prompt is wrong -- NO verdict may be read from the deeper rungs.", flush=True)
                break

    ok = [r for r in rows if not r["void"]]
    nt = sum(1 for r in ok if r["tool_ok"])
    na = sum(1 for r in ok if r["arg_ok"])
    nc = sum(1 for r in ok if r["confused"])
    npar = sum(1 for r in ok if r["parsed"])
    nv = sum(1 for r in rows if r["void"])
    print(f"\nTOOLCALL {a.label}: tool {nt}/{len(ok)}, args {na}/{len(ok)}, "
          f"confusions {nc}, parser-fired {npar}/{len(ok)}, {nv} VOID")

    if allm:
        allm.sort()
        mn = allm[0]
        med = allm[len(allm) // 2]
        tight = sum(1 for m in allm if m < 1.0)
        print(f"MARGINS over {len(allm)} generated steps: min={mn:.4f} median={med:.4f} "
              f"max={allm[-1]:.4f}; steps under 1 nat = {tight}")
        # The gate. bf16's measured effect on the distribution tail was ~0.25 nats.
        if mn > 2.0:
            print("  => SATURATED. Every tool-call step is decided by >2 nats, so the ~0.25-nat")
            print("     tail shift bf16 produces cannot flip any of them. The Phase 16 verdict")
            print("     TRANSFERS to tool calling; no bf16 boot is warranted.")
        else:
            print(f"  => NOT saturated: {tight} step(s) under 1 nat, min {mn:.4f}. This channel has")
            print("     resolution, so bf16 COULD change a tool call here. An A/B is warranted.")

    if a.json_out:
        json.dump({"label": a.label, "rows": rows, "margins": allm}, open(a.json_out, "w"))
        print(f"wrote {a.json_out}")


if __name__ == "__main__":
    main()
