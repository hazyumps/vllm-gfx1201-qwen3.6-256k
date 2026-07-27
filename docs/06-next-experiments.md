# What to test next

The open questions, in the order we'd actually run them, with the reason each is worth the box time
and what would count as an answer. Written so a future session (ours or yours) can pick up without
re-deriving anything.

Two standing rules from this campaign apply to every item below:

- **A control separated in time is not a control.** Interleave arms in one session; don't compare
  today's experiment to last week's baseline.
- **Verify the arm before scoring it.** A bind-mount that silently failed to apply produces a
  perfect-looking null result. Check the marker inside the container, every boot.

---

## 1. Boot-to-boot spread on `attn_stages=1` — the only thing owed on the headline result

**Status:** n = 2 boots. 175k reads 63.1 and 59.0 t/s — a **6.5 % spread** at the rung we care most
about, while 13-token and 58k rungs repeat within 0.5 %.

**Why it matters:** the effect (+56–66 %) is far outside the spread, so it isn't in doubt. But we
publish a range rather than a number, and we don't know whether the drift is the *kernel*, the
*engine*, or this stack's known fp8 launch-to-launch variability (doc 03) showing up at long
context only.

**The experiment:** the interleaved sequence that was started and abandoned —
`golden → stages1 → golden → stages1`, ≥4 boots per arm, same session, each boot gated and
arm-verified, two tokclock passes each. That yields both a same-session control *and* a spread for
both arms from one run.

**Answer looks like:** stages=1's 175k spread is either within golden's own spread (→ it's the
stack, not the patch) or wider (→ the patch introduces variance and that's a real cost).

---

## 2. Is `attn_stages=1` optimal, or just better than 2?

We tested 2 (stock) and 1. We never asked whether the *tile* is the right size.

LDS per workgroup is `TILE_SIZE × head_size × kv_bytes × num_stages`. We halved the last term.
`TILE_SIZE` (64) is the other lever, and it's multiplicative on the same budget: 32 would give
8 192 B and **8 workgroups/CU**.

**Why it might not help:** smaller tiles mean more tile iterations and more per-tile overhead, and
occupancy has diminishing returns once memory latency is covered. There is a knee somewhere.

**The experiment:** sweep `TILE_SIZE ∈ {32, 64, 128}` × `attn_stages ∈ {1, 2}` at 175k, skipping
combinations that exceed 64 KiB. Cheap — same bind-mount mechanism, one boot each.

**Watch for:** `TILE_SIZE` must stay divisible by `block_size` (the kernel asserts this), and the
engine picks a 1 600-token attention block at this window — don't fight that assert, work around it.

---

## 3. The tool-call miss at 180k — stop scoring pass/fail, score the margin

**Status:** one persistent miss, `fetch_deployment_log` at ~180k, present identically on stock and
on stages=1. Not caused by the kernel patch. It carried `minmargin = 0.375` — **the lowest margin
in a 575-step run** whose median was 14.1.

A verb A/B refuted the "welded verb" hypothesis as a deterministic cause (0/8 vs 0/8). That
reframes it: this isn't a bug that fires, it's a **near-tie the model resolves badly** at that
context length.

**The experiment:** re-run *that single rung* 20–30 times and record the **margin distribution**,
not the pass/fail. If margins cluster just above and just below the decision boundary, it's a
genuine confidence collapse at long context and the fix is prompt/tool-schema disambiguation, not a
kernel or dtype change. If margins are bimodal, something is switching.

**Why this ordering:** we have been treating a low-confidence decision as if it were a defect. The
distribution tells you which it is; a pass/fail count never will.

---

## 4. The rare unparseable tool-call envelope

**Status:** ~3 occurrences in ~60 attempts, **only** in runs that traverse multiple context lengths
(48/48 clean in isolated repeats). Arguments were always extracted correctly — only the call
envelope broke. Root cause not established.

The "only in multi-length runs" signature points at state carried *between* requests, which on this
config means **prefix caching**.

**The experiment:** the same multi-length sweep with `--no-enable-prefix-caching`. If it goes away,
the cost of the fix is known and quantifiable (cold TTFT at 175k goes from ~3 s back to ~51–88 s,
which is a real price — this is a trade, not a free win).

---

## 5. bf16 KV, revisited on the one axis it actually won

The precision question is **settled** — bf16 buys nothing measurable (doc 03). But it won
**launch-to-launch reproducibility**: 0.1 t/s across five launches, versus fp8 drifting materially.

Three reasons that finding is not actionable yet:

1. It was measured with the **pre-`tokclock` instrument**, so the absolute numbers are void. The
   *spread* comparison survives better (consistent bias applies to both arms) but was never
   re-measured with the corrected instrument.
2. bf16 was **never tested on tool calling** — that channel is *not* saturated (6 steps under 1 nat
   in 575, min 0.375), so bf16 could in principle change a tool call there. Untested, not clean.
3. bf16 has **never been booted at 256k.** Its arena is roughly half (~349k vs 679 524 tokens);
   one 256k request still fits but concurrency drops ~2.59x → ~1.3x.

**The experiment worth running:** does `attn_stages=1` on fp8 *also* deliver bf16's steadiness? If
occupancy was buying the reproducibility as well as the speed, the whole bf16 question closes for
good. This falls out of experiment 1 for free — just look at the spread, not only the mean.

---

## 6. Raise the ceiling instead of chasing it

~71 t/s at 13 tokens is a hard wall: weight streaming plus MTP acceptance (~3.2–3.4 tok/step). No
attention-kernel change can beat the short-prompt rate at long context, so **stop tuning attention
for throughput** — stages=1 already sits within 11 % of the wall.

The two levers that move the wall itself:

- **MTP acceptance rate.** At 3.37 accepted/step we are getting good value, but acceptance is the
  direct multiplier on decode. Worth testing `num_speculative_tokens` 2 / 4 / 5 — more drafted
  tokens is not monotonically better, since rejected drafts are wasted work.
- **Weight bandwidth.** Fixed by hardware here, but it is the reason the wall exists; worth knowing
  so nobody spends a week on the kernel expecting 90 t/s. **90 t/s is not reachable on this box.**

---

## 7. Unmeasured rungs

- **243 767 tokens on the stages=1 kernel.** The stock config was measured there (32.4 t/s); the
  patched one never was. Given the curve is nearly flat to 175k, this is the single most interesting
  missing datapoint — if it holds near 59–63, the flat-curve claim extends to the full window.
- Anything above 175k on the patched kernel, generally. The published table stops there.

---

## Ground rules that made these results trustworthy

Keep them if you continue this work:

- **≥4 confirmations before claiming a cause; ≥5 consecutive clean launches before claiming stability.**
- **Never derive a token rate from anything but a server-reported token count** (doc 02 explains
  the 23× error this prevents).
- **A log line is a claim, not a measurement.** Read config back from the container, not the launcher.
- **Check a metric's dynamic range before trusting it** — run a negative control that should fail,
  and confirm it does. Several hours were lost here to instruments that only ever returned "pass".
- **Bracket the GPU fault counter around every measured boot.** It *freezes* after a storm, so
  compare counts before/after; never test for presence.
