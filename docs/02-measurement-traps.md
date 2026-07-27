# Six ways we measured this box wrong

Most of this campaign was not spent fixing the engine. It was spent discovering that the
**instrument was lying**, over and over, in ways that each produced a coherent, plausible,
completely false story about the hardware.

None of these traps are AMD-specific. If you benchmark any speculative-decoding, long-context vLLM
deployment, you can hit all six.

**The rule that survived:** never derive a token rate from anything but a **server-reported token
count** (`usage.completion_tokens`, or `/metrics`). Every proxy has been wrong at least once.

---

## 1. Chunk-counting under speculative decoding

vLLM emits **one SSE chunk per engine step**, and with MTP that chunk carries every token the step
accepted — about 3.2 here. Counting chunks therefore undercounts by exactly the acceptance factor.

**The perverse part: the better speculative decoding works, the slower the box looks.** Measured
98 chunks for 300 real tokens — a 3.1× understatement that scales with how well MTP is doing.

> Fix: always send `stream_options: {"include_usage": true}` and read `usage`.

## 2. Dividing by whole-request wall clock

The obvious formula — `completion_tokens / elapsed` — uses *real* token counts, so it feels safe.
It isn't: it charges **prefill** to the decode rate. At 58k context a 24–75 s prefill gets divided
into ~128 decode tokens.

**Error: 23× at 58k — and it grows with context**, which manufactures a textbook-looking
"long-context decode collapse" curve. We chased that phantom for days. Every number that tool ever
printed is void.

> Fix: measure **TTFT and decode separately**. `harness/tokclock.py` does, and refuses to print a
> rate at all if `usage` is missing.

## 3. A coherence tool used as a speed tool

A script that reads 0.2 t/s at 140k on a perfectly healthy engine isn't broken — it was written to
check *whether output is coherent*, and it was being read as a benchmark. Know what each tool is for.

## 4. Template-less prompts at long context

`/v1/completions` applies **no chat template**. Past ~130k the model receives a giant raw document
with no instruction framing, and immediately emits `<|im_end|>`: `completion_tokens=1`,
`finish_reason=stop`.

That is indistinguishable from a catastrophic engine failure at long context. It is not one.

> Fix: measure long context through **`/v1/chat/completions`**.

## 5. Output-budget truncation scored as a wrong answer

A thinking model can burn its entire `max_tokens` inside the reasoning block and return an **empty**
answer with `finish_reason=length`. A naive scorer marks that identically to a wrong answer.

**Worse, it is not monotonic in context** — we saw 150k "fail" while 180k passed, so you cannot even
spot it as a trend. It looks like noise, or like a mysterious mid-context cliff.

> Fix: always check `finish_reason`. Treat truncated rows as **VOID and excluded**, never as a miss.
> `harness/needle-hard2.py` does this, and disables thinking for retrieval tests.

## 6. vLLM's `-9999` logprob sentinel

`top_logprobs` is **padded with `-9999.0`** when a step has fewer real candidates than requested.
Any margin, divergence, or spread statistic that includes those pad values silently becomes garbage
(a "max divergence" of `9999.0`, or a mean of `-3.9e37`).

This drove a quality gate to the **wrong verdict** before it was caught.

> Fix: filter candidates to `> -9000.0` before computing anything.

---

## The meta-lesson: check a metric's dynamic range before you trust it

Three separate metrics in this campaign **ceilinged out** — they read 100 % (or 0.0) for both arms of
an A/B, and that was mistaken for "the arms are identical" when it actually meant *the instrument
cannot see a difference at all*.

Top-1 agreement between two KV dtypes was 100 % at every context length. That sounds like a strong
result. It is not a result: on this workload top-1 agreement is **saturated**, and would have read
100 % even if a real difference existed further down the distribution. Only rank-2..5 divergence had
any dynamic range.

`harness/lpspread.py` exists solely to answer "does this metric have room to move?" **before** an
A/B is run on it.

## Corollaries earned the hard way

- **A log line is a claim, not a measurement.** Read state back from the system — `podman inspect`,
  `/metrics`, the container's own config. A wrapper script that strips an env var will cheerfully
  report success while serving something else entirely. That cost us a full test run.
- **Always verify a positive control before scoring a run.** Instruments failed to arm six times.
  If your test can't detect a known-bad case, a clean sweep means nothing.
- **Interleave A/B arms, never block them.** A control separated in *time* is not a control —
  engine state drifts.
- **Set a confirmation bar and hold it.** Ours: **≥4 confirmations** before claiming a cause,
  **≥5 consecutive clean launches** before claiming stability. Two observations is a hypothesis.
  We killed one very compelling hypothesis (see doc 03) that had 3 supporting observations and
  failed a proper interleaved A/B 0/8 vs 0/8.
