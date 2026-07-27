# bf16 KV cache on RDNA4: the LDS overflow, the one-line fix, and why it buys nothing

The original goal of this whole campaign was **bf16 KV cache** — more precision than fp8, for a
local long-context workhorse. We got it working. Then we measured it, and it turned out not to be
worth having. Both halves are written up here, because the fix is genuinely useful to anyone hitting
the same wall, and the verdict saves you from spending days chasing precision you already have.

## Part 1 — why bf16 KV fails on gfx1201

The AITER unified-attention Triton kernel allocates a shared-memory (LDS) tile per stage:

```
TILE_SIZE(64) × head_size(256) × bytes_per_elem × num_stages
```

RDNA4 has **65 536 bytes** of LDS. So:

| KV dtype | arithmetic | total | fits? |
|---|---|---|---|
| fp8 | 64 × 256 × 1 × 2 = 32 768, +~256 B | 33 024 | ✅ |
| bf16 | 64 × 256 × **2** × 2 = 65 536, +~256 B | **65 792** | ❌ over by **256 bytes** |

It fails by **256 bytes out of 65 536** — a 0.4 % overshoot. That is what makes it so maddening:
everything about the configuration looks correct.

**Note `head_size = 256`, not 128.** This model's `head_dim` is 256; the `linear_key_head_dim = 128`
belongs to the GatedDeltaNet layers and is a different quantity. Reading the wrong one makes the
arithmetic come out fitting comfortably, and then the failure makes no sense.

## Part 2 — the fix

Force `num_stages = 1` for bf16. Halves the tile, fits with room to spare.

**The critical placement detail:** the patch must be inserted **after both architecture branches**,
not inside one. On gfx1201, `IS_DEVICE_ARCH_GFX12` evaluates **`False`** — so a patch placed inside
the apparently-correct GFX12 branch never executes, and you get an identical crash while believing
you fixed it.

Apply it **without rebuilding your image**, by read-only bind-mount over the site-packages path:

```bash
-v /path/to/patched/unified_attention.py:/opt/venv/lib64/python3.12/site-packages/aiter/ops/triton/attention/unified_attention.py:ro
```

Never `podman commit` an experiment onto a known-good image tag. Bind-mount instead, so the golden
image stays byte-identical and rollback is instant.

Result: **5/5 stable launches**, bf16 KV serving correctly at long context.

## Part 3 — the verdict: it buys **zero** measurable precision

Paired A/B on the same image, KV dtype confirmed by container readback rather than log prose,
0 GPU faults on both arms.

**Retrieval** — 5 targets + 10 confusable distractors, at 20k/120k/150k/180k:

- fp8: **20/20 exact, 0 confusions**
- bf16: **20/20 exact, 0 confusions**

Identical.

**Logprob divergence** (the instrument with actual dynamic range):

| ctx | top-1 agree | top-5 set | rank2-5 mean abs Δlogprob |
|---|---|---|---|
| 20 000 | 100 % | 65.6 % | 0.2484 |
| 150 000 | 100 % | 78.1 % | 0.2318 |
| 180 000 | 100 % | 70.3 % | 0.2522 |

The noise floor was **measured at exactly 0.0** — two fp8 captures of the same prompt came back
bitwise identical — so this engine is deterministic here and every number above is signal, not jitter.

### The decisive observation: divergence is FLAT IN CONTEXT

0.248 → 0.232 → 0.252 as context grows 9×.

If fp8 KV were losing fidelity as context accumulated — the entire premise for wanting bf16 — this
number would **climb**. It does not. The difference is a constant per-token offset in the
distribution **tail**, not the context-dependent degradation bf16 was supposed to fix.

Top-1 was identical at **all 192 sampled steps**, output text was byte-identical, and the affected
tokens sit **8.4–17.1 nats** behind the leader. A 0.25-nat shift there moves a probability of
1.0e-4 to 1.3e-4. Nothing observable changes, at any temperature.

### It holds for tool calling too

Retrieval could be dismissed as a saturated task. Tool calling need not be — selection is a choice
among adjacent options, and arguments are verbatim long-range copies. Tested separately with
6 confusable tools and 8 near-miss decoys carrying digit-transposed identifiers on prefix-colliding
service names:

**12/12 tools, 12/12 arguments exact, 0 confusions**, identifiers copied character-perfect from
180k tokens back.

And the decision margins are enormous:

```
step 5  chose '_de'  over '_build'(-12.4) '_deploy'(-13.0) '_service'(-13.5)
step 7  chose '_log' over '_status'(-11.5)
step 21 chose 'Q'    over '0'(-7.4)     <- character copied from 150k back
```

Tool-name selection sits at **11–12 nats**, identifier copies at **7.4+ nats**, with zero steps
under 1 nat. Against bf16's 0.25-nat effect that is a **30–50× margin**. There is no room for the
KV dtype to change a decision.

**Conclusion on precision: use fp8 KV.** You get half the KV footprint, more context, and no
measurable loss of quality.

### The one thing bf16 did better — run-to-run reproducibility

Precision was not the only axis, and on one other axis bf16 won cleanly. Across 5 interleaved
launches per arm:

- **bf16** repeated its decode readings to within **0.1 t/s** across all five launches
- **fp8** drifted materially between launches (18.5–21.3 at one rung, 21.4–23.4 at another)

Both arms were 5/5 clean, same boot time, 0 GPU faults. If your complaint is *launch-to-launch
instability* rather than throughput, that is a real and relevant difference — arguably worth more
than the ~2 % median throughput delta.

⚠️ **Caveat, stated because it matters:** those reproducibility numbers were taken with the
*earlier* instrument, before the prefill-leak bug in doc 02 §2 was found. The **absolute** t/s
figures from that phase are void. The **spread comparison** is more robust than the absolute
numbers — a consistent instrument bias applies to both arms equally — but it has never been
re-measured with the corrected instrument. Treat it as a strong signal, not a settled result.

**Also note the capacity cost at long context:** bf16 KV is 2× the bytes per token, which roughly
halves the KV arena (measured ~349k tokens where fp8 gave ~653k at the same settings). A single
256k-token request still fits, but concurrency drops from ~2.6x to ~1.3x.

## Part 4 — the lead that turned out not to be about bf16 at all

> **Resolved — see [doc 05](05-attn-stages-lds.md).** The experiment proposed at the end of this
> section was run. Answer: **(b)**. It was occupancy, not the KV dtype, and forcing `attn_stages=1`
> on the *fp8* path beat bf16 by a wide margin (63.1 t/s at 175k, vs bf16's 41.0). The section below
> is left as written because the reasoning that got us there is the useful part.

bf16 measured **8–12 % faster** at long context:

| ctx | fp8 boot A | fp8 boot B | bf16 |
|---|---|---|---|
| 13 | 71.9 | 71.7 | 70.3 |
| 58 517 | 53.7 | 52.5 | **56.5** |
| 175 517 | 37.9 | 36.7 | **41.0** |

bf16 beat both fp8 boots by more than fp8's own boot-to-boot spread, *with slightly worse* MTP
acceptance — so the gain is in raw step time.

**But the bf16 arm changed two things, not one.** The LDS patch forces `num_stages=1` only for bf16,
so bf16 ran attention at 1 stage while fp8 ran at 2. Either:

- (a) fp8's per-step dequant costs more than reading 2× the bytes, or
- (b) `num_stages=1` simply raises occupancy and the dtype is irrelevant.

**One cheap experiment separates them: force `attn_stages = 1` for fp8 and re-measure.** If fp8 at
1 stage reaches ~41 t/s, the ideal end-state is **fp8 KV + a one-line stages tweak** — half the KV
footprint *and* the speed.

**Outcome:** fp8 at 1 stage did not reach ~41 t/s — it reached **63.1 t/s**, because fp8 at 1 stage
uses *half* the LDS bf16 does at 1 stage (16 KiB vs 32 KiB), so it gets 4 workgroups/CU where both
of the arms in the table above got 2. Sorted by LDS footprint instead of dtype, the whole table
falls into place. The end-state is exactly the one predicted — **fp8 KV + a one-line stages
tweak** — just with a much bigger prize than the 41 t/s this section guessed at. Full write-up and
the correctness suite that backs it: [doc 05](05-attn-stages-lds.md).
