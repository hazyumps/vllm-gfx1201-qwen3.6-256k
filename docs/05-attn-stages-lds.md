# `attn_stages`: the LDS knob that doubled long-context decode

This is the single biggest speed change in the whole campaign, it is one line, and we found it by
accident while trying to *rule out* a confound.

## The accident

The bf16-KV arm (doc 03) needed a fix to stop the attention kernel overflowing shared memory. That
fix forced `attn_stages` from 2 to 1. bf16 then measured **8–12 % faster** than fp8 at long context
— which made no sense, since bf16 KV is *more* bytes to move.

Two things changed at once: the KV dtype **and** the pipeline depth. So we forced `attn_stages = 1`
on the **fp8** path, where the tile fits at either stage count, isolating the stage change.

## The result

`harness/tokclock.py`, two passes, cold ≈ warm, 0 GPU faults:

| prompt tokens | fp8, stages=2 (stock) | bf16, stages=1 | **fp8, stages=1** |
|---|---|---|---|
| 13 | 71.9 / 71.7 | 70.3 | **71.2** |
| 7 817 | 66.6 | — | **66.8** |
| 58 517 | 53.7 / 52.5 | 56.5 | **65.9** |
| 117 017 | 42.4 | — | **63.5** |
| 175 517 | 37.9 / 36.7 | 41.0 | **63.1** |

**+66 % at 175k.** The decode curve goes from **−47 %** (13 → 175k) to **−11 %**.

bf16 was never the cause of its own speed edge. `attn_stages` was, and bf16 only got there because
the LDS fix dragged it there. The 8 % bf16 residual is small and unexplained.

## Why it works

Per-workgroup LDS footprint of the KV tile:

```
LDS = TILE_SIZE(64) × head_size(256) × bytes_per_KV_element × num_stages
```

RDNA4 has **65 536 B** of LDS per CU. Sorting the three arms by footprint, not by dtype:

| arm | KV bytes | stages | LDS | workgroups/CU | t/s @175k |
|---|---|---|---|---|---|
| fp8, stages=2 | 1 | 2 | 32 768 | 2 | 37.9 |
| bf16, stages=1 | 2 | 1 | 32 768 | 2 | 41.0 |
| **fp8, stages=1** | 1 | 1 | **16 384** | **4** | **63.1** |
| bf16, stages=2 | 2 | 2 | 65 536 + slack | **0 — won't launch** | `OutOfResources` |

The two 32 768 B arms land **together** at 37–41 t/s *regardless of dtype*. Halving the footprint
doubles resident workgroups and buys the +66 %. It was never about KV precision — it was about
**occupancy**. Long-context decode is memory-latency-bound, and occupancy is precisely the
mechanism that hides memory latency: more workgroups in flight per CU means more outstanding loads
covering each other's stalls.

Software pipelining (`num_stages > 1`) is normally a *win* — it prefetches the next tile while
computing the current one. Here it loses, because on this kernel the LDS it costs buys more stall
than the prefetch hides.

## Does it change the output?

**No.** `num_stages` is a Triton scheduling parameter: it changes *when* loads are issued, not
*what* is computed. Same math, same order of accumulation, bit-identical results. The only way it
can fail is by not launching at all (`OutOfResources`), which is loud, not silent.

Confirmed empirically — the correctness suite scored **identically** to the stock config:

```
NEEDLE-HARD2 : 20/20 exact, 0 confusions   (20k / 120k / 180k / 250k, all 5/5)
TOOLCALL     : tool 11/12, args 12/12, confusions 0, 0 VOID
FAULTS       : 0
```

Including *which* single tool call missed — the same pre-existing `log`@180k defect that the stock
config has. stages=1 neither caused it nor worsened it.

We ran that suite specifically because **a suspiciously flat curve is also what a kernel that
stopped reading KV would look like.** It reads the KV.

## The speed ceiling, so you don't chase it

The short-prompt number (~71 t/s at 13 tokens) is the wall: weight streaming plus MTP acceptance
(~3.2–3.4 tokens/engine-step). Long context strictly *adds* work, so **no** stage/dtype combination
can exceed the short-prompt rate at 175k. stages=1 gets you to within 11 % of the ceiling; there is
no configuration that gets you to 90 t/s on this hardware. The remaining headroom is in raising the
ceiling itself (MTP acceptance rate, weight bandwidth), not in the attention kernel.

## Boot-to-boot spread

A second, independent boot of this arm (fresh container, gated the same way):

| prompt tokens | boot 1 | boot 2 | spread | stock |
|---|---|---|---|---|
| 13 | 71.2 | 71.0 | −0.3 % | 71.9 |
| 58 517 | 65.9 | 65.6 | −0.5 % | 53.7 |
| 175 517 | 63.1 | **59.0** | **−6.5 %** | 37.9 |

Short and mid rungs repeat to within half a percent. The 175k rung moves **6.5 %** between boots —
so quote this arm as **59–63 t/s at 175k**, not a point estimate. Even the worse boot is **+56 %**
over stock, which is far outside the spread, so the *effect* is not in question; only its exact
size is.

That long-context drift is consistent with this stack's known fp8 boot-to-boot variability
(doc 03), not with anything the patch introduces.

## Confidence

**n = 2 boots**, two agreeing tokclock passes within each, plus a full correctness suite on the
first. The *mechanism* clears this repo's ≥4-confirmation bar across three arms with a clean
monotonic story in LDS footprint. The *magnitude* is bounded by two boots, not settled — treat
59–63 t/s as the honest range and expect your own hardware to differ.

Apply it with [`serve/attn-stages-1.patch`](../serve/attn-stages-1.patch). And verify the mount
took — a bind-mount that silently fails to apply gives you a perfect-looking null result.
