# Dead ends — things that do not work, so you don't spend a week finding out

Each of these was a real attempt with a real cost. They are listed with their **symptom**, because
the symptom is what you'll recognise when you're mid-debug at 2am.

## KV cache / block geometry

| attempt | symptom | conclusion |
|---|---|---|
| bf16 KV with **forced block-size 32** | score **0**, connection reset on every measurement cell | a forced block size is lethal on this stack |
| **block-size 16** | score **0** | same |
| bf16 KV at *default* (auto 1600) block geometry, AITER backend, MTP-3 | score **0** — `'!!!!!!!!…'`, `'senenlawanlawanlawan…'`, HTTP 500 on every long-context cell. Booted **healthy**, KV arena allocated fine, **zero GPU page faults** | Kills block size as the variable for good: at *default* geometry bf16 was **worse** than at forced-64, so geometry was never what mattered. Garbage output with a **zero fault delta** = a compute-correctness bug, not a memory bug. |

**Transferable lesson:** garbage output *without* a GPU fault means look at compute correctness
(allocator, kernel, quantization), not at memory. We wasted time hunting memory because "the output
is corrupted" felt like a memory problem.

## Alternative drafters (speculative decoding)

| attempt | symptom | conclusion |
|---|---|---|
| Block drafter, windowed / sliding | acceptance reported **1.00**, but **0 tokens actually accepted**; flat ~22 t/s | the engine binds window→causal; a causal drafter over mask tokens proposes nothing |
| Block drafter, unwindowed | acceptance **16.00/16** (!), output `!!!!` | a broken verifier, not a fast drafter. **These were the best-looking metrics of the entire campaign and they were completely garbage.** |
| A second block-drafter family | real GPU page fault, `PERMISSION_FAULTS 0x3` | ruled out vocab OOB, non-pow2 query block, mixed sliding, head sharding |
| …with peer-to-peer disabled | booted clean, no fault, coherent output — but **acceptance 1.00, 0 tokens accepted**, and *slower* than baseline | disabling P2P fixed the *crash* (the fault was in a PCIe all-reduce path, not the drafter) but it still never accepts. Drafting isn't free, so this is worse than no drafting. |
| A "dynamic draft" env knob, hoped to be a general lever | n/a | reading the source showed it is MTP-only self-speculation. Not applicable to block drafters. |

**Transferable lesson, and the one we'd tattoo somewhere:** ⚠️ **never trust a throughput or
acceptance number without a correctness score attached.** An acceptance rate of 16/16 alongside
`!!!!` output is the whole campaign in one line.

**MTP is the drafter that works here.** ~3.2 accepted tokens/step, ~78–80 % acceptance, flat from
13 to 243k tokens. Don't go looking for something better before you've measured MTP correctly
(see [doc 02](02-measurement-traps.md) — the naive measurement makes MTP look *slower*, not faster).

## The launch lottery

For a period, roughly **half of all `vllm serve` launches** produced token salad — output whose
logprob distribution was **exactly uniform** across the whole vocabulary (every candidate at
−ln(vocab)), i.e. a dead residual stream. Same image, same command, same everything; a coin flip at
boot.

Everything plausible was falsified: Triton cache, `torch.compile`, raw RCCL, engine config
permutations. The discriminator that finally isolated it: an **offline `LLM()` harness was clean
13/13** while `vllm serve` kept failing — pointing at the serving path rather than the model,
kernels, or hardware.

Root cause of the *class* was ultimately the allocator flag (see
[doc 01](01-flags-explained.md) — `PYTORCH_ALLOC_CONF`), which produces exactly this signature.

**Transferable lessons:**
- **A perfectly uniform logprob distribution is a fingerprint, not noise.** If every candidate sits
  at −ln(vocab_size), the residual stream is dead — stop reading the text and go look at the numbers.
  `harness/spread-check.py` tests for precisely this.
- **When a bug is intermittent across launches, bisect the *harness*, not just the config.**
  Offline-vs-serving was the split that mattered.

## Host-level things that masquerade as engine bugs

| symptom | actual cause |
|---|---|
| Everything hangs at "GPU 3/100", MTP and cudagraph appear broken | RCCL/driver state **wedged** by repeated mid-collective hard-kills. Fix is a reboot, not debugging. |
| Looks exactly like a driver lockup at boot | a stray `--restart=always` container already holding the VRAM. Only one engine fits. Check processes first. |
| Sudden thermal death, no log entry | failing CPU fan → 105 °C THERMTRIP. Check `hwmon` temps before suspecting software. |
| amdgpu soft-lockup wedge | stock distro kernel. A mainline kernel fixed it; **pin the kernel once it works.** |
| GPU fault storms that seem to stop | the dmesg fault **counter freezes** after a storm. Compare counts before/after a run — never test for mere presence. |
| "The server never came up" | health check used `localhost` → resolved to IPv6 through pasta → refused. Use `127.0.0.1` / `curl -4`. |
| `amd-smi metric` crashes | it asserts and dies on this setup. Use `amd-smi monitor`. |

## Hypotheses we killed (and why that's worth recording)

A very compelling explanation for a rare tool-call failure: every observed failure was the same
task, whose prompt used the verb *"Fetch"* while the tool was named `get_deployment_log` — and the
malformed output emitted `fetch_deployment_log`, the prompt's verb welded to the tool's noun. Three
supporting observations. An obvious, self-inflicted, elegant root cause.

A properly interleaved A/B at the exact failing context length, n=8 per arm, killed it:

```
fetch(original)         failures 0/8
get(namespace-matched)  failures 0/8
```

The original phrasing passed **8/8 at the rung that had failed 20 minutes earlier**.

**Transferable lesson:** three observations and a beautiful mechanism is still a hypothesis. Run the
interleaved control before you believe yourself — especially when the story is flattering
("it was my own prompt's fault, how tidy").
