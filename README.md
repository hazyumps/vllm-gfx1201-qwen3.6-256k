# Qwen3.6-27B-FP8 at 256k on dual RDNA4 (gfx1201) — a working recipe

Running a 27B model at a **262 144-token context** on two consumer-class AMD cards, at usable
speed, with tool calling and long-range recall that actually work.

This repo is the output of a multi-day debugging campaign on **2× AMD Radeon AI PRO R9700**
(Navi48 / **gfx1201** / RDNA4, 32 GB each). Everything here was captured from a *running* engine and
verified with instruments that were themselves audited — see [Measurement traps](docs/02-measurement-traps.md),
which is probably the most useful document in the repo even if you never touch AMD hardware.

## What it gets you

Measured with a server-token-based instrument (`harness/tokclock.py`), 0 GPU faults, cold ≈ warm:

| prompt tokens | decode t/s | stock kernel | notes |
|---|---|---|---|
| 13 | **71.2** | 71.9 | |
| 7 817 | **66.8** | 66.6 | |
| 58 517 | **65.9** | 53.7 | |
| 117 017 | **63.5** | 42.4 | |
| 175 517 | **59–63** | 37.9 | range across 2 boots; see doc 05 |
| **243 767** | *not yet measured on this kernel* | 32.4 | cold TTFT 81 s; warm (prefix-cached) 4.4 s |

The middle column needs a **one-line kernel patch** ([`serve/attn-stages-1.patch`](serve/attn-stages-1.patch),
explained in [doc 05](docs/05-attn-stages-lds.md)). It is a shared-memory/occupancy fix, worth
**+66 % at 175k**, and it makes the decode curve nearly flat (−11 % from 13 → 175k, versus −47 %
without it). Output is bit-identical — it changes *when* loads are issued, not what is computed.
The right-hand column is the unpatched stack, so you can see what you're buying.

- **Recall:** 20/20 exact at 20k / 120k / 180k / **250k**, against 10 confusable distractors, 0 confusions.
- **Tool calling:** 11/12 tool selections, **12/12 arguments verbatim**, 0 confusions, across
  6 deliberately-confusable tools and 8 near-miss decoys — including at 250k.
- **MTP** (multi-token prediction) accepts ~3.2 tokens/engine-step and holds flat to 243k.
- Boot ≈ 251 s. No boot penalty from the larger window.

## Why 256k is affordable here

This model is a **hybrid**: 64 layers = 3× `linear_attention` (GatedDeltaNet, constant-size state)
+ 1× `full_attention`, repeating. **Only 16 of 64 layers hold KV.** KV grows at ~16 KiB/token/GPU at
TP=2, so 180k → 256k costs only ~1.3 GB/GPU.

Note that raising `--max-model-len` is a **window** change, not a memory change:
`gpu_memory_utilization` carves out the same arena either way; the window only governs how much of
it one request may consume. Going 184320 → 262144 left the arena at 12.05 GiB and it actually got
*bigger* in tokens (652 858 → 679 524), because the larger window pushed vLLM to a coarser 1600-token
attention block that packs the same bytes more efficiently.

## Quick start

Pull the image these numbers were measured on (`linux/amd64`, ~9.6 GB download /
~32 GB on disk, no weights):

```bash
podman pull docker.io/hazyumps/vllm-gfx1201-qwen3.6-256k:v6
```

You need it. The image is a hand-committed chain whose build inputs no longer exist,
so it cannot be rebuilt from this repo or anywhere else — [doc 07](docs/07-image.md)
is honest about exactly what that means and what's inside.

```bash
MODEL_DIR=/path/to/qwen3.6-27b-fp8 RESTART=always bash serve/serve.sh
```

Every knob is an env var (`MAXLEN SEQS UTIL SPECTOK AITER KVDTYPE CGMODE MAXBT PP`).
**Do not edit the launcher to change a value** — editing the launcher is how the original working
config got lost in the first place.

Then verify with the harness rather than trusting the boot log:

```bash
python3 harness/tokclock.py     --lengths 0,8000,60000,120000,250000
python3 harness/needle-hard2.py --lengths 20000,120000,180000,250000
python3 harness/toolcall-ab.py  --lengths 20000,180000,250000
```

## Repo map

| path | what |
|---|---|
| [`serve/serve.sh`](serve/serve.sh) | the launcher, every flag commented with *why* |
| [`serve/attn-stages-1.patch`](serve/attn-stages-1.patch) | **the +66 % one-liner.** Bind-mount it; never bake it into the image |
| [`serve/ensure-serving.sh`](serve/ensure-serving.sh) | idempotent config guard — stops a recovery path silently reverting your window and patch |
| [`docs/01-flags-explained.md`](docs/01-flags-explained.md) | why each non-obvious flag exists — do not "clean these up" |
| [`docs/02-measurement-traps.md`](docs/02-measurement-traps.md) | **six ways we measured this box wrong.** Read this first |
| [`docs/03-bf16-kv-rdna4.md`](docs/03-bf16-kv-rdna4.md) | the LDS overflow, the one-line fix, and why bf16 KV still isn't worth it |
| [`docs/04-dead-ends.md`](docs/04-dead-ends.md) | things that do not work, so you don't spend a week finding out |
| [`docs/05-attn-stages-lds.md`](docs/05-attn-stages-lds.md) | **occupancy vs pipelining** — the +66 % long-context win, and why it isn't about KV precision |
| [`docs/06-next-experiments.md`](docs/06-next-experiments.md) | what's still open, in run order, with what would count as an answer |
| [`docs/07-image.md`](docs/07-image.md) | **the image** — how to get it, what's in it, and why it can't be rebuilt |
| [`harness/`](harness/) | the measurement tools, including the ones that check *themselves* |

## The single highest-value line

```bash
-e PYTORCH_ALLOC_CONF=          # empty. NOT unset-by-omission — explicitly empty.
```

`expandable_segments:True` **corrupts logits** on this stack into a perfectly uniform distribution
over all 248 320 vocab entries (every logprob = −ln(248320) = −12.4225), so argmax pins to token 0
and the model emits an endless `!!!!!` flood. It looks like a broken model, a broken quantization,
or a broken GPU. It is an allocator flag.

`harness/spread-check.py` detects exactly this failure mode by counting tokens sitting at that
uniform value.

## Hardware / host notes

- 2× R9700 (gfx1201), TP=2, rootless **podman** (not docker).
- Kernel matters: a mainline `7.0.11` .deb avoided a gfx1201 amdgpu soft-lockup wedge that stock
  Ubuntu `7.0.0-22` reintroduces. Pin your kernel once it works.
- GRUB `amd_iommu=on iommu=pt pcie_aspm=off` for TP=2 deadlock.
- `rocm-smi` may be absent; **`amd-smi metric` asserts and dies** — use `amd-smi monitor`.
- Health checks must use `127.0.0.1` / `curl -4`: `localhost` resolves to IPv6 through pasta and is refused.
- Repeated mid-collective hard-kills **wedge RCCL/driver state**; everything then hangs at
  "GPU 3/100" and MTP looks broken. The fix is a reboot, not more debugging.

## Status & honesty

- The fp8-vs-bf16 KV **precision** question is settled: bf16 buys no measurable precision here (doc 03).
  bf16 did win on one *other* axis — **launch-to-launch reproducibility** (0.1 t/s spread across five
  launches vs fp8's material drift). That was measured with the pre-fix instrument and never
  re-measured with the corrected one, so doc 03 states it as a strong signal, not a settled result.
- One **open defect**: a rare unparseable tool-call *envelope*, ~3 occurrences in ~60 attempts, only
  in runs that traverse different context lengths (48/48 clean in isolated repeats). The arguments
  were always extracted correctly; only the call envelope broke. Root cause **not** established —
  it is written up as a hypothesis, not a cause.
- The "bf16 is faster at long context" lead is **resolved, and it was not bf16.** That arm also
  changed `num_stages`; running the same change on the fp8 path isolated it and produced a far
  larger win than bf16 ever showed (doc 05). Sorted by shared-memory footprint instead of dtype,
  the arms line up exactly. Caveat: **n = 2 boots** for that arm — the mechanism is confirmed across
  three arms; the magnitude at 175k spans 59–63 t/s between boots and is quoted as a range, not a
  point estimate.

Claims in this repo are stated at the confidence they were earned. Where something is a guess, it
says so.

## Credits

The base image is **[kyuz0/amd-r9700-vllm-toolboxes](https://github.com/kyuz0/amd-r9700-vllm-toolboxes)**
(`docker.io/kyuz0/vllm-therock-gfx1201`) — ~31 GB of the ~32 GB we serve from, and the
reason this project started from a working ROCm/TheRock stack instead of from scratch.
Our contribution on top is ~570 MB: a `vllm` / `torch` / `aiter` swap that makes the
AITER path viable for this model on gfx1201. Engine: vLLM. Model: Qwen.

## Licence

MIT — **for this repository**: the scripts, docs, patch and harness.

**It does not cover the container image.** The published image is a derived container
on kyuz0's base and carries the licences of its own contents (Fedora, ROCm/TheRock,
PyTorch, vLLM, AITER). We re-host none of the base layers — Docker Hub serves them
from kyuz0's repository. See [doc 07](docs/07-image.md).

No warranty — this is a hardware-specific recipe, not a product.
