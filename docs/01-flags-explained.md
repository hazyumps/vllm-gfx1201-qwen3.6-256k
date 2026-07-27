# Why each non-obvious flag is there

Every one of these was paid for. Do not "clean these up".

| Setting | Reason |
|---|---|
| **`PYTORCH_ALLOC_CONF=` (empty)** | `expandable_segments:True` **corrupts logits** → perfectly uniform distribution over all 248 320 vocab entries (every logprob = −ln(248320) = **−12.4225**) → argmax pins to token 0 → endless `!` flood. Presents as a broken model or broken quantization. It is an allocator flag. |
| `VLLM_ROCM_USE_AITER_MHA=0` | `MHA=1` hits the freezing RDNA4 C++ kernel bug. |
| all other `VLLM_ROCM_USE_AITER_*=0` | This image needs those subsystems off. ⚠️ The correct env block is **image-specific and sometimes inverted** between builds — never copy an AITER env block from one image to another. |
| `--kv-cache-dtype fp8` | bf16 KV overflows RDNA4's 64 KiB LDS in the AITER unified-attention Triton kernel. See [doc 03](03-bf16-kv-rdna4.md) for the arithmetic, the one-line fix, and why you still don't want it. |
| `--compilation-config cudagraph_mode=PIECEWISE` | Runs the GDN/mamba layers **eager**, dodging the `causal_conv1d_update num_cache_lines>=batch` assert that otherwise fires at 256k, while still capturing attention/MoE so decode speed survives. `FULL` mode hangs. **This flag is what makes the 256k window possible at all.** |
| `pass_config.fuse_norm_quant=false` | Fusion pass is not safe on this stack. |
| `--max-num-batched-tokens 2048` | Without chunked prefill capped here, the full-context profiling warmup becomes a **13-minute forward pass** that is indistinguishable from a hang. |
| `TORCH_NCCL_ENABLE_MONITORING=0` + 1800 s NCCL/heartbeat timeouts | The torch NCCL heartbeat monitor **kills the first large-context request mid-JIT** → HTTP 500 / `EngineDeadError`. Required for long context; not a tuning preference. |
| `--group-add keep-groups` **alone** | Rootless `/dev/kfd` only opens read-write this way. Combining it with explicit `--group-add render` / `video` produces podman error 125. |
| `--disable-custom-all-reduce`, `NCCL_P2P_DISABLE=1`, `NCCL_PROTO=Simple` | TP=2 stability on this box. |
| `GPU_MAX_HW_QUEUES=1` | Queue contention under TP=2. |
| `--enable-prefix-caching` | Turns a cold 81 s TTFT at 244k into a warm 4.4 s. Enormous for interactive multi-turn use. (It is also the prime suspect in the one open defect — see the README.) |
| `--speculative-config method=mtp, num_speculative_tokens=3` | ~3.2 accepted tokens/engine-step, ~78–80 % acceptance, holding flat from 13 to 243k tokens. Set `SPECTOK=0` to disable and compare. |
| `--tool-call-parser qwen3_coder` + `--reasoning-parser qwen3` | Required for tool calling and for reasoning-block separation on this model family. |

## Things that are not flags but behave like them

- **Health checks must use `127.0.0.1` and `curl -4`.** `localhost` resolves to IPv6 through pasta
  and is refused — which looks exactly like "the server never came up".
- **Boot takes ~251 s** (cudagraph capture). Anything that gives up before ~5 minutes will conclude
  the engine is dead.
- **Only one engine fits in VRAM at a time.** A stray `--restart=always` container grabbing VRAM at
  boot is indistinguishable from a driver lockup. Check running processes before debugging the driver.

## Reading the window back

`--max-model-len` is a **window** setting, not a memory setting. `--gpu-memory-utilization` carves
out the same KV arena regardless; the window governs how much of that arena a *single request* may
consume. Raising 184320 → 262144 left the arena at 12.05 GiB and actually **increased** its token
capacity (652 858 → 679 524), because the bigger window pushed vLLM to a coarser 1600-token attention
block that packs the same bytes better.

vLLM tells you this itself at boot:

```
Setting attention block size to 1600 tokens to ensure attention page size >= mamba page size
Padding mamba page size by 0.25%
GPU KV cache size: 679,524 tokens
Maximum concurrency for 262,144 tokens per request: 2.59x
```

**Read those lines from the engine, not from your launcher's echo.** `serve/serve.sh` ends by
reading `--max-model-len` back out of `podman inspect` for exactly this reason.
