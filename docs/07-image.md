# The image: what's in it, and why you can't rebuild it

## Pull it

```bash
podman pull docker.io/hazyumps/vllm-gfx1201-qwen3.6-256k:v6
```

`linux/amd64`. ~9.6 GB to download, ~32 GB on disk. No model weights — bring your own
FP8 checkpoint.

This is the *exact* image every number in this repo was measured on. `serve/serve.sh`
defaults `IMG` to it.

## Why it's published rather than described

Because a description would not be enough, and this repo would rather say that than
pretend otherwise.

The image is a chain of `podman commit`s taken off an interactive container. Its
history reads:

```
2f7a6d38   26.1kB  FROM localhost/vllm-gfx1201-aiter:v5              /bin/sh
72b91323   23.6kB  FROM localhost/vllm-gfx1201-aiter:v2              /bin/sh
59626640    143kB  FROM localhost/vllm-gfx1201-aiter:v2              /bin/sh
66bb6071    549MB  FROM localhost/vllm-gfx1201-aiter:latest          /bin/sh
4daa804a   19.5MB  FROM docker.io/kyuz0/vllm-therock-gfx1201:latest  /bin/sh
```

`CreatedBy: /bin/sh` with no arguments is the signature of a hand-committed layer.
There is no Dockerfile. Worse, the build *inputs* were deleted inside the image
before it was committed — diffing against the base shows `/tmp/aiter.whl`,
`/tmp/flydsl.whl` and `/tmp/kkt_patch.py` present in a parent and gone in the child.

So the wheels that made this image work no longer exist anywhere, including on the
machine that built it. Publishing the image is the only way this recipe is
reproducible at all. That is a weakness, not a feature — see *What would fix this*.

## What we changed on top of the base

Everything is inside `/opt/venv`; nothing else in the filesystem differs. Diffed
against `docker.io/kyuz0/vllm-therock-gfx1201:latest`:

| package | version in this image |
|---|---|
| `vllm` | `0.22.1rc1.dev499+g470229c37.d20260613.rocm714` |
| `torch` | `2.13.0a0+rocm7.14.0a20260608` |
| `aiter` | `0.1.14rc1.dev292+ge6c7333e5` (locally built wheel, no `dist-info`) |
| `flydsl` | `0.2.0` |
| ROCm | `7.14.0` |

That is ~570 MB of a ~32 GB image. The remaining ~31 GB is
[kyuz0](https://github.com/kyuz0/amd-r9700-vllm-toolboxes)'s base, byte-for-byte
unmodified, and redistributed here as part of this image — the push registered every
layer under this repository rather than cross-mounting them from theirs.

The point of the swap: the base image's AITER path does not work for this model on
gfx1201. These three packages are what make `VLLM_ROCM_USE_AITER=1` viable, which is
in turn what the entire fast path in `serve/serve.sh` depends on.

## What is *not* baked in

The `+66 %` long-context win is **not** in the image. `serve/attn-stages-1.patch` is
bind-mounted read-only at launch (`UA_STAGES1`), deliberately, so the image stays
byte-identical and reverting is one empty environment variable. See
[doc 05](05-attn-stages-lds.md).

## What would fix this

Rebuilding the three packages from source against ROCm 7.14 on gfx1201, in a real
Dockerfile, and confirming it reproduces the decode curve in the README. Nobody has
done that. Until someone does, the published image is the artifact and this document
is its provenance.

## Licensing

The repository is MIT. **The image is not covered by that.** It is a derived
container built on kyuz0's publicly-published base and inherits whatever terms apply
to that base and to its own contents — Fedora, ROCm/TheRock, PyTorch, vLLM, AITER,
each under their own licence. We claim no rights over the base layers and re-host
none of them. If you are kyuz0 and would prefer this not be published, open an issue
and it comes down.
