# Lessons from running vLLM on Strix Halo

Everything here traces to the build logs in `logs/`, the build notes
cited in `docs/BUILD.md`, or the service journal. Where a claim is
operational judgment rather than log evidence, it says so.

## What the build logs teach

**1. The pip-bundled ROCm SDK is a runtime, not a build SDK.**
AMD's gfx1151 nightly torch wheels ship `rocm-sdk-core` inside
site-packages, and CMake will happily resolve `ROCM_PATH` into it. It
lacks `hip-lang-config.cmake` (failed log, CMakeDetermineHIPCompiler
error) and, on this box, contained broken symlinks. Any source build
against nightly ROCm torch wheels should point `ROCM_PATH` at a real
system ROCm install. The build's own version tag (`...rocm713` vs
`...rocm722`) tells you which SDK compiled it — check it before
debugging anything downstream.

**2. Python 3.14 is a dependency minefield for the vLLM ecosystem.**
The successful log shows vLLM's resolver pulling ~150 packages onto
cp314. Most now ship cp314 wheels — but the pinned `tensorizer==2.10.1`
broke model loading on 3.14 and needed an upgrade past vLLM's own pin,
and `tilelang` had to be removed outright (TVM FFI conflict aborting
the process at import). Expect to override vLLM's dependency pins on
brand-new Python versions, and re-apply the overrides after every
reinstall.

**3. Symbol interposition between bundled and system ROCm libraries is
real and subtle.** Nightly torch loads its bundled `librocm_smi64.so.1`
with `RTLD_GLOBAL`; the system's `librocm_smi64.so.7` has a different
ABI; C++ static destructors then resolve cross-library and the process
crashes *at exit*, after doing all its work correctly. If your
supervisor treats exit crashes as failures, this looks like an unstable
server that is actually fine. Fix: `rtld_global=False` in
`torch/_rocm_init.py` (see BUILD.md).

**4. `--enforce-eager` was load-bearing, not a tuning choice.** On the
V1 engine with spawn-based workers, torch.compile's cache serialization
tried to pickle a `launcher` function that only exists in the child
process's `__mp_main__`. CUDA graphs / compilation never warmed up.
Eager mode sidesteps the entire failure class at some throughput cost.

**5. gfx1151 needs MoE and kernel-launch guardrails.** The serving
environment that ran stably used `AMD_SERIALIZE_KERNEL=3` and
`VLLM_ROCM_DISABLE_RDNA3_MOE=1` to eliminate intermittent
`hipErrorLaunchFailure`. If you see random launch failures on RDNA3.5
under vLLM, serialize first and bisect from there.

## Measured smoke-test numbers (from build notes, `enforce_eager=True`)

Same box, same venv, fresh loads:

| Model | Quant | Load time | GPU mem after load | Generation (80 tok) |
|---|---|---|---|---|
| Ministral 3 14B Reasoning | bitsandbytes NF4 | 35.8 s | 8.97 GiB | 38.6 s (reasoning answer, correct) |
| Public 4B instruction model | bitsandbytes NF4 | 24.8 s | — | 3.0 s |
| Public 30B coder MoE | AutoGPTQ Int4 | 14.8 s | 15.59 GiB | 7.5 s (correct `is_palindrome`) |
| Nemotron-3-Super-120B-A12B (AWQ merged) | compressed-tensors W4A16 | 110.6 s | 76.24 GiB | 26.0 s cold (first-run Triton JIT autotuning) |
| Nemotron-3-Super-120B-A12B (AWQ base) | compressed-tensors W4A16 | 99.0 s | 76.24 GiB | 11.4 s warm (JIT cache primed) |

The 120B rows: +5.19 GiB KV cache at `gpu_memory_utilization=0.85`.
The merged checkpoint additionally needed a pure-PyTorch `rmsnorm_fn`
fallback in its `modeling_nemotron_h.py` because `mamba_ssm` is not
installed.

Production config that served traffic: `dtype=bfloat16`,
`max_model_len=32768` (reduced from the model's 131072),
`gpu_memory_utilization=0.90`, `--enforce-eager`, port 8001. Context
and utilization were both walked down to leave headroom for concurrent
requests on the shared 103 GiB VRAM partition.

## Why we parked vLLM for this workload

The service was disabled on 2026-07-03 after its final run died in
engine-core initialization (see `logs/vllm-service-final-crash.log` —
`RuntimeError: Engine core initialization failed`, ~15 s wall clock).
That crash was the occasion, not the cause. The cause was workload
shape:

- **vLLM is a throughput engine.** Paged KV caches, continuous
  batching, an async multiproc engine core — all of it pays off when
  many clients share the GPU. Our box serves one interactive user at a
  time. At batch size 1, none of that machinery earns its keep, and the
  memory-bandwidth-bound APU GPU has no extra SMs to hide it behind.
- **Unified memory changes the math.** On Strix Halo the "VRAM" is a
  BIOS partition of system DRAM. llama.cpp with full GPU offload
  (`-ngl all`) on the same partition gave us lower first-token latency
  for interactive use, with a fraction of the operational surface: no
  150-package Python 3.14 dependency stack, no source patches to
  re-apply per upstream sync, no multi-hour rebuilds when the nightly
  wheel tag rolls. (The llama.cpp build that replaced this stack is
  documented in a sibling llama.cpp build repo.)
- **The patch stack had a carrying cost.** Two source patches, a torch
  runtime patch, a tilelang eviction after every reinstall, a
  tensorizer pin override — each small, all recurring. For a
  latency-shaped single-user workload the maintenance tax exceeded the
  throughput benefit we weren't using.

When vLLM would win on this hardware: multi-client serving, long
batched generation, or any workload where continuous batching can keep
the GPU fed. The build record stands for exactly that reader.

## If you revive this stack

1. Follow `docs/BUILD.md` end to end; do not shortcut the
   `ROCM_PATH` fix or the post-install hardening.
2. Re-check the two source patches against current upstream before
   building — `patches/patch_vllm.py --check` fails loudly if upstream
   moved the insertion points.
3. Budget rebuild time: the editable build with `MAX_JOBS=16` on a
   16-core/32-thread APU is a multi-minute ninja compile, and the
   dependency set drifts with the nightly index. Pin from `env/` if
   you need the exact known-good freeze.
4. Keep `--enforce-eager` until you have personally verified
   torch.compile warmup survives the spawn path on your vLLM version.
