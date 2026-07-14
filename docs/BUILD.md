# Building vLLM for gfx1151 on ROCm 7.2.2

This is the build record for vLLM
`0.22.1rc1.dev322+gc9c1540e6.d20260701.rocm722` on a Strix Halo APU.
Two build attempts are preserved in `logs/`: the first failed at CMake
configure, the second succeeded. The delta between them is the single
most important lesson in this document.

**Sourcing.** Build-failure and build-success claims quote lines from
the two logs in `logs/` (inline). Runtime-hardening and patch claims
trace to the operator's build notes and to the staged artifacts they
describe (`patches/patch_vllm.py`, the vendored hipBLASLt package
trees); each is marked "(build notes)" or
`[unverified — from build notes]` where it is not directly log-visible.

## Machine and toolchain (verified from build notes)

| Component | Version |
|---|---|
| OS | Ubuntu 26.04 LTS (resolute) |
| Kernel | 7.0.0-22-generic |
| GCC | 15.2.0 (confirmed by CMake in the failed log) |
| Python | 3.14.4 (confirmed in both logs) |
| System ROCm | 7.2.2 at `/opt/rocm-7.2.2` (HIP 7.2.53211); adjust `ROCM_HOME` if your install lives elsewhere |
| PyTorch | `2.12.0a0+rocm7.13.0a20260411` (gfx1151 nightly) |
| Triton | `3.7.0+git8108eb2c.rocm7.13.0a20260411` |
| ROCm pip SDK | `rocm-sdk-core` / `rocm-sdk-libraries-gfx1151` 7.13.0a20260411 |
| vLLM source | upstream main, commit `c9c1540e61` (2026-07-01) |
| CPU/GPU | Ryzen AI MAX+ 395 / Radeon 8060S (gfx1151, PCI 1022:1507) |

Nightly wheel index: `https://rocm.nightlies.amd.com/v2/gfx1151/`.
There are no stable gfx1151 wheels; the nightly index is the only
source, and the tag rolls (the lockfile in `env/` pins
`7.13.0a20260425` from an earlier snapshot of the same venv lineage —
treat `env/` as a known-good freeze, not a reproducibility contract).

## The two attempts

### Attempt 1 — FAILED: ROCM_PATH pointed at the venv

`logs/vllm-build-v2-rocm713-FAILED.log`. The editable install resolved
all dependencies and reached `Building editable for vllm`, then died in
CMake configure:

```
CMake Error at .../CMakeDetermineHIPCompiler.cmake:257 (message):
  The ROCm root directory:

   /path/to/venv/lib/python3.14/site-packages/_rocm_sdk_core

  does not contain the HIP runtime CMake package, expected at one of:

   .../_rocm_sdk_core/lib/cmake/hip-lang/hip-lang-config.cmake
```

(paths sanitized; original paths pointed inside the build venv)

The failing configure invocation in the log ends with
`-DROCM_PATH=/path/to/venv` — CMake was pointed at the
**venv**, and
the pip-extracted ROCm SDK tree (`_rocm_sdk_core`, shipped by the
nightly torch wheels) does not carry the `hip-lang` CMake package.
Per the build notes, that pip SDK tree also contained broken symlinks,
so it was unusable as a build SDK even beyond the missing CMake files.

The accompanying warning is the tell:

```
CMake Warning ... No "FindHIP.cmake" found in CMAKE_MODULE_PATH.
Optional package HIP not found
-- The HIP compiler identification is unknown
```

### The fix — point the build at system ROCm 7.2.2

Build SDK = system ROCm 7.2.2 (`/opt/rocm-7.2.2`) instead of the pip
SDK. In the launcher script this is:

```bash
export ROCM_PATH="${ROCM_HOME:-/opt/rocm-7.2.2}"
export ROCM_HOME="${ROCM_PATH}"
export PYTORCH_ROCM_ARCH=gfx1151
export VLLM_TARGET_DEVICE=rocm
export MAX_JOBS=16
pip install -e "$VLLM_SRC" --no-build-isolation
```

[unverified — reconstructed from build logs; the successful log does
not echo its cmake command line, only its result]

### Attempt 2 — SUCCESS

`logs/vllm-build-v2-rocm722-SUCCESS.log`. Same source tree, same venv,
same dependency set; only the build SDK changed. The wheel builds
(`Building editable for vllm ... finished with status 'done'`) and
installs:

```
Created wheel for vllm: filename=vllm-0.22.1rc1.dev322+gc9c1540e6.d20260701.rocm722-0.editable-cp314-cp314-linux_x86_64.whl
Successfully built vllm
```

The version string's `rocm722` tag records which ROCm SDK compiled it.
The earlier failed attempt carries the `rocm713` tag — the tag is set
from the SDK the build sees, which is how the misconfiguration was
spotted.

## Source prep: two required patches

Upstream `c9c1540e61` needed two local patches for our model set; both
are applied by `patches/patch_vllm.py` and documented in
`patches/UPSTREAM_PATCHES.md`:

1. **Pixtral `fetch_images` shim** — transformers >= 5.10 calls
   `fetch_images` on the Mistral image processor; without the shim,
   multimodal models crash on requests with no images.
2. **Triton W4A16 qzeros layout** — AutoGPTQ Int4 checkpoints already
   ship the kernel qzeros layout `[K//G, N//8]`; vLLM's loader
   unconditionally transposed, corrupting zero points on ROCm. The
   patch detects which layout the checkpoint uses.

Apply before building, re-verify after every upstream sync:

```bash
python3 patches/patch_vllm.py --vllm-src "$VLLM_SRC" --check
```

## Post-install hardening (all from build notes)

A clean wheel is not a working server. Four more fixes were required:

- **Uninstall `tilelang`.** vLLM pulls it transitively (MHC kernels for
  DeepSeek-v4 support). Its TVM FFI registers a `TypeAttr
  __ffi_repr__` that conflicts with vLLM's own TVM-based dependency and
  aborts the process at import ("TypeAttr `__ffi_repr__` is already
  registered", surfacing through pydantic_core). `pip uninstall -y
  tilelang`; re-run after any vLLM reinstall, because reinstalls pull
  it back. Models outside the DeepSeek-v4 family are unaffected by its
  removal.
- **Upgrade `tensorizer` to >= 2.12.** vLLM pins 2.10.1, which is
  incompatible with Python 3.14 and breaks model loading.
- **Patch `torch/_rocm_init.py`: `rtld_global=False`.** The nightly
  torch bundles its own `librocm_smi64.so.1` and loads it
  `RTLD_GLOBAL`; when the system's differently-ABI'd
  `librocm_smi64.so.7` is also loaded, C++ destructors resolve to the
  wrong implementation and the process crashes **on exit**
  (`amd::smi::IOLink::~IOLink()` in the trace, or "pure virtual method
  called"). Passing `rtld_global=False` to
  `rocm_sdk.initialize_process(...)` scopes the bundled symbols. vLLM
  runs fine without this; only shutdown is affected — but a watchdog
  sees the exit crash as a failure.
- **`amdsmi` optional.** Without it, vLLM falls back to `torch.cuda`
  for architecture detection with a non-fatal warning.

### bitsandbytes on a 7.13 HIP runtime

If you use bitsandbytes NF4 (0.49.2 wheel): `torch.version.hip` reports
`7.13.x`, which bitsandbytes maps to ROCm "83", but the wheel ships
binaries only up to `rocm72`. The `rocm72` binary is ABI-compatible
with the system ROCm 7.2.2 runtime, so a symlink inside site-packages
is enough:

```bash
cd /path/to/venv/lib/python3.14/site-packages/bitsandbytes
ln -sf libbitsandbytes_rocm72.so libbitsandbytes_rocm83.so
```

[unverified — from build notes]

## hipBLASLt on gfx1151

The build links hipBLASLt from system ROCm 7.2.2. Notes from inspecting
the Ubuntu `hipblaslt 7.1.1+dfsg` package trees (kept alongside the
build for header/lib reference):

- Library version macros report hipBLASLt **1.1.0**.
- gfx1151 GEMM kernels ship through the **origami** backend
  (`liborigami.a`, `hipblaslt/library/` kernel library in the package).
  If a model's GEMM shapes miss the tuned library on RDNA3.5, expect
  fallback kernels and slower matmuls — visible as vLLM warnings about
  fallback/dequant paths, not as build failures.
- FP8 has no native arithmetic on gfx1151 (RDNA3.5). FP8-weight models
  load but dequantize to BF16/FP16 on the fly; prefer AWQ/GPTQ/NF4
  checkpoints on this silicon.

## Serving

`scripts/vllm-serve.sh` carries the earned runtime environment for
gfx1151:

- `HSA_OVERRIDE_GFX_VERSION=11.5.1` — nightly torch builds predating
  full gfx1151 recognition need the override.
- `HSA_NO_SCRATCH_RECLAIM=1`, `HIP_FORCE_DEV_KERNARG=1`,
  `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` — standard ROCm inference
  hardening from the build notes.
- `AMD_SERIALIZE_KERNEL=3` and `VLLM_ROCM_DISABLE_RDNA3_MOE=1` —
  serialize HIP kernel launches and bypass the native RDNA3 MoE kernel
  to avoid intermittent `hipErrorLaunchFailure` on gfx1151. This costs
  some throughput; it bought stability.
- `--enforce-eager` — required in our deployment (build notes): the V1
  engine's spawn-based workers failed to pickle torch.compile's
  `launcher` function during CUDA-graph warmup
  (`PicklingError: Can't pickle <function launcher>` /
  `module '__mp_main__' has no attribute 'launcher'`). Eager removes
  that code path.

A sanitized systemd unit lives in `systemd/vllm-openai.service` with an
`EnvironmentFile` at `/etc/vllm-openai/env`:

```ini
MODEL=/path/to/your/model
PORT=8001
SERVED_NAME=my-model
```

`OOMScoreAdjust=-500` in the unit kept the server alive through the
memory-pressure spikes of a 76 GiB model load on a shared-memory box.

## Verification checklist (from the build notes)

- `python -c "import vllm; print(vllm.__version__)"` prints the
  `...rocm722` build tag.
- `python -c "import torch; print(torch.version.hip,
  torch.cuda.get_device_properties(0).total_memory/2**30)"` — HIP
  7.13.x runtime, ~103 GiB visible on a 128 GiB Strix Halo box with the
  BIOS VRAM partition used here.
- `patches/patch_vllm.py --check` — both patches present.
- `pip show tilelang` — **not installed**.
- Server answers `GET /v1/models` and a one-line
  `/v1/chat/completions`.
