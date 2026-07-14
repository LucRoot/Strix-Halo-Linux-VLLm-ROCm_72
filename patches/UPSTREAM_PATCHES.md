# vLLM source patches applied on top of upstream `c9c1540e61`

Two local patches were required on top of upstream vLLM main
(commit `c9c1540e61`, 2026-07-01) for this stack. `patch_vllm.py`
applies, verifies, and reverts them idempotently; it timestamps a
backup next to each file it touches.

```bash
python3 patches/patch_vllm.py --vllm-src "$VLLM_SRC"          # apply
python3 patches/patch_vllm.py --vllm-src "$VLLM_SRC" --check  # verify only
python3 patches/patch_vllm.py --vllm-src "$VLLM_SRC" --revert # roll back
```

## 1. `pixtral_fetch_images` — `vllm/transformers_utils/processors/pixtral.py`

Symptom: multimodal models on the Mistral/Pixtral processor path crash
when a request carries no images, because transformers >= 5.10 calls a
`fetch_images` method that vLLM's `MistralCommonImageProcessor` shim
does not implement.

Fix: add a backward-compatible `fetch_images` that accepts a single URL,
a list of URLs, or already-decoded image objects, and recurses over
lists. Inserted after the `BatchFeature` return in the processor and
backed by `transformers.image_utils.is_valid_image` / `load_image`
imports. Marker string: `def fetch_images`.

## 2. `triton_w4a16_qzeros` — `vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py`

Symptom: AutoGPTQ Int4 checkpoints fail to load on ROCm with a qzeros
(zero-point) shape mismatch. vLLM's loader assumed one packed layout
(`[N//8, K//G]`, transposed at load), but AutoGPTQ checkpoints already
ship the kernel layout (`[K//G, N//8]`), so the unconditional transpose
scrambled the zero points.

Fix: compare the checkpoint qzeros shape against both the kernel layout
and the compressed-tensors checkpoint layout. If it already matches the
kernel layout, keep it as-is; if it matches the checkpoint layout,
transpose; anything else raises a descriptive `ValueError` instead of
silently corrupting weights. Marker string:
`kernel_shape = (K // group_size, N // 8)`.

## Why carry patches instead of forking

Both fixes are small, localized, and easy to re-apply after a
`git pull` of upstream vLLM. Re-run `patch_vllm.py --check` after every
upstream sync; if the insertion point moved upstream, the script fails
loudly instead of half-applying.
