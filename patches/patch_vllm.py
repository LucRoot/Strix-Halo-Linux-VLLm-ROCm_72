#!/usr/bin/env python3
"""
Idempotent vLLM source patch manager (Strix Halo / gfx1151 ROCm build).

Applies and verifies both required source patches:
1. Pixtral shim — adds fetch_images to MistralCommonImageProcessor
2. Triton W4A16 — fixes qzeros layout mismatch for AutoGPTQ checkpoints

Usage:
    python patch_vllm.py [--check] [--revert] [--vllm-src PATH]

Exit codes:
    0 = all patches applied/verified
    1 = patch missing or revert failed
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path
from typing import NamedTuple


def _vllm_root() -> Path:
    if "VLLM_ROOT" in os.environ:
        return Path(os.environ["VLLM_ROOT"])
    return Path(__file__).resolve().parents[1]


DEFAULT_VLLM_SRC = _vllm_root() / "vllm-src"


class Patch(NamedTuple):
    name: str
    target: Path
    marker: str  # string that indicates patch is present
    apply_fn: callable


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _backup(path: Path) -> Path:
    ts = os.popen("date +%Y%m%d-%H%M%S").read().strip()
    bak = path.parent / f"{path.name}.bak.{ts}"
    shutil.copy2(path, bak)
    return bak


def _check_pixtral(target: Path) -> bool:
    return "def fetch_images" in target.read_text()


def _apply_pixtral(target: Path) -> None:
    content = target.read_text()
    if "def fetch_images" in content:
        return

    method = '''
    def fetch_images(
        self,
        image_url_or_urls: str | list[str] | list[list[str]],
    ):
        """
        Convert a single or a list of urls into the corresponding PIL.Image objects.
        Backward-compatible shim for transformers >= 5.10 which expects this method.
        """
        if isinstance(image_url_or_urls, (list, tuple)):
            return [self.fetch_images(x) for x in image_url_or_urls]
        elif isinstance(image_url_or_urls, str):
            return load_image(image_url_or_urls)
        elif is_valid_image(image_url_or_urls):
            return image_url_or_urls
        else:
            raise TypeError(
                f"only a single or a list of entries is supported but got type={type(image_url_or_urls)}")
'''
    pattern = r"(        return BatchFeature\({\"images\": images_processed}, tensor_type=return_tensors\)\n)"
    replacement = r"\1" + method + "\n"
    new_content, count = re.subn(pattern, replacement, content, count=1)
    if count != 1:
        raise RuntimeError("Could not locate insertion point in pixtral.py")

    # Ensure imports
    if "from transformers.image_utils import ImageInput" in new_content:
        if "is_valid_image" not in new_content or "load_image" not in new_content:
            new_content = new_content.replace(
                "from transformers.image_utils import ImageInput",
                "from transformers.image_utils import ImageInput, is_valid_image, load_image",
            )

    target.write_text(new_content)


def _check_triton_qzeros(target: Path) -> bool:
    content = target.read_text()
    return "kernel_shape = (K // group_size, N // 8)" in content


def _apply_triton_qzeros(target: Path) -> None:
    content = target.read_text()
    if "kernel_shape = (K // group_size, N // 8)" in content:
        return

    old = """        if self.w_zp_name is not None:
            zp = getattr(layer, self.w_zp_name, None)
            if zp is not None:
                # Checkpoint: [N//8, K//G] int32 (N packed at dim 0, K//G at dim 1)
                # Kernel needs: [K//G, N//8] — just transpose
                replace_parameter(
                    layer,
                    self.w_zp_name,
                    torch.nn.Parameter(zp.data.t().contiguous(), requires_grad=False),
                )"""

    new = """        if self.w_zp_name is not None:
            zp = getattr(layer, self.w_zp_name, None)
            if zp is not None:
                K, N = self.config.partition_weight_shape
                group_size = self.config.group_size if self.config.group_size != -1 else K
                kernel_shape = (K // group_size, N // 8)
                checkpoint_shape = (N // 8, K // group_size)
                if zp.data.shape == kernel_shape:
                    # Already in kernel layout (e.g., AutoGPTQ checkpoints)
                    pass
                elif zp.data.shape == checkpoint_shape:
                    # Compressed-tensors checkpoint layout: transpose
                    replace_parameter(
                        layer,
                        self.w_zp_name,
                        torch.nn.Parameter(zp.data.t().contiguous(), requires_grad=False),
                    )
                else:
                    raise ValueError(
                        f"qzeros shape {tuple(zp.data.shape)} does not match "
                        f"expected kernel layout {kernel_shape} or "
                        f"checkpoint layout {checkpoint_shape}"
                    )"""

    if old not in content:
        # Maybe already patched or source changed
        if "kernel_shape = (K // group_size, N // 8)" in content:
            return
        raise RuntimeError("Could not locate insertion point in triton_w4a16.py")

    target.write_text(content.replace(old, new, 1))


def get_patches(vllm_src: Path) -> list[Patch]:
    return [
        Patch(
            name="pixtral_fetch_images",
            target=vllm_src / "vllm/transformers_utils/processors/pixtral.py",
            marker="def fetch_images",
            apply_fn=_apply_pixtral,
        ),
        Patch(
            name="triton_w4a16_qzeros",
            target=vllm_src / "vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py",
            marker="kernel_shape = (K // group_size, N // 8)",
            apply_fn=_apply_triton_qzeros,
        ),
    ]


def status(vllm_src: Path) -> dict[str, bool]:
    results = {}
    for p in get_patches(vllm_src):
        present = p.marker in p.target.read_text()
        results[p.name] = present
    return results


def apply_all(vllm_src: Path, dry_run: bool = False) -> dict[str, bool]:
    results = {}
    for p in get_patches(vllm_src):
        present = p.marker in p.target.read_text()
        if present:
            results[p.name] = True
            continue
        if not dry_run:
            _backup(p.target)
            p.apply_fn(p.target)
        results[p.name] = dry_run
    return results


def revert_all(vllm_src: Path) -> dict[str, bool]:
    results = {}
    for p in get_patches(vllm_src):
        baks = sorted(p.target.parent.glob(f"{p.target.name}.bak.*"), reverse=True)
        if not baks:
            results[p.name] = False
            continue
        shutil.copy2(baks[0], p.target)
        results[p.name] = True
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="vLLM patch manager (gfx1151 ROCm build)")
    parser.add_argument("--vllm-src", type=Path, default=DEFAULT_VLLM_SRC)
    parser.add_argument("--check", action="store_true", help="Only check status")
    parser.add_argument("--revert", action="store_true", help="Revert to latest backup")
    args = parser.parse_args()

    if not args.vllm_src.exists():
        print(f"ERROR: vLLM source not found: {args.vllm_src}")
        return 1

    if args.revert:
        results = revert_all(args.vllm_src)
        for name, ok in results.items():
            print(f"{'OK' if ok else 'FAIL'}  revert {name}")
        return 0 if all(results.values()) else 1

    if args.check:
        results = status(args.vllm_src)
        for name, ok in results.items():
            print(f"{'OK' if ok else 'MISSING'}  {name}")
        return 0 if all(results.values()) else 1

    results = apply_all(args.vllm_src)
    for name, ok in results.items():
        print(f"{'OK' if ok else 'APPLIED'}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
