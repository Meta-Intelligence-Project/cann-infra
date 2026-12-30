"""Zero-modification Ascend C++ acceleration plugin for Causal-WAM-Veomni.

Keep package top-level free of eager `torch` imports so `.pth` / `sitecustomize.py`
autoloading adds zero startup overhead to unrelated Python scripts.
"""

from __future__ import annotations


def is_ascendc_enabled() -> bool:
    from .ops import is_ascendc_enabled as _is_enabled

    return _is_enabled()


def patch_veomni() -> None:
    from .patch_veomni import patch_veomni as _patch

    _patch()


__all__ = ["is_ascendc_enabled", "patch_veomni"]
