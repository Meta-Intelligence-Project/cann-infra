"""Lightweight sys.meta_path post-import hook for zero-code-modification activation.

Does NOT eagerly import torch or veomni at Python startup. Only triggers when Python
actually imports one of the four target Causal-Cosmos3 modules.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys

TARGET_MODULES = frozenset(
    {
        "veomni.models.diffusers.causal_cosmos3.cosmos3_core.attention",
        "veomni.models.diffusers.causal_cosmos3.cosmos3_core.layers",
        "veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer",
        "veomni.models.diffusers.causal_cosmos3.cosmos3_core.vae",
    }
)


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, fullname: str):
        self._orig = orig_loader
        self._fullname = fullname

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        if os.environ.get("CAUSAL_WAM_ASCENDC", "1") not in ("0", "false", "False", ""):
            from .patch_veomni import patch_module

            patch_module(self._fullname, module)

    def __getattr__(self, name):
        return getattr(self._orig, name)


class _VeomniAscendCFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if self._in_find or fullname not in TARGET_MODULES:
            return None
        if os.environ.get("CAUSAL_WAM_ASCENDC", "1") in ("0", "false", "False", ""):
            return None
        self._in_find = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _PostImportLoader(spec.loader, fullname)
                    return spec
        finally:
            self._in_find = False
        return None


_INSTALLED = False


def install_import_hook() -> bool:
    """Register the lazy post-import hook once per Python process."""
    global _INSTALLED
    if _INSTALLED:
        return False
    _INSTALLED = True

    # Patch any target module that was already imported prior to hook registration.
    already_loaded = [m for m in TARGET_MODULES if m in sys.modules]
    if already_loaded and os.environ.get("CAUSAL_WAM_ASCENDC", "1") not in ("0", "false", "False", ""):
        from .patch_veomni import patch_module

        for fullname in already_loaded:
            patch_module(fullname, sys.modules[fullname])

    sys.meta_path.insert(0, _VeomniAscendCFinder())
    return True
