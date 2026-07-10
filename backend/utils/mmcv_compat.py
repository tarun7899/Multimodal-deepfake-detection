"""Compatibility shims for FakeFormer when using mmcv-lite on Windows."""
from __future__ import annotations

import sys
import types
from typing import Any

_APPLIED = False


def apply_mmcv_compat() -> None:
    """Patch mmcv-lite exports expected by FakeFormer and mmcv submodules."""
    global _APPLIED
    if _APPLIED:
        return

    import mmcv
    import mmcv.cnn as mmcv_cnn
    import mmcv.utils as mmcv_utils
    from mmengine.logging import MMLogger, print_log
    from mmengine.model import BaseModule
    from mmengine.registry import Registry, build_from_cfg
    from mmengine.utils import digit_version
    from mmengine.utils.dl_utils import TORCH_VERSION

    def _to_2tuple(value: Any) -> tuple[Any, ...]:
        if isinstance(value, tuple):
            return value
        return (value, value)

    mmcv.print_log = print_log  # type: ignore[attr-defined]

    utils_exports = {
        "TORCH_VERSION": TORCH_VERSION,
        "digit_version": digit_version,
        "get_logger": MMLogger.get_instance,
        "Registry": Registry,
        "build_from_cfg": build_from_cfg,
        "to_2tuple": _to_2tuple,
        "print_log": print_log,
    }
    for name, value in utils_exports.items():
        if not hasattr(mmcv_utils, name):
            setattr(mmcv_utils, name, value)

    runner = sys.modules.get("mmcv.runner")
    if runner is None:
        runner = types.ModuleType("mmcv.runner")
        sys.modules["mmcv.runner"] = runner

    runner.BaseModule = BaseModule
    runner._load_checkpoint = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    runner.auto_fp16 = lambda *args, **kwargs: (lambda fn: fn)  # type: ignore[attr-defined]

    base_module = sys.modules.get("mmcv.runner.base_module")
    if base_module is None:
        base_module = types.ModuleType("mmcv.runner.base_module")
        sys.modules["mmcv.runner.base_module"] = base_module
    base_module.BaseModule = BaseModule

    if not hasattr(mmcv_cnn, "constant_init") or not hasattr(mmcv_cnn, "trunc_normal_init"):
        from mmcv.cnn.utils.weight_init import (
            caffe2_xavier_init,
            constant_init,
            kaiming_init,
            normal_init,
            trunc_normal_init,
            uniform_init,
            xavier_init,
        )

        for name, value in {
            "constant_init": constant_init,
            "trunc_normal_init": trunc_normal_init,
            "normal_init": normal_init,
            "kaiming_init": kaiming_init,
            "xavier_init": xavier_init,
            "uniform_init": uniform_init,
            "caffe2_xavier_init": caffe2_xavier_init,
        }.items():
            if not hasattr(mmcv_cnn, name):
                setattr(mmcv_cnn, name, value)

    _APPLIED = True
