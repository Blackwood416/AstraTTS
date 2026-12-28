"""Safe PyTorch checkpoint loader shared by AstraTTS converter scripts.

Always loads checkpoints with ``weights_only=True`` and an explicit safe-globals
allowlist by default.  Supports in-memory ``PK`` zip-header patching for legacy
GPT-SoVITS checkpoints while still enforcing ``weights_only=True``.  Falling back
to ``weights_only=False`` requires an explicit CLI-only ``allow_unsafe_pickle=True``
opt-in that the Web Admin converter endpoint never passes.
"""
from __future__ import annotations

import contextlib
import logging
import os
from io import BytesIO
from typing import Any, Sequence


@contextlib.contextmanager
def _safe_globals_context(torch_mod: Any, safe_globals: Sequence[Any]):
    items = [g for g in safe_globals if g is not None]
    if not items:
        yield
        return
    serialization = getattr(torch_mod, "serialization", None)
    safe_globals_fn = getattr(serialization, "safe_globals", None)
    if callable(safe_globals_fn):
        with safe_globals_fn(items):
            yield
        return
    yield


def _load_once(
    torch_mod: Any,
    target: Any,
    *,
    map_location: str,
    weights_only: bool,
    safe_globals: Sequence[Any],
) -> Any:
    if weights_only:
        with _safe_globals_context(torch_mod, safe_globals):
            return torch_mod.load(target, map_location=map_location, weights_only=True)
    return torch_mod.load(target, map_location=map_location, weights_only=False)


def safe_torch_load(
    path: str | os.PathLike[str],
    *,
    map_location: str = "cpu",
    allow_unsafe_pickle: bool = False,
    patch_pk_header: bool = True,
    safe_globals: Sequence[Any] = (),
    logger_obj: logging.Logger | None = None,
    desc: str = "checkpoint",
) -> Any:
    """Load a PyTorch checkpoint safely with ``weights_only=True`` by default."""
    import torch

    def _warn(msg: str, *args: Any) -> None:
        if logger_obj is not None:
            logger_obj.warning(msg, *args)

    def _error(msg: str, *args: Any) -> None:
        if logger_obj is not None:
            logger_obj.error(msg, *args)

    def _make_target() -> Any:
        if not patch_pk_header:
            return path
        with open(path, "rb") as fh:
            header = fh.read(2)
            if header != b"PK":
                _warn("Missing 'PK' zip header in %s. Attempting in-memory patch...", desc)
                data = b"PK" + header + fh.read()
                return BytesIO(data)
        return path

    target = _make_target()
    try:
        return _load_once(
            torch,
            target,
            map_location=map_location,
            weights_only=True,
            safe_globals=safe_globals,
        )
    except Exception:
        if not allow_unsafe_pickle:
            _error(
                "Safe checkpoint load (weights_only=True) failed for %s. "
                "Refusing unsafe pickle deserialization; pass --allow-unsafe-pickle on CLI only for trusted legacy checkpoints.",
                desc,
            )
            raise
        _warn(
            "Safe checkpoint load failed for %s; retrying with weights_only=False because --allow-unsafe-pickle was explicitly enabled.",
            desc,
        )
        # Re-create BytesIO buffer if the first attempt consumed it.
        if isinstance(target, BytesIO):
            target.seek(0)
        return _load_once(
            torch,
            target,
            map_location=map_location,
            weights_only=False,
            safe_globals=(),
        )
