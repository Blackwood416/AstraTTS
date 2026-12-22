"""Minimal pure-Python safetensors writer fallback.

The bundled Windows converter runtime ships torch/onnx/numpy but may not include
the optional ``safetensors`` wheel.  The converter scripts only need to *write*
safetensors files, so this module implements the standard safetensors container
format (8-byte little-endian header length + JSON header + raw tensor data) with
the same ``save_file(tensors, path, metadata=...)`` signature used by
``safetensors.numpy.save_file`` / ``safetensors.torch.save_file``.

It is intentionally write-only and dependency-free; when the real ``safetensors``
package is installed, the converter scripts keep preferring it.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_DTYPE_BY_KIND = {
    ("f", 4): "F32",
    ("f", 2): "F16",
    ("f", 8): "F64",
    ("i", 1): "I8",
    ("i", 2): "I16",
    ("i", 4): "I32",
    ("i", 8): "I64",
    ("u", 1): "U8",
    ("u", 2): "U16",
    ("u", 4): "U32",
    ("u", 8): "U64",
    ("b", 1): "BOOL",
}


def _to_numpy(value: Any) -> np.ndarray:
    # torch.Tensor: avoid importing torch when not needed.
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.detach().cpu()
        if hasattr(value, "contiguous"):
            value = value.contiguous()
        value = value.numpy()
    arr = np.asarray(value)
    if arr.dtype.byteorder == ">":
        arr = arr.astype(arr.dtype.newbyteorder("<"))
    return np.ascontiguousarray(arr)


def _dtype_name(dtype: np.dtype) -> str:
    if dtype == np.bool_:
        return "BOOL"
    kind = dtype.kind
    size = dtype.itemsize
    name = _DTYPE_BY_KIND.get((kind, size))
    if name is None:
        raise TypeError(f"unsupported safetensors dtype: {dtype}")
    return name


def save_file(tensors: Mapping[str, Any], filename: str | Path, metadata: Mapping[str, str] | None = None) -> None:
    """Write ``tensors`` to a safetensors file (pure Python fallback)."""
    arrays: list[tuple[str, np.ndarray]] = []
    for name in sorted(tensors.keys()):
        arrays.append((str(name), _to_numpy(tensors[name])))

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    for name, arr in arrays:
        data = arr.tobytes(order="C")
        header[name] = {
            "dtype": _dtype_name(arr.dtype),
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)

    raw_header = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(raw_header)) % 8
    raw_header += b" " * pad

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)
        for _, arr in arrays:
            f.write(arr.tobytes(order="C"))
