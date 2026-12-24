"""The numbers of a trained network, out of the two kinds of files the chord networks come in.

A PyTorch checkpoint is a pickle, and opening a pickle can run whatever its author put in it. Here one is read with
everything refused but dictionaries and arrays of numbers, and without PyTorch.
"""

from __future__ import annotations

import json
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

_STORAGES = {"DoubleStorage": "<f8", "FloatStorage": "<f4", "HalfStorage": "<f2", "LongStorage": "<i8",
             "IntStorage": "<i4", "BoolStorage": "?"}
_TENSORS = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "BOOL": "?"}


class _Plain(pickle.Unpickler):
    def __init__(self, file, archive: zipfile.ZipFile, folder: str):
        super().__init__(file)
        self._archive, self._folder, self._read = archive, folder, {}

    def find_class(self, module: str, name: str):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _array
        if module == "torch" and name in _STORAGES:
            return _STORAGES[name]
        raise pickle.UnpicklingError(f"a file of weights must not hold {module}.{name}")

    def persistent_load(self, pid):
        _, kind, key, _, count = pid        # ("storage", type, name in the archive, device, numbers)
        if key not in self._read:
            data = self._archive.read(f"{self._folder}/data/{key}")
            self._read[key] = np.frombuffer(data, kind, count)
        return self._read[key]


def _array(storage: np.ndarray, offset: int, shape: tuple, strides: tuple, *_) -> np.ndarray:
    """A tensor out of the numbers it lies in. (`ndarray` refuses a shape that reaches outside them.)"""
    size = storage.itemsize
    return np.ndarray(shape, storage.dtype, storage, offset * size, tuple(s * size for s in strides)).copy()


def read_checkpoint(path: str | Path) -> dict:
    """What a PyTorch checkpoint holds (`torch.save`, since version 1.6), its tensors as arrays."""
    with zipfile.ZipFile(path) as archive:
        pickled = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        folder = pickled.removesuffix("/data.pkl")
        with archive.open(pickled) as f:
            return _Plain(f, archive, folder).load()


def read_safetensors(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The arrays of a safetensors file, by name, and its notes. (The file: the length of a header in JSON, the header,
    the numbers.)"""
    data = Path(path).read_bytes()
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    notes = header.pop("__metadata__", {})
    arrays = {}
    for name, about in header.items():
        first, last = about["data_offsets"]
        arrays[name] = np.frombuffer(data[start + first:start + last], _TENSORS[about["dtype"]]).reshape(about["shape"])
    return arrays, notes
