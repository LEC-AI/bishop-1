"""Load local inference weights without deserializing Python objects."""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

from safetensors import safe_open

CONFIG = Path(__file__).resolve().parent / "config"
WEIGHTS = Path(os.environ.get("BISHOP_WEIGHTS_DIR", "weights"))
NAMES = {
    "classification": "Bishop-1_cls.safetensors",
    "regression": "Bishop-1_reg.safetensors",
}
LAYOUT_ID = "single-head-v1"
_LEGACY_LAYOUT = "bd785b251bd7c3a55f6fbcc3e46850ea"
# Only the previous 1,965-slot layout used a fixed position for each output branch.
# Classifiers omit the bin edges and the last nine slots. Regressors omit the eleven class slots.
_LEGACY_SLOTS = {
    "classification": (slice(1, 1956),),
    "regression": (slice(0, 1921), slice(1932, 1965)),
}


class WeightBundle(NamedTuple):
    """The task determines which decoder is constructed during strict loading."""

    task: str
    tensors: list


def read_bundle(path, kind):
    """Read only the requested task's tensors, including from earlier dual-head files."""
    path = Path(path)
    if path.suffix != ".safetensors" or kind not in NAMES:
        raise ValueError("Expected a supported task and a local .safetensors file.")
    with safe_open(str(path), framework="pt", device="cpu") as source:
        keys = sorted(source.keys())
        if keys != [f"{index:04d}" for index in range(len(keys))]:
            raise ValueError("Invalid tensor identifiers.")
        metadata = source.metadata()
        if metadata == {"task": kind, "layout": _LEGACY_LAYOUT}:
            if len(keys) != 1965:
                raise ValueError("Invalid tensor count in legacy weights.")
            keys = [key for span in _LEGACY_SLOTS[kind] for key in keys[span]]
        elif metadata != {"task": kind, "layout": LAYOUT_ID}:
            raise ValueError(f"Expected {kind} weights. Check the selected file.")
        return WeightBundle(kind, [source.get_tensor(key) for key in keys])
