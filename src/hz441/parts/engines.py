"""What can run the network on this computer."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

from .models import MEGA53, SCNET_ONNX, SCNET_TORCH, ModelFile, checked
from .pair import Pair
from .scnet import Engine

CARD, PROCESSOR = "card", "processor"
MODELS: dict[str, ModelFile] = {CARD: SCNET_TORCH, PROCESSOR: SCNET_ONNX}     # the file each needs


def files(kind: str, instruments: bool = False) -> tuple[ModelFile, ...]:
    """The files that the four parts need or, on a card, the instruments too."""
    return (MODELS[kind], MEGA53) if instruments else (MODELS[kind],)


@dataclass(frozen=True)
class EngineInfo:
    kind: str           # CARD or PROCESSOR
    label: str          # what it runs on, for people


def card_name() -> str | None:
    """The graphics card PyTorch can use, if there is one. (Loads PyTorch, which takes a second or two.)"""
    if find_spec("torch") is None:
        return None
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:       # a broken installation or driver: as if there were none
        return None


def available() -> list[EngineInfo]:
    """The engines this Python can run, the fastest first; empty if none is installed."""
    found = []
    if (card := card_name()) is not None:
        found.append(EngineInfo(CARD, card))
    if find_spec("onnxruntime") is not None:
        found.append(EngineInfo(PROCESSOR, "the processor"))
    return found


def open_engine(kind: str, models: str | Path, threads: int = 1) -> Engine:
    """The network loaded and ready, its file checked first. `threads` for the processor."""
    path = checked(MODELS[kind], models)
    if kind == CARD:
        from .torch_engine import TorchEngine

        return TorchEngine(path)
    from .onnx_engine import OnnxEngine

    return OnnxEngine(path, threads)


def open_pair(models: str | Path) -> Pair:
    """SCNet and Mega 53 on the graphics card, for the instruments too."""
    many = checked(MEGA53, models)          # first, as the one more likely missing
    four = open_engine(CARD, models)
    from .mega import Mega

    return Pair(four, Mega(many))
