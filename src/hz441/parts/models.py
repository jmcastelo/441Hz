"""The network's files: each at a fixed address, accepted only if its SHA-256 is the expected one."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


class ModelError(RuntimeError):
    """A model file is missing, damaged or could not be downloaded."""


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    size: int           # bytes
    sha256: str
    about: str          # what it is and under which licence, to show before downloading it


SCNET_ABOUT = ("SCNet, by Weinan Tong and others (2024): the network's published weights, under the MIT licence. "
               "It learnt from MUSDB18, a collection of songs for non-commercial use.")
SCNET_ONNX = ModelFile(
    "scnet.onnx",
    "https://huggingface.co/rostrumstudios/scnet/resolve/03ed13573ff7657544aa54579d497eaea0b592e5/scnet.onnx",
    42_769_577, "926c27fe5cf1b16913e1232ca00c94a7c318ef70dad815d48a164e0f86c8957b", SCNET_ABOUT)
SCNET_TORCH = ModelFile(
    "scnet.ckpt",
    "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.6/"
    "scnet_checkpoint_musdb18.ckpt",
    42_434_986, "1bc0d1abb20bfdf966dcd07637bafd03e4bc13653d09ef18bc9b3e342eafe2aa", SCNET_ABOUT)
MEGA53 = ModelFile(
    "mega53.ckpt",
    "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.21/"
    "mvsep_mega_model_bs_roformer_53_stems_v1.ckpt",
    1_368_919_887, "c62820893bbf86d4e734f966bd142d9157cfc8bb8e79e9d8f9ea553f3ff3519f",
    "MVSep Mega 53, a network of the kind of BS-RoFormer (Wei-Tsung Lu and others, 2023), by Roman Solovyev: its published "
    "weights, under the MIT licence by its author's word. What it learnt from is not said.")

TIMEOUT = 30.0      # seconds without an answer before a download is given up
BLOCK = 1 << 18


def is_present(file: ModelFile, folder: str | Path) -> bool:
    """Whether the file is there, whole by its size (its content is checked when it is opened)."""
    path = Path(folder) / file.name
    return path.is_file() and path.stat().st_size == file.size


def checked(file: ModelFile, folder: str | Path) -> Path:
    """The path of a downloaded file, once its content is seen to be the expected one."""
    path = Path(folder) / file.name
    if not path.is_file():
        raise ModelError(f"{file.name} has not been downloaded")
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != file.sha256:
            raise ModelError(f"{file.name} is damaged: download it again")
    return path


def download(file: ModelFile, folder: str | Path, progress: Callable[[int, int], None] | None = None) -> Path:
    """Fetch a file into `folder`, unless it is there already. `progress(bytes done, bytes)` may raise to stop; nothing is
    left behind unless the whole file arrived and is the expected one."""
    folder = Path(folder)
    if is_present(file, folder):
        try:
            return checked(file, folder)
        except ModelError:
            pass                # damaged: fetched again
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"{file.name}.{os.getpid()}.part"
    digest, done = hashlib.sha256(), 0
    try:
        try:
            with urllib.request.urlopen(file.url, timeout=TIMEOUT) as answer, open(partial, "wb") as out:
                while block := answer.read(BLOCK):
                    done += len(block)
                    if done > file.size:
                        break       # not the file expected: no need to fetch the rest
                    out.write(block)
                    digest.update(block)
                    if progress is not None:
                        progress(done, file.size)
        except OSError as exc:      # no connection, no such address, a full disk
            raise ModelError(f"{file.name} could not be downloaded: {exc}") from exc
        if done != file.size or digest.hexdigest() != file.sha256:
            raise ModelError(f"what was downloaded as {file.name} is not the expected file; it was thrown away")
        os.replace(partial, folder / file.name)
    finally:
        partial.unlink(missing_ok=True)
    return folder / file.name
