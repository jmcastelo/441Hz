"""The files of the chord networks (`parts.models` downloads and checks them)."""

from ..parts.models import ModelFile

BTC = ModelFile(
    "btc_model_best.pth",
    "https://raw.githubusercontent.com/ptnghia-j/ChordMini/2cc7c740e3b5ea2e0b74bbd314b1c1583e4193d8/"
    "checkpoints/btc_model_best.pth",
    35_942_692, "e0a12ca6d881f81e01dfb459b4836ec7dac8d8f87b0170a412b5807256b3a1fc",
    "BTC, a network for chords by Jonggwon Park and others (2019), as trained by the ChordMini project: "
    "its published weights, under the MIT licence.")
TSUMUGI = ModelFile(
    "tsumugi-chords.safetensors",
    "https://huggingface.co/anime-song/Tsumugi-Chords/resolve/a6731e1eea7353773188421702ff67049a84ce7a/"
    "chord-model.safetensors",
    67_647_992, "6b62daef6d164ca433486abdda1b74a5e513c48297a4f57e0e19fdf536c0ee0a",
    "Tsumugi-Chords, a network for chords by anime-song (2026): its published weights, under the "
    "CC BY-NC 4.0 licence, which allows non-commercial use only.")
