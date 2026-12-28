"""The file of the network that hears notes (`parts.models` downloads and checks it)."""

from ..parts.models import ModelFile

DETTATO = ModelFile(
    "dettato.safetensors",
    "https://huggingface.co/kobimusic/dettato/resolve/a0d1e354d282c4ed458b83b287065587979b053e/model.safetensors",
    61_227_952, "696d22c5341c6e3df1bdb5670cb7945b65aa36f06811dfa5dfe73dc06cd53be5",
    "Dettato, a network that writes down notes, by KobiMusic (2026): the published weights of its transcriber, under the Apache 2.0 "
    "licence.")
