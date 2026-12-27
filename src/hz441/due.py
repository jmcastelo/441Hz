"""What a saved space needs to hold the songs of its selection: nothing, some songs placed in it as it is, or a new fit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

WORTH = 0.1         # with more than this share of its songs changed since, a new fit is worth it (How it works, Spaces)


@dataclass(frozen=True)
class Due:
    fit: bool = False               # nothing can be placed in it: it has to be fitted again
    place: tuple[int, ...] = ()     # the songs to place: those it lacks, and those that were analysed again since it was saved
    late: int = 0                   # the songs that it was not fitted on, with those to place
    gone: int = 0                   # those that it was fitted on, but that are not in the selection any more
    fitted: int = 0                 # how many it was fitted on

    @property
    def worth_fitting(self) -> bool:
        return self.late + self.gone > WORTH * self.fitted


def space_due(wanted: Sequence[int], analysed: Mapping[int, float], held: Mapping[int, bool], since: float) -> Due:
    """`wanted`: the songs of the selection; `analysed`: when each was; `held`: those of the space, and whether each was placed in it
    after it was fitted; `since`: the last analysis that the space knows of. Songs that it holds but that are set aside are placed
    anew too when they were analysed again: `since` could not tell it any more once they are back."""
    want = set(wanted)
    place = want - held.keys() | {t for t in held if analysed.get(t, 0.0) > since}
    fitted_on = {t for t, placed in held.items() if not placed}
    return Due(place=tuple(sorted(place)), late=len(want - fitted_on | want & place), gone=len(fitted_on - want), fitted=len(fitted_on))


__all__ = ["Due", "WORTH", "space_due"]
