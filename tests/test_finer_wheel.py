"""The band wheel from the notes that Dettato heard (M56, step 5): the places in which they start (`analysis.band_wheel.starts_of`), its
rings, and the tick *Finer notes* where it is drawn, large and small."""

import numpy as np
import pytest
from test_parts import save_with_instruments

import test_band_wheel
from hz441.analysis import band_wheel as BW
from hz441.audio import load_audio
from hz441.features.beats import LEAD
from hz441.features.hits import PLACES, beat_hits, place_edges
from hz441.features.part_notes import HITS, STARTS
from hz441.parts import SAMPLE_RATE
from test_band_wheel import BEAT, LOUD, SILENT, folded, legend, ring_of
from test_finer_score import rows

app, state, song, picture, view = (getattr(test_band_wheel, name) for name in ("app", "state", "song", "picture", "view"))
C2, C4, E4, G4 = 36, 60, 64, 67
PLACE = BEAT / PLACES
TIMES, EACH = 1 + BEAT * np.arange(8), np.full(8, BEAT)


# --- where they start ----------------------------------------------------------------------------


def places(part, *notes):
    """[(beat, place)] in which these notes of a part start."""
    return [tuple(x) for x in np.argwhere(BW.starts_of(part, rows(*notes), TIMES, EACH)).tolist()]


def test_the_edges_of_the_places():
    """A place is centred on its tick, and there are none of no beats."""
    edges = place_edges(TIMES, EACH)
    assert len(edges) == 8 * PLACES + 1 and np.allclose(np.diff(edges), PLACE) and np.isclose(edges[0], 1 - PLACE / 2)
    assert len(place_edges(TIMES[:0], EACH[:0])) == 0 and beat_hits(np.ones(9), 22050, TIMES[:0], EACH[:0]).shape == (0, 3, PLACES)


@pytest.mark.parametrize("part, early", [("piano", 0.015), ("bass", 0.015), ("violins", 0.015), ("voice", 0.0)])
def test_a_note_with_the_drums_is_on_the_beat(part, early):
    """A beat starts a little before its hit. Dettato's note begins a little before the hit that is heard with it, but for a singer's."""
    hit = TIMES[2] + LEAD
    assert places(part, (C4, hit - early, 9)) == [(2, 0)]
    for off in (-0.45, 0.45):
        assert places(part, (C4, hit - early + off * PLACE, 9)) == [(2, 0)]
    assert places(part, (C4, hit - early - 0.55 * PLACE, 9)) == [(1, 11)] and places(part, (C4, hit - early + 0.55 * PLACE, 9)) == [(2, 1)]


def test_only_the_starts_that_count():
    """A chord starts once; not what is hardly sure, nor what starts before the song's beats or after them."""
    at = TIMES + LEAD - BW.LATER
    assert places("piano", (C4, at[1], 9), (E4, at[1], 9), (G4, at[3] + BEAT / 2, 9, 0.3), (C4, at[4], 9, 0.2)) == [(1, 0), (3, 6)]
    assert places("piano", (C4, at[0], 9), (C4, at[-1] + BEAT - PLACE, 9)) == [(0, 0), (7, 11)]
    assert places("piano", (C4, 0.1, 9), (C4, at[-1] + BEAT, 9), (C4, 30, 31)) == [] == places("piano")
    assert places("voice", (C4, at[1], at[3], 0.9), (E4, at[2], at[3], 0.4)) == places("voice", (C4, at[1], at[3], 0.9))     # one at a time


# --- its rings -----------------------------------------------------------------------------------


def wheel(heard, n=32):
    """A bass that rises on every beat, and is softer from the third bar on; the piano is not heard at all."""
    w, starts = folded(n), {name: np.zeros((n, PLACES)) for name in ("bass", "piano", "violins")}
    starts["bass"][:, 0], starts["piano"][:, 3], starts["violins"][:, 5] = 6, 6, 0.1
    levels = {name: np.full(n, LOUD) for name in ("bass", "piano", "violins", "drums")}
    levels["violins"][:16] = SILENT
    return BW.band_wheel(w, levels, starts, np.zeros((n, 3, PLACES)), heard)


def test_a_ring_says_in_how_many_bars_a_note_starts():
    """And no more: it is not beside the part's own strongest. The others have the rings they had."""
    of = np.zeros((32, PLACES))
    of[::4, 6] = of[1:4 * 2:4, 0] = 1                                # in every bar half a beat after 1; on 2 in the first two of eight
    bw, before = wheel({"violins": of, "bass": of}), wheel(None)
    bass = ring_of(bw, "Bass")
    assert np.flatnonzero(bass.average).tolist() == [6, PLACES] and np.allclose(bass.average[[6, PLACES]], [1, 0.25])
    assert bw.finer and bass.finer and not ring_of(bw, "Piano").finer and not ring_of(bw, "Kick").finer and not before.finer
    np.testing.assert_array_equal(ring_of(bw, "Piano").bars, ring_of(before, "Piano").bars)
    violins = ring_of(bw, "Violins")
    assert violins.glow[6] == 1 and np.isnan(violins.bars[:4]).all() and ring_of(before, "Violins").glow.max() < 0.3


# --- of a song -----------------------------------------------------------------------------------


@pytest.fixture
def separate(state, song):
    """The song separated, with percussion and a saxophone, and read: everybody starts notes on the beat."""
    x = load_audio(state.project.tracks()[song].path, SAMPLE_RATE, stereo=True)
    parts = state.project.parts
    save_with_instruments(parts, song, x, ("percussion", "saxophone"))
    n = len(state.embedding.times[state.embedding.rows(song)])
    starts = np.zeros((n, PLACES), np.uint8)
    starts[:, 0] = 90
    names = ("bass", "rest", "voice", "percussion", "saxophone", "left")
    parts.save_notes(song, state.project.cfg.key, {HITS: np.zeros((n, 3, PLACES), np.float32)} | {f"{name}_{STARTS}": starts for name in names})
    state.partsChanged.emit()
    state.partNotesRead.emit()
    return parts


def hear(state, tid, *names):
    """Dettato hears a note half a beat after each beat in these parts."""
    r = state.embedding.rows(tid)
    at = (state.embedding.times[r] + state.embedding.durations[r] / 2).tolist()
    state.project.parts.save_played(tid, {name: rows(*((C2 if name == "bass" else C4, t, t + 0.1) for t in at)) for name in names})
    state.notesHeard.emit()


ALL = "bass", "voice", "rest", "percussion", "saxophone"


def strongest(bw):
    """{ring: at which place of a beat it is strongest}, but for the silent drums."""
    return {ring.name: int(ring.average.reshape(-1, PLACES).mean(axis=0).argmax()) for ring in bw.rings if ring.part != "drums"}


def test_the_finer_notes_of_a_song(state, song, separate):
    """All of its parts but what is struck, once they are heard and if they are wanted."""
    from hz441.gui.picture_data import PictureData

    data = PictureData(state)
    on_the_beat = {"Bass": 0, "Voice": 0, "Percussion": 0, "Saxophone": 0}
    assert strongest(data.band_wheel(song)) == on_the_beat and not data.band_wheel(song).finer
    hear(state, song, *ALL)
    assert strongest(data.band_wheel(song)) == {"Bass": 6, "Voice": 6, "Percussion": 0, "Saxophone": 6}
    assert strongest(data.band_wheel(song, finer=False)) == on_the_beat
    assert strongest(data.band_wheel(song, 3, 1)) == strongest(data.band_wheel(song))
    hear(state, song, "bass")                                       # the notes of the others cannot be read
    assert strongest(data.band_wheel(song)) == on_the_beat | {"Bass": 6}


def test_the_tick(state, song, separate, picture):
    """There once the notes are heard, and with this picture only; the wheel is drawn again, and says whose notes they are."""
    from hz441.gui.picture_options import OptionsRow, PortraitOptions

    options, view = picture.options, picture.view()
    row = OptionsRow(options)
    assert options.finer.parent() is row
    options.refresh("band", small=False)
    picture.put(view, song)
    assert options.finer.isHidden() and not view.drawn.finer and "Notes read by 441Hz" in picture.key().notes
    hear(state, song, *ALL)
    assert not options.finer.isHidden() and options.finer.isChecked() and view.drawn.finer and "Notes read by Dettato" in picture.key().notes
    told = []
    picture.changed.connect(lambda: told.append(True))
    options.finer.click()
    assert not view.drawn.finer and not options.finer.isHidden() and told
    assert PortraitOptions().finer.isChecked()                      # that of the tune is another
    options.refresh("wheel", small=False)
    assert options.finer.isHidden()
    options.refresh("band", small=False)
    assert not options.finer.isHidden()
    picture.forget(view)
    options.look_again()
    assert options.finer.isHidden()
    row.deleteLater()


def test_the_herbarium(state, song, separate, picture):
    """There the tick stands for all the songs of the space, whichever was shown large."""
    options = picture.options
    options.refresh("band", small=True)
    assert options.finer.isHidden()
    hear(state, song, *ALL)
    make, _ = picture.thumbnail()
    assert not options.finer.isHidden() and make(song).finer
    options.finer.setChecked(False)
    assert not picture.thumbnail()[0](song).finer


def test_the_legend_says_who_read_them(view):
    """In the wheel's own corner."""
    view.set_legend(True)
    assert any(text == "Notes read by 441Hz" for _, text in legend(view))
    ring_of(view.band, "Bass").finer = True
    view._redraw()
    assert any(text == "Notes read by Dettato" for _, text in legend(view))
