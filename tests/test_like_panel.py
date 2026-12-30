"""*Like a song…* in the Walks panel (M57): from the button, over the dialog, to a walk that goes by what the song does. The dialog alone:
`test_like_dialog`."""

import dataclasses

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import click, pick, said, wait
from hz441.gui.like_dialog import LikeDialog
from hz441.wishes import Like, Mark, Row, Wishes
from test_gui_walks import in_parts  # noqa: F401 - fixture
from test_like_dialog import click_row, click_tick
from test_mixer import app  # noqa: F401 - fixture
from test_walk_wishes import KEY, ask, new_walk, panel, planned  # noqa: F401 - fixture


def opened(panel) -> LikeDialog:  # noqa: F811
    """The dialog, by its button, once it knows all songs."""
    click(panel.wishes.like)
    dialog, = seen(panel)
    wait(QApplication.instance(), lambda: panel.likes.left == [])
    return dialog


def seen(panel) -> list[LikeDialog]:  # noqa: F811
    return [dialog for dialog in panel.findChildren(LikeDialog) if dialog.isVisible()]


def row_of(dialog, track_id) -> int:
    songs = dialog.list.model.songs
    return next(row for row in range(len(songs)) if songs[dialog.list.found.mapToSource(dialog.list.found.index(row, 0)).row()].track_id == track_id)


def closed(panel) -> None:  # noqa: F811
    dialog, = seen(panel)
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert not seen(panel)


@pytest.mark.slow("a walk planned from the button on")
def test_from_the_button_to_the_walk(panel):  # noqa: F811
    """Marks of what the song does; a walk as long as it, by them, in which it is not heard."""
    ask(panel, KEY)
    dialog, song = opened(panel), panel.song
    assert "takes the place" in dialog.words.text() and len(dialog.list.model.songs) == len(panel.state.embedding.track_ids)
    click_row(dialog.list, row_of(dialog, song))
    click(dialog.go)
    planned(panel)
    panel.pause()
    wishes, route = panel.wishes.wishes, panel.controls.route
    assert wishes.like == Like(song, wishes.like.start) and wishes.row("section") and wishes.row("chords") and wishes.follow == 1.0
    assert route.start_from.currentData() == "fits" and route.length.currentData() == wishes.length and panel.controls.parts.few.value() == 50
    walk = panel.walk
    assert walk.plan.wishes == wishes and walk.seconds == wishes.length and walk.plan.songs() and song not in walk.plan.songs()
    assert panel.wishes.like.text().startswith("Like ") and "a song" not in panel.wishes.like.text() and panel.wishes.clear.isVisible()


@pytest.mark.slow("a walk planned, then others by the same dialog")
def test_its_own_voice_stays(panel):  # noqa: F811
    """What is ticked is remembered, and the song that the walk is like is chosen when one asks again."""
    dialog, song = opened(panel), panel.song
    click_row(dialog.list, row_of(dialog, song))
    click_tick(dialog.keep_ticks.ticks["voice"])
    click(dialog.go)
    planned(panel)
    panel.pause()
    walk = panel.walk
    own = walk.plan.lanes["voice"].pieces
    assert walk.own == ("voice",) and own and {p.track_id for p in own} == {song} and {p.track_id for p in walk.plan.lanes["bass"].pieces} != {song}
    panel.controls.parts.few.setValue(20)
    again = opened(panel)
    assert again.track_id == song and again.keep == ("voice",) and "tempo" not in again.take
    click_tick(again.keep_ticks.ticks["voice"])
    click(again.go)
    planned(panel, was=walk)
    panel.pause()
    assert not panel.walk.own and panel.controls.parts.few.value() == 20            # (what was set by hand stays)


def test_nothing_changes_until_yes(panel):  # noqa: F811
    ask(panel, KEY)
    was = panel.wishes.wishes
    dialog = opened(panel)
    click_row(dialog.list, 0)
    closed(panel)
    assert panel.wishes.wishes == was and panel.walk is None and not panel._planning


def test_a_song_without_sections(panel):  # noqa: F811
    was = panel.wishes.wishes
    panel.likes.written.emit(panel.song, None, 0)
    assert "no sections" in panel.status.text() and panel.wishes.wishes == was and not panel._planning


def test_the_list_is_that_of_a_new_walk(panel):  # noqa: F811
    """The songs that may play now, not those of the walk there is."""
    new_walk(panel, whole=False)
    panel._made.pool = [panel.song]
    dialog = opened(panel)
    assert len(dialog.list.model.songs) == len(panel.state.embedding.track_ids) > 1
    closed(panel)


def test_read_again_by_other_keys(panel):  # noqa: F811
    """How far pieces may be moved says how well a song can be followed."""
    opened(panel)
    closed(panel)
    asked = said(panel.planner.answered)
    opened(panel)
    closed(panel)
    assert not asked
    panel.controls.parts.keys.setValue(panel.controls.parts.keys.value() + 1)
    opened(panel)
    assert asked
    closed(panel)


def test_without_separated_songs(panel, monkeypatch):  # noqa: F811
    monkeypatch.setattr(panel.state.project.parts, "ids", lambda: [])
    click(panel.wishes.like)
    assert not seen(panel) and "separated" in panel.status.text()


@pytest.mark.slow("two walks planned")
def test_a_walk_from_where_the_wishes_fit(panel):  # noqa: F811
    """Also without a song; and from the playing moment if that is chosen."""
    ask(panel, Row("key", (Mark(0, 3),)))
    pick(panel.controls.route.start_from, "fits")
    panel.new_walk()
    assert "where the wishes fit best" in panel.status.text()
    planned(panel)
    panel.pause()
    assert panel.walk.plan.wishes.row("key") and panel.walk.plan.pieces


@pytest.mark.slow("a walk planned and planned again")
def test_plan_again_without_the_song(panel):  # noqa: F811
    """Its voice is not heard any more: nothing of the walk can stay."""
    song = panel.song
    panel.wishes.show_wishes(Wishes((KEY,), 60.0, like=Like(song, 0.0, ("voice",))))
    walk = new_walk(panel, whole=False)
    assert walk.own == ("voice",)
    wishes = dataclasses.replace(panel.wishes.wishes, like=None)
    panel.wishes._by_hand(wishes)
    assert panel.wishes.again.isVisible() and "0:00" in panel.wishes.again.text()
    click(panel.wishes.again)
    planned(panel, was=walk)
    panel.pause()
    assert not panel.walk.own and panel.walk.plan.wishes == wishes
