"""*Like a song…*, the dialog (`hz441.gui.like_dialog`, M57): the list of songs, what is taken over and what the song plays itself. What is known
of the songs is `test_like_songs`; from the button to the walk, `test_like_panel`."""

from math import nan

import pytest
import shiboken6
from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from helpers import click, said
from hz441.gui.like_dialog import A_LINE, SAID, KeepTicks, LikeDialog, TakeTicks
from hz441.gui.like_list import AT_LEAST, GOOD, LENGTH, SECTIONS, SONG, WELL, LikeList
from hz441.gui.like_songs import LikeSong
from hz441.gui.wish_paint import letter_colour
from hz441.like_song import TAKES
from hz441.parts import PARTS
from test_mixer import app  # noqa: F401 - fixture

NAMES = {"drums": "Drums", "bass": "Bass", "rest": "Harmony", "voice": "Tune"}


def song(track_id, title, well, artist="Somebody", seconds=100.0, passages=(("A", 50.0), ("B", 50.0))):
    return LikeSong(track_id, artist, title, seconds, well, passages)


SONGS = [song(1, "Moon", 0.6, seconds=59.6), song(2, "Creep", 0.8, "Radiohead", 239.0), song(3, "Air", nan, ""), song(4, "Zebra moon", 0.71, seconds=300.0)]


@pytest.fixture
def shown(app):  # noqa: F811
    """The list, on the (off-screen) screen."""
    made = LikeList()
    made.show_songs(SONGS)
    made.resize(900, 400)
    made.show()
    made.said, made.got = said(made.chosen), said(made.taken)
    QApplication.processEvents()
    yield made
    shiboken6.delete(made)


def told(shown, column=SONG) -> list:
    return [shown.found.index(row, column).data() for row in range(shown.found.rowCount())]


def spot(shown, row, column=SONG) -> QPoint:
    return shown.table.visualRect(shown.found.index(row, column)).center()


def click_row(shown, row, column=SONG):
    QTest.mouseClick(shown.table.viewport(), Qt.MouseButton.LeftButton, pos=spot(shown, row, column))


def double_click(shown, row):
    """As a hand does it: the second click counts double."""
    at = shown.table.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, spot(shown, row)
    QTest.mouseClick(*at)
    QTest.mouseDClick(*at)


def click_tick(box):
    QTest.mouseClick(box, Qt.MouseButton.LeftButton, pos=QPoint(8, box.height() // 2))


# --- the list ---------------------------------------------------------------------------------------------


def test_the_best_first(shown):
    """What has no chords comes last, and says so."""
    assert told(shown) == ["Radiohead – Creep", "Somebody – Zebra moon", "Somebody – Moon", "Air"]
    assert told(shown, WELL) == ["80 %", "71 %", "60 %", "no chords"] and told(shown, LENGTH) == ["3:59", "5:00", "1:00", "1:40"]


def test_the_table_can_be_read(shown):
    """What there is, is seen; numbers stand to the right, and a tip says what the columns are about."""
    assert shown.search.isVisible() and shown.any.isVisible() and shown.table.isVisible() and shown.table.width() > 800
    sides = [shown.found.index(0, column).data(Qt.ItemDataRole.TextAlignmentRole) for column in (SONG, WELL, LENGTH, SECTIONS)]
    assert sides[0] is None is sides[3] and all(side & Qt.AlignmentFlag.AlignRight for side in sides[1:3])
    header = [shown.found.headerData(column, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole) for column in range(4)]
    assert [bool(tip) for tip in header] == [False, True, False, True] and shown.found.headerData(WELL, Qt.Orientation.Horizontal, Qt.ItemDataRole.FontRole) is None
    assert shown.found.headerData(WELL, Qt.Orientation.Horizontal) == "Can be followed"


@pytest.mark.parametrize("column, first", [(SONG, "Air"), (LENGTH, "Somebody – Moon"), (WELL, "Air")])
def test_sorted_by_a_click_on_a_heading(shown, column, first):
    header = shown.table.horizontalHeader()
    at = QPoint(header.sectionViewportPosition(column) + 20, header.height() // 2)
    QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=at)
    assert told(shown)[0] == first
    QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=at)
    assert told(shown)[-1] == first


def test_a_song_is_chosen_with_a_click(shown):
    assert shown.track_id == -1
    click_row(shown, 1)
    click_row(shown, 2, SECTIONS)
    assert shown.said == [4, 1] and shown.track_id == 1 and not shown.got


def test_one_song_at_a_time(shown):
    click_row(shown, 1)
    QTest.mouseClick(shown.table.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, spot(shown, 2))
    assert len(shown.table.selectionModel().selectedRows()) == 1 and shown.track_id == 1


def test_a_double_click_takes_it(shown):
    double_click(shown, 0)
    assert shown.track_id == 2 and shown.got == [2]


@pytest.mark.parametrize("typed, found", [("MOON", [4, 1]), ("moon some", [4, 1]), ("moon z", [4]), ("creep radio", [2]), ("nobody", []), ("", [2, 4, 1, 3])])
def test_the_search(shown, typed, found):
    """Every word, in any order, of who and what."""
    click(shown.search)
    QTest.keyClicks(shown.search, typed)
    assert [SONGS[shown.found.mapToSource(shown.found.index(row, 0)).row()].track_id for row in range(shown.found.rowCount())] == found


def test_what_the_search_leaves_stays_chosen(shown):
    """What it hides is not chosen any more, nor is another in its place."""
    click_row(shown, 1)
    QTest.keyClicks(shown.search, "moon")
    assert shown.track_id == 4
    QTest.keyClicks(shown.search, " some")
    assert shown.track_id == 4 and shown.found.rowCount() == 2
    shown.search.setText("creep")
    assert shown.track_id == -1 and shown.said[-1] == -1 and shown.found.rowCount() == 1


def test_more_songs_find_their_places(shown):
    """What was chosen stays chosen."""
    click_row(shown, 0)
    shown.show_songs([*SONGS, song(5, "Best", 0.9)])
    assert told(shown)[0] == "Somebody – Best" and shown.track_id == 2 and set(shown.said) == {2}
    shown.show_songs([song(6, "Other", 0.5)])
    assert told(shown) == ["Somebody – Other"] and shown.track_id == -1
    shown.show_songs([])
    assert told(shown) == [] and not shown.any.isEnabled()


def test_a_song_that_the_search_hides_is_found(shown):
    QTest.keyClicks(shown.search, "creep")
    assert shown.choose(1) and shown.track_id == 1 and shown.search.text() == "" and not shown.choose(77) and shown.track_id == 1


def test_any_good_one(shown):
    """Among so few all are good enough, but for one without chords; and never the same twice running."""
    seen = []
    for _ in range(40):
        click(shown.any)
        seen.append(shown.track_id)
    assert set(seen) == {1, 2, 4} and all(a != b for a, b in zip(seen, seen[1:]))


def test_any_good_one_of_many(shown):
    good, bad = [song(k, "Good", GOOD) for k in range(AT_LEAST + 2)], [song(100 + k, "Bad", GOOD - 0.01) for k in range(50)]
    shown.show_songs([*bad, *good])
    seen = set()
    for _ in range(300):
        shown.choose_any()
        seen.add(shown.track_id)
    assert seen == set(range(AT_LEAST + 2))                     # (all that are good, also if they are more)
    shown.show_songs(bad)
    for _ in range(100):
        shown.choose_any()
        seen.add(shown.track_id)
    assert len([tid for tid in seen if tid >= 100]) == AT_LEAST


def test_nothing_good_there(shown):
    shown.show_songs([song(3, "Air", nan)])
    click(shown.any)
    assert shown.track_id == -1


def test_its_sections_are_drawn(shown):
    """Each as wide as it lasts, in the colour of its letter; over the whole column, however long the song."""
    shown.show_songs([song(1, "Moon", 0.9, passages=(("A", 30.0), ("B", 60.0), ("A", 30.0))), song(2, "Long", 0.5, passages=(("C", 900.0),))])
    QApplication.processEvents()
    picture = shown.table.viewport().grab().toImage()
    for row, letters in ((0, "ABBA"), (1, "CCCC")):
        box = shown.table.visualRect(shown.found.index(row, SECTIONS))
        for k, letter in enumerate(letters):
            at = QPoint(box.left() + int(box.width() * (0.06 + 0.25 * k + (0.1 if k in (1, 3) else 0))), box.top() + 6)
            assert QColor(picture.pixel(at * picture.devicePixelRatio())).rgb() == QColor(letter_colour(letter)).rgb(), (row, k)
    assert shown.found.index(0, SECTIONS).data(Qt.ItemDataRole.ToolTipRole) == "A B A" and shown.found.index(0, SONG).data(Qt.ItemDataRole.ToolTipRole) == "Somebody – Moon"
    assert shown.found.index(0, WELL).data(Qt.ItemDataRole.ToolTipRole) is None


# --- what is taken over -------------------------------------------------------------------------------------


@pytest.fixture
def ticks(app):  # noqa: F811
    made = TakeTicks()
    made.show()
    yield made
    shiboken6.delete(made)


def test_all_but_the_instruments_at_first(ticks):
    assert set(ticks.ticks) == set(TAKES) == set(SAID) and ticks.take == tuple(name for name in TAKES if name != "who")


def test_a_tick_taken_off(ticks):
    click_tick(ticks.ticks["chords"])
    click_tick(ticks.ticks["who"])
    assert ticks.take == tuple(name for name in TAKES if name != "chords")


@pytest.mark.parametrize("keep, hidden", [((), set()), (("voice",), {"tempo"}), (("rest",), {"tempo", "chords", "key"}), (PARTS, {"tempo", "chords", "key"})])
def test_what_the_song_brings_along_is_not_asked_for(ticks, keep, hidden):
    """It is not there, and does not act; and leaves no hole."""
    ticks.apply(PARTS)
    ticks.apply(keep)
    assert {name for name, box in ticks.ticks.items() if box.isHidden()} == hidden and not hidden & set(ticks.take)
    places = sorted(ticks.grid.getItemPosition(k)[:2] for k in range(ticks.grid.count()))
    assert places == [divmod(k, A_LINE) for k in range(len(TAKES) - len(hidden))]


def test_the_ticks_are_remembered(app):  # noqa: F811
    first, second = TakeTicks(), KeepTicks(NAMES)
    first.ticks["busy"].click()
    second.ticks["voice"].click()
    assert "busy" not in TakeTicks().take and KeepTicks(NAMES).keep == ("voice",)
    second.ticks["voice"].click()


def test_the_lanes_have_the_walks_names(app):  # noqa: F811
    made = KeepTicks(NAMES)
    assert {lane: box.text() for lane, box in made.ticks.items()} == NAMES and made.keep == ()


# --- the dialog -----------------------------------------------------------------------------------------------


class Known(QObject):
    """What `LikeSongs` tells."""
    changed = Signal()

    def __init__(self, songs=(), left=None):
        super().__init__()
        self.songs, self.left, self.looked = list(songs), left, []

    def begin(self):
        self.looked.append(True)

    def rest(self):
        self.looked.append(False)


@pytest.fixture
def dialog(app):  # noqa: F811
    made = []

    def show(*songs, left=(), **changes):
        made.append(LikeDialog(Known(songs, None if left is None else list(left)), NAMES, **changes))
        made[-1].show()
        QApplication.processEvents()
        made[-1].yes, made[-1].no = said(made[-1].accepted), said(made[-1].rejected)
        return made[-1]
    yield show
    for one in made:
        shiboken6.delete(one)


def test_all_of_it_is_seen(dialog):
    """From the top down, none over another."""
    asks = dialog(*SONGS, left=(7,))
    places = [part.geometry() for part in (asks.words, asks.list, asks.known, asks.take_ticks, asks.keep_ticks, asks.buttons)]
    assert all(a.bottom() < b.top() for a, b in zip(places, places[1:])) and asks.rect().contains(places[-1])
    ticks = [*asks.take_ticks.ticks.values(), *asks.keep_ticks.ticks.values()]
    assert all(box.isVisible() and box.width() >= box.sizeHint().width() for box in ticks)


def test_from_a_song_to_yes(dialog):
    asks = dialog(*SONGS)
    assert not asks.go.isEnabled() and asks.songs.looked == [True]
    click_row(asks.list, 0)
    assert asks.go.isEnabled() and asks.track_id == 2 and asks.take == tuple(name for name in TAKES if name != "who") and asks.keep == ()
    click(asks.go)
    assert len(asks.yes) == 1 and not asks.isVisible() and asks.songs.looked == [True, False] and asks.track_id == 2


def test_one_yes_is_one(dialog):
    """A double click, or Enter in the list, which is the button's."""
    asks = dialog(*SONGS)
    double_click(asks.list, 1)
    assert len(asks.yes) == 1 and asks.track_id == 4
    asks = dialog(*SONGS)
    click_row(asks.list, 1)
    QTest.keyClick(asks.list.table, Qt.Key.Key_Return)
    assert len(asks.yes) == 1 and asks.track_id == 4


def test_enter_in_the_search_chooses_nothing(dialog):
    asks = dialog(*SONGS)
    click_row(asks.list, 0)
    QTest.keyClicks(asks.list.search, "moon")                   # (which hides the one that was chosen)
    QTest.keyClick(asks.list.search, Qt.Key.Key_Return)
    assert asks.isVisible() and not asks.yes and asks.track_id == -1


def test_no(dialog):
    asks = dialog(*SONGS)
    QTest.keyClick(asks, Qt.Key.Key_Escape)
    assert len(asks.no) == 1 and not asks.yes and asks.songs.looked == [True, False]


def test_what_it_plays_itself_brings_its_own_along(dialog):
    asks = dialog(*SONGS)
    click_tick(asks.keep_ticks.ticks["rest"])
    assert asks.keep == ("rest",) and asks.take == ("section", "loudness", "rests", "busy", "ending")
    assert asks.take_ticks.ticks["chords"].isHidden() and asks.take_ticks.ticks["chords"].isChecked()
    click_tick(asks.keep_ticks.ticks["rest"])
    assert {"chords", "key", "tempo"} <= set(asks.take)


@pytest.mark.parametrize("left, songs, words", [(None, (), "Reading the songs…"), ((7, 8), SONGS, "4 of 6 songs so far"), ((), (), "None of the walk's songs")])
def test_how_many_are_known(dialog, left, songs, words):
    asks = dialog(*songs, left=left)
    assert asks.known.isVisible() and words in asks.known.text()


def test_more_become_known(dialog):
    asks = dialog(*SONGS[:2], left=(3, 4))
    click_row(asks.list, 1)
    asks.songs.songs, asks.songs.left = SONGS, []
    asks.songs.changed.emit()
    assert asks.known.isHidden() and asks.list.found.rowCount() == 4 and asks.track_id == 1 and asks.go.isEnabled()


def test_the_song_it_is_like_already(dialog):
    """Chosen as soon as it is known; only once."""
    asks = dialog(*SONGS[:2], left=(3, 4), now=4)
    assert asks.track_id == -1
    asks.songs.songs = SONGS
    asks.songs.changed.emit()
    assert asks.track_id == 4
    click_row(asks.list, 0)
    asks.songs.changed.emit()
    assert asks.track_id == 2


def test_it_says_that_there_are_wishes_already(dialog):
    assert "takes the place" in dialog(replaces=True).words.text() and "takes the place" not in dialog().words.text()


def test_closed_and_gone_it_hears_nothing(dialog, app, gone_wrong):  # noqa: F811
    asks = dialog(*SONGS)
    songs = asks.songs
    asks.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    asks.setParent(None)
    click_row(asks.list, 0)
    click(asks.go)
    QApplication.sendPostedEvents(None, 52)                     # (QEvent.DeferredDelete)
    assert not shiboken6.isValid(asks)
    songs.changed.emit()
    assert not gone_wrong
