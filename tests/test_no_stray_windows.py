"""Making a part of the window opens no window. A control that is shown before it has a parent is one for a moment: it flashes on the screen
and closes the menu or the form that is open."""

import shiboken6
import pytest

import test_score
from hz441.mix import LEAD

app, state = test_score.app, test_score.state


@pytest.fixture
def opened(app):
    """The kinds of the windows that open."""
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QWidget

    class Watch(QObject):
        def eventFilter(self, thing, event):  # noqa: N802 - Qt API
            if event.type() == QEvent.Type.Show and isinstance(thing, QWidget) and thing.isWindow():
                opened.append(type(thing).__name__)
            return False

    opened, watch = [], Watch()
    app.installEventFilter(watch)
    yield opened
    app.removeEventFilter(watch)


def test_they_are_noticed(app, opened):
    from PySide6.QtWidgets import QLabel

    label = QLabel()
    label.setVisible(True)
    label.close()
    assert opened == ["QLabel"]


def test_a_3d_view(state, opened):
    """Also with the controls of its lines, which show only for some of them."""
    from hz441.gui import app as _program       # noqa: F401 - keeps the drawing library from a thread of its own
    from hz441.gui.space_view import SpaceView

    view = SpaceView(state)
    assert not view.span.isHidden() and not view.others.isHidden() and not opened
    view.close()
    shiboken6.delete(view)


def test_the_sliders_with_whoever_leads(app, opened):
    from hz441.gui.mixer_rows import MixerRows

    rows = MixerRows()
    rows.show_rows((LEAD, "voice", "piano"))
    assert not rows.line.isHidden() and not opened
    rows.close()


def test_the_work_while_a_job_runs(app, state, opened):
    import threading

    from hz441.gui.jobs import JobRunner
    from hz441.gui.work_bar import WorkBar
    from helpers import wait

    jobs, go = JobRunner(state.project), threading.Event()
    jobs.submit("Long", lambda *_: go.wait(10))
    bar = WorkBar(jobs)
    assert not bar.progress.isHidden() and not opened
    go.set()
    wait(app, lambda: not jobs.busy)
    jobs.shutdown(), bar.close(), shiboken6.delete(bar)
