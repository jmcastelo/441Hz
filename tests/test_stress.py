"""What the stress run (`stress.py`) reads from its processes. The run itself is started by hand."""

import json

import stress


def test_what_a_process_said(tmp_path):
    """One window closed well, one with an error, and one in which the process ended."""
    out = tmp_path / "out"
    stories = [json.dumps({"plays": what}) for what in ("song", "mix", "walk")]
    out.write_text("\n".join(["Something of a library", stories[0], json.dumps({"errors": [], "foreign": 2}),
                              stories[1], json.dumps({"errors": ["ValueError: no (a.py:3, f)\nTraceback\n"], "foreign": 1}), stories[2]]))
    closed, wrong, foreign, last = stress.read(out)
    assert (closed, foreign, last) == (2, 3, stories[2])
    assert wrong == [f"ValueError: no (a.py:3, f)\nTraceback\n    after {stories[1]}"]


def test_a_process_that_said_nothing(tmp_path):
    (tmp_path / "out").write_text("")
    assert stress.read(tmp_path / "out") == (0, [], 0, "")


def test_every_panel_is_one_of_the_window():
    from hz441.gui.layout import LAYOUTS

    known = json.dumps(LAYOUTS, default=str)
    assert all(f'"{name}"' in known for name in stress.PANELS)
