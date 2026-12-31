"""A thread of our own for the sound: what the Audition board, the shadow, the walks and the player's mixes play through.

Anything with `render(n) -> (n, 2) float32` can be heard. The device asks for its blocks in the thread, a little ahead: what it
holds, `BUFFER_FRAMES`, is also how late a change is heard. The window talks to the thread through queued signals.
"""

from __future__ import annotations

import os
import time
from typing import Protocol

import numpy as np
from PySide6.QtCore import QIODevice, QObject, Qt, QThread, Signal, Slot
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio

from ..audition import SR

SILENT = bool(os.environ.get("HZ441_SILENT"))       # for the tests: everything plays, at its own pace, but nothing is heard
FRAME_BYTES = 8                    # stereo float32
BUFFER_FRAMES = int(0.08 * SR)     # what the device holds: also the delay of a switch
LATENCY = BUFFER_FRAMES / SR       # … in seconds

_asked = -1e9                      # when a device asked for its last block (`time.monotonic`)


def playing() -> bool:
    """Whether any sound comes from here just now: its blocks are made by Python, and come late if Python is busy with something else."""
    return time.monotonic() - _asked < 0.5


class Renders(Protocol):
    def render(self, n: int) -> np.ndarray:
        """The next `n` frames, (n, 2) float32. Called in the audio thread."""


class _Device(QIODevice):
    """What the audio sink reads: blocks rendered by the mixer on demand."""

    def __init__(self, mixer: Renders):
        super().__init__()
        self.mixer = mixer

    def readData(self, maxlen: int) -> bytes:  # noqa: N802 - Qt API
        global _asked
        _asked = time.monotonic()
        n = maxlen // FRAME_BYTES
        return self.mixer.render(n).tobytes() if n > 0 else b""

    def writeData(self, _data) -> int:  # noqa: N802
        return -1

    def bytesAvailable(self) -> int:  # noqa: N802
        return (1 << 20) + super().bytesAvailable()

    def isSequential(self) -> bool:  # noqa: N802
        return True


class _Worker(QObject):
    """Lives in the audio thread: owns the sink and the device."""

    def __init__(self, mixer: Renders):
        super().__init__()
        self.mixer = mixer
        self.sink: QAudioSink | None = None
        self.device: _Device | None = None
        self.volume = 0.8

    @Slot()
    def play(self) -> None:
        if self.sink is None:
            fmt = QAudioFormat()
            fmt.setSampleRate(SR)
            fmt.setChannelCount(2)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
            self.sink = QAudioSink(QMediaDevices.defaultAudioOutput(), fmt)
            self.sink.setBufferSize(BUFFER_FRAMES * FRAME_BYTES)
            self.set_volume(self.volume)
            self.device = _Device(self.mixer)
            self.device.open(QIODevice.OpenModeFlag.ReadOnly)
            self.sink.start(self.device)
        elif self.sink.state() == QtAudio.State.SuspendedState:
            self.sink.resume()

    @Slot()
    def pause(self) -> None:
        if self.sink is not None:
            self.sink.suspend()

    @Slot()
    def drop(self) -> None:
        """Throw away what a suspended sink holds: it would be heard first when the sound goes on."""
        if self.sink is not None and self.sink.state() == QtAudio.State.SuspendedState:
            self.stop()                 # (the next `play` makes another)

    @Slot(float)
    def set_volume(self, volume: float) -> None:
        self.volume = volume
        if self.sink is not None:
            self.sink.setVolume(0.0 if SILENT else volume)

    @Slot()
    def stop(self) -> None:
        """Stop and delete the sink here, in its own thread."""
        if self.sink is not None:
            self.sink.stop()
            self.device.close()
            self.sink = self.device = None


class AudioEngine(QObject):
    _play = Signal()
    _pause = Signal()
    _drop = Signal()
    _volume = Signal(float)
    _stop = Signal()

    def __init__(self, mixer: Renders, parent=None, name: str = "audition-audio"):
        super().__init__(parent)
        # Whoever asks first has Qt set up its sound. It has to be the window's thread: if ours does while the window makes its first
        # `QMediaPlayer`, both wait for each other for ever (22 of 120 times).
        QMediaDevices.defaultAudioOutput()
        self._thread = QThread()
        self._thread.setObjectName(name)
        self.worker = _Worker(mixer)
        self.worker.moveToThread(self._thread)
        self._play.connect(self.worker.play)
        self._pause.connect(self.worker.pause)
        self._drop.connect(self.worker.drop)
        self._volume.connect(self.worker.set_volume)
        self._stop.connect(self.worker.stop, Qt.ConnectionType.BlockingQueuedConnection)
        self._thread.start()

    def play(self) -> None:
        self._play.emit()

    def pause(self) -> None:
        self._pause.emit()

    def drop(self) -> None:
        """Paused, and another moment is to come: forget what the device still holds of this one."""
        self._drop.emit()

    def set_volume(self, volume: float) -> None:
        self._volume.emit(float(volume))

    def shutdown(self) -> None:
        if self._thread.isRunning():
            self._stop.emit()          # blocks until the sink is stopped and deleted
            self._thread.quit()
            self._thread.wait(3000)
