"""Batch screen: a cancelled run must not leave the previous run's report up."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from PyQt6.QtCore import QEventLoop, QTimer

from magpy.models.workspace import Workspace
from magpy.screens.batch import BatchScreen


def _run_and_wait(screen: BatchScreen, key: str, in_dir: Path, out_dir: Path, cancel_at=None):
    screen._op_combo.setCurrentIndex(screen._op_combo.findData(key))
    screen._input_edit.setText(str(in_dir))
    screen._output_edit.setText(str(out_dir))
    if cancel_at is not None:
        # Wrap the slot _run() connects, so no progress tick can arrive before the hook.
        on_progress = screen._on_progress

        def cancel_then_show(done, total):
            on_progress(done, total)
            if done == cancel_at:
                screen._cancel()

        screen._on_progress = cancel_then_show
    screen._run()
    worker = screen._worker
    assert worker is not None
    loop = QEventLoop()
    worker.signals.finished.connect(loop.quit)
    QTimer.singleShot(60_000, loop.quit)
    loop.exec()


def test_cancelled_run_clears_previous_report(qapp, tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    sr = 22050
    for i in range(12):
        sf.write(in_dir / f"r{i:02d}.wav", (0.2 * np.random.randn(sr * 2)).astype("float32"), sr)
    screen = BatchScreen(Workspace())

    _run_and_wait(screen, "audio_info", in_dir, tmp_path / "info")
    assert "Operation: audio info" in screen._results.toPlainText()

    _run_and_wait(screen, "index", in_dir, tmp_path / "idx", cancel_at=1)
    text = screen._results.toPlainText()
    assert "audio info" not in text
    assert "Cancelling" in text
    assert not (tmp_path / "idx" / "indices.csv").exists()


def test_cancel_after_last_file_reports_it_finished(qapp, tmp_path):
    emb = tmp_path / "emb"
    emb.mkdir()
    rng = np.random.default_rng(0)
    for i in range(8):
        np.save(emb / f"e{i}.npy", rng.normal(i // 4 * 5, 1, 8).astype("float32"))
    screen = BatchScreen(Workspace())
    screen._op_combo.setCurrentIndex(screen._op_combo.findData("cluster"))
    # Cancel at the last loading tick: clustering runs after it and can't be stopped.
    _run_and_wait(screen, "cluster", emb, tmp_path / "cl", cancel_at=8)
    text = screen._results.toPlainText()
    assert text.startswith("Finished before it could be cancelled.")
    assert "Operation: cluster" in text
