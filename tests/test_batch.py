"""Tests for the batch service seam.

The audio batch ops are fully exercisable on synthetic wavs, and cluster on
synthetic .npy embeddings, so these run them for real and assert outputs. Model
ops (need downloads) are only checked for spec wiring.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from magpy.services import BATCH_OPS, BatchOutcome, run_batch_op


@pytest.fixture
def audio_dir(tmp_path: Path) -> Path:
    d = tmp_path / "in"
    d.mkdir()
    sr = 22050
    for i in range(3):
        t = np.linspace(0, 1, sr, endpoint=False)
        sf.write(
            d / f"tone{i}.wav",
            (0.3 * np.sin(2 * np.pi * (440 + 110 * i) * t)).astype("float32"),
            sr,
        )
    return d


def test_batch_ops_catalogue_is_complete():
    keys = {op.key for op in BATCH_OPS}
    # the full bioamla `batch` group
    assert {
        "audio_info",
        "audio_convert",
        "audio_resample",
        "audio_normalize",
        "audio_trim",
        "audio_filter",
        "audio_denoise",
        "audio_segment",
        "audio_visualize",
        "detect_energy",
        "detect_ribbit",
        "detect_peaks",
        "detect_accelerating",
        "index",
        "models_predict",
        "models_embed",
        "cluster",
    } == keys


def test_max_workers_only_on_supporting_ops():
    # The crash-trap guard: no op exposes a max_workers field unless it declares support.
    for op in BATCH_OPS:
        has_workers_field = any(p.name == "max_workers" for p in op.params)
        assert has_workers_field == op.supports_max_workers, op.key


def test_index_reports_progress(audio_dir, tmp_path):
    ticks = []
    out = tmp_path / "out"
    outcome = run_batch_op(
        "index", audio_dir, out, {"recursive": True}, on_progress=lambda d, t: ticks.append((d, t))
    )
    assert isinstance(outcome, BatchOutcome)
    assert outcome.total == 3 and outcome.successful == 3
    assert ticks and ticks[-1] == (3, 3)
    header = (out / "indices.csv").read_text().splitlines()[0].split(",")
    assert {"aci", "adi", "aei", "bio", "ndsi", "h_spectral", "h_temporal"} <= set(header)


def test_info_writes_csv(audio_dir, tmp_path):
    out = tmp_path / "info"
    outcome = run_batch_op("audio_info", audio_dir, out, {"max_workers": 2})
    assert outcome.successful == 3
    assert outcome.output_files == [str(out / "audio_info.csv")]
    rows = (out / "audio_info.csv").read_text().splitlines()
    assert len(rows) == 4  # header + one row per file


def test_segment_names_clips_and_fails_short_files(audio_dir, tmp_path):
    out = tmp_path / "seg"
    outcome = run_batch_op("audio_segment", audio_dir, out, {"duration": 0.4, "overlap": 0.0})
    assert outcome.total == 3 and outcome.successful == 3
    # 1 s files in 0.4 s clips: two full clips each, the short tail left out.
    assert sorted(p.name for p in out.glob("tone0_*")) == ["tone0_seg0000.wav", "tone0_seg0001.wav"]
    too_long = run_batch_op("audio_segment", audio_dir, tmp_path / "seg2", {"duration": 2.0})
    assert too_long.failed == 3 and too_long.errors


class _Cancelled(Exception):
    pass


@pytest.mark.parametrize("op_key", ["audio_info", "index", "audio_segment"])
def test_raising_from_progress_cancels(op_key, audio_dir, tmp_path):
    # The Worker cancels by raising from on_progress; bioamla must let it through.
    def cancel_after_first(done, total):
        if done >= 1:
            raise _Cancelled

    with pytest.raises(_Cancelled):
        run_batch_op(
            op_key, audio_dir, tmp_path / "c", {"duration": 0.4}, on_progress=cancel_after_first
        )


def test_resample_writes_outputs(audio_dir, tmp_path):
    out = tmp_path / "rs"
    outcome = run_batch_op(
        "audio_resample", audio_dir, out, {"target_sample_rate": 16000, "max_workers": 1}
    )
    assert outcome.successful == 3
    assert len(list(out.glob("*.wav"))) == 3


def test_filter_requires_a_cutoff(audio_dir, tmp_path):
    # No cutoff set -> the processor builder raises (surfaced as a failed run).
    with pytest.raises(ValueError):
        run_batch_op("audio_filter", audio_dir, tmp_path / "f", {"order": 5})


def test_detect_reports_progress_and_output(audio_dir, tmp_path):
    ticks = []
    out = tmp_path / "d"
    outcome = run_batch_op(
        "detect_energy",
        audio_dir,
        out,
        {"low_freq": 500.0, "high_freq": 5000.0, "threshold_db": -30.0, "max_workers": 1},
        on_progress=lambda d, t: ticks.append((d, t)),
    )
    assert outcome.total == 3
    assert ticks and ticks[-1] == (3, 3)
    # Reports the real output (detections_<method>.json from metadata), not the
    # input paths bioamla leaves in BatchResult.output_files.
    assert outcome.output_files and outcome.output_files[0].endswith("detections_energy.json")
    assert "detections" in outcome.message


def test_cluster_reports_progress(tmp_path):
    emb = tmp_path / "emb"
    emb.mkdir()
    rng = np.random.default_rng(0)
    for i in range(8):
        np.save(emb / f"e{i}.npy", rng.normal(i // 4 * 5, 1, 8).astype("float32"))
    ticks = []
    outcome = run_batch_op(
        "cluster",
        emb,
        tmp_path / "cl",
        {"method": "kmeans", "n_clusters": 2},
        on_progress=lambda d, t: ticks.append((d, t)),
    )
    assert outcome.successful == 8
    assert ticks and ticks[-1] == (8, 8)


def test_unknown_op_raises():
    with pytest.raises(ValueError):
        run_batch_op("nope", ".", ".", {})
