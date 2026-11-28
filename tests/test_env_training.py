"""Tests for the env_io and training service seams (incl. review-found fixes)."""

from __future__ import annotations

import os

import pytest

from magpy.services import apply_to_environ, read_env, write_env
from magpy.services import training as T


def test_env_roundtrip_omits_empty(tmp_path):
    p = tmp_path / "magpy.env"
    write_env(p, {"XC_API_KEY": "abc", "EBIRD_API_KEY": "", "HF_TOKEN": "tok val"})
    assert read_env(p) == {"XC_API_KEY": "abc", "HF_TOKEN": "tok val"}


def test_apply_to_environ_sets_and_unsets(monkeypatch):
    # Clearing a key must remove it from the live environment, not leave it stale.
    monkeypatch.setenv("XC_API_KEY", "oldkey")
    apply_to_environ({"XC_API_KEY": "", "EBIRD_API_KEY": "newkey"})
    assert "XC_API_KEY" not in os.environ
    assert os.environ["EBIRD_API_KEY"] == "newkey"


def test_run_training_filters_unknown_kwargs(monkeypatch):
    seen = {}

    def fake_train_ast(**kw):
        seen.clear()
        seen.update(kw)
        return type(
            "R", (), {"model_path": "m", "epochs": 1, "final_accuracy": None, "final_loss": None}
        )()

    monkeypatch.setattr(T, "train_ast", fake_train_ast)
    T.run_training("ds", "dir", {"num_train_epochs": 3, "bogus": 1})
    assert "bogus" not in seen
    assert seen["num_train_epochs"] == 3
    assert seen["train_dataset"] == "ds" and seen["training_dir"] == "dir"


def test_run_training_disables_load_best_for_incompatible_strategies(monkeypatch):
    seen = {}

    def fake_train_ast(**kw):
        seen.clear()
        seen.update(kw)
        return type(
            "R", (), {"model_path": "m", "epochs": 1, "final_accuracy": None, "final_loss": None}
        )()

    monkeypatch.setattr(T, "train_ast", fake_train_ast)
    # Compatible: leave train_ast's default (True) alone.
    T.run_training("ds", "dir", {"eval_strategy": "epoch", "save_strategy": "epoch"})
    assert "load_best_model_at_end" not in seen
    # Incompatible: force False so TrainingArguments won't raise after the download.
    T.run_training("ds", "dir", {"eval_strategy": "no", "save_strategy": "epoch"})
    assert seen["load_best_model_at_end"] is False


class _FakeEngine:
    def __init__(self, model_path):
        self.model_path = model_path
        self.calls = []

    def predict_topk(self, path, *, top_k):
        self.calls.append((path, top_k))
        return type(
            "R",
            (),
            {
                "predicted_label": "frog",
                "confidence": 0.7,
                "top_k_labels": ["frog", "bird", "insect"][:top_k],
                "top_k_scores": [0.7, 0.2, 0.1][:top_k],
            },
        )()


def test_predict_audio_returns_the_ranked_classes(monkeypatch, tmp_path):
    # predict_file() ranks nothing, which left the Predict tab's top-k list empty.
    engines = []

    def make(model_path):
        engines.append(_FakeEngine(model_path))
        return engines[-1]

    monkeypatch.setattr(T, "ASTInference", make)
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"")
    out = T.predict_audio(str(wav), "some/model", top_k=3)
    assert engines[0].model_path == "some/model"
    assert engines[0].calls == [(str(wav), 3)]
    assert out.predicted_label == "frog"
    assert out.top_k == [("frog", 0.7), ("bird", 0.2), ("insect", 0.1)]


def test_predict_audio_missing_file_fails_before_loading_a_model(monkeypatch, tmp_path):
    monkeypatch.setattr(T, "ASTInference", lambda **_: pytest.fail("model loaded"))
    with pytest.raises(T.NotFoundError):
        T.predict_audio(str(tmp_path / "missing.wav"))
