"""Unit tests for src/model_store.py (ENF5, ENF8, ENF9). These define the expected behavior."""
from datetime import datetime, timedelta, timezone

import pytest

from src import model_store as ms
from src.model_store import ModelMeta

FEATURES = ["sma_short", "sma_long", "rsi", "volatility", "ret_1", "ret_5"]
NOW = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)


def make_meta(symbol="AAPL", age_days=1.0, version="1.5.2", features=None):
    return ModelMeta(
        symbol=symbol,
        trained_at=(NOW - timedelta(days=age_days)).isoformat(),
        data_end_date="2026-11-28",
        sklearn_version=version,
        features=list(features if features is not None else FEATURES),
        accuracy=0.54,
        baseline=0.52,
        random_state=42,
    )


@pytest.fixture(autouse=True)
def fixed_sklearn_version(monkeypatch):
    monkeypatch.setattr(ms, "current_sklearn_version", lambda: "1.5.2")


# --- save / load -----------------------------------------------------------
def test_save_then_load_roundtrip(tmp_path):
    model = {"weights": [1, 2, 3]}
    assert ms.save("AAPL", model, make_meta(), models_dir=tmp_path) is True
    loaded = ms.load("AAPL", models_dir=tmp_path)
    assert loaded is not None
    m, meta = loaded
    assert m == model
    assert meta == make_meta()
    assert (tmp_path / "AAPL.joblib").exists() and (tmp_path / "AAPL.json").exists()


def test_save_creates_missing_folder(tmp_path):
    target = tmp_path / "nested" / "models"
    assert ms.save("BTC-USD", {"a": 1}, make_meta("BTC-USD"), models_dir=target) is True
    assert (target / "BTC-USD.joblib").exists()


def test_load_absent_returns_none(tmp_path):
    assert ms.load("AAPL", models_dir=tmp_path) is None


def test_load_corrupt_joblib_returns_none(tmp_path):
    ms.save("AAPL", {"a": 1}, make_meta(), models_dir=tmp_path)
    (tmp_path / "AAPL.joblib").write_bytes(b"this is not a joblib file")
    assert ms.load("AAPL", models_dir=tmp_path) is None


def test_load_corrupt_or_malformed_json_returns_none(tmp_path):
    ms.save("AAPL", {"a": 1}, make_meta(), models_dir=tmp_path)
    (tmp_path / "AAPL.json").write_text("{not json", encoding="utf-8")
    assert ms.load("AAPL", models_dir=tmp_path) is None
    (tmp_path / "AAPL.json").write_text('{"symbol": "AAPL"}', encoding="utf-8")  # missing keys
    assert ms.load("AAPL", models_dir=tmp_path) is None


def test_load_with_one_file_missing_returns_none(tmp_path):
    ms.save("AAPL", {"a": 1}, make_meta(), models_dir=tmp_path)
    (tmp_path / "AAPL.json").unlink()
    assert ms.load("AAPL", models_dir=tmp_path) is None


# --- atomicity / failure handling -----------------------------------------
def test_no_temp_files_left_after_save(tmp_path):
    ms.save("AAPL", {"a": 1}, make_meta(), models_dir=tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["AAPL.joblib", "AAPL.json"]


def test_failed_save_keeps_previous_model_and_leaves_no_temp(tmp_path):
    ms.save("AAPL", {"v": 1}, make_meta(), models_dir=tmp_path)
    unpicklable = lambda x: x  # noqa: E731  (lambdas cannot be pickled)
    assert ms.save("AAPL", unpicklable, make_meta(), models_dir=tmp_path) is False
    m, _ = ms.load("AAPL", models_dir=tmp_path)
    assert m == {"v": 1}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["AAPL.joblib", "AAPL.json"]


def test_unwritable_location_returns_false_without_raising(tmp_path):
    blocker = tmp_path / "not_a_folder"
    blocker.write_text("I am a file, so nothing can be created below me")
    assert ms.save("AAPL", {"a": 1}, make_meta(), models_dir=blocker / "models") is False


# --- security --------------------------------------------------------------
@pytest.mark.parametrize("bad", ["../evil", "a/b", "..", "", "x" * 50, "a b"])
def test_invalid_symbols_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        ms.save(bad, {"a": 1}, make_meta(), models_dir=tmp_path)
    with pytest.raises(ValueError):
        ms.load(bad, models_dir=tmp_path)


# --- validity rules (RG10, RG11) -------------------------------------------
def test_fresh_model_is_valid():
    assert ms.is_valid(make_meta(age_days=1), FEATURES, 7, now=NOW)


def test_expired_model_is_invalid():
    assert not ms.is_valid(make_meta(age_days=8), FEATURES, 7, now=NOW)
    assert not ms.is_valid(make_meta(age_days=7), FEATURES, 7, now=NOW)  # boundary: >= 7 expires


def test_sklearn_version_mismatch_is_invalid():
    assert not ms.is_valid(make_meta(version="1.4.0"), FEATURES, 7, now=NOW)


def test_feature_list_change_or_reorder_is_invalid():
    assert not ms.is_valid(make_meta(), FEATURES + ["extra"], 7, now=NOW)
    assert not ms.is_valid(make_meta(), list(reversed(FEATURES)), 7, now=NOW)


def test_naive_and_unparsable_dates():
    meta = make_meta(age_days=1)
    meta.trained_at = (NOW - timedelta(days=1)).replace(tzinfo=None).isoformat()
    assert ms.is_valid(meta, FEATURES, 7, now=NOW)          # naive -> treated as UTC
    meta.trained_at = "yesterday-ish"
    assert not ms.is_valid(meta, FEATURES, 7, now=NOW)


# --- delete ----------------------------------------------------------------
def test_delete_removes_both_files_and_is_idempotent(tmp_path):
    ms.save("AAPL", {"a": 1}, make_meta(), models_dir=tmp_path)
    ms.delete("AAPL", models_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []
    ms.delete("AAPL", models_dir=tmp_path)   # no error
