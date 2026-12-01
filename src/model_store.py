"""Persistence of trained models in `models/` (EF15, EF16, EF17; ENF8, ENF9; RG10, RG11, RG15).

This is the ONLY module allowed to read or write the `models/` folder.
Layout: one pair of files per asset: `SYMBOL.joblib` (model) and `SYMBOL.json` (metadata).

Security (ENF9): `joblib.load` can execute code, so we only ever load files this app wrote
itself in `models/`. Symbols are validated before building any path (no path traversal).
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import sklearn

DEFAULT_MODELS_DIR: Path = Path(__file__).resolve().parent.parent / "models"
SYMBOL_REGEX: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._-]{1,20}$")


def _validate_symbol(symbol: str) -> None:
    """Validate asset symbol to prevent path traversal and malformed filenames (ENF9)."""
    if (
        not isinstance(symbol, str)
        or not SYMBOL_REGEX.fullmatch(symbol)
        or ".." in symbol
        or symbol in {".", ".."}
    ):
        raise ValueError(f"Invalid symbol: {symbol!r}")


@dataclass
class ModelMeta:
    """Metadata stored next to a model (see the JSON example in docs/SPEC.md section 7).

    trained_at: ISO-8601 string, timezone-aware UTC (e.g. "2026-11-29T10:00:00+00:00").
    data_end_date: last date of the training data, "YYYY-MM-DD".
    test_start_date: first date of the chronological test split, "YYYY-MM-DD" ("" for legacy files).
    """

    symbol: str
    trained_at: str
    data_end_date: str
    sklearn_version: str
    features: list[str] = field(default_factory=list)
    accuracy: float = 0.0
    baseline: float = 0.0
    random_state: int = 42
    test_start_date: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelMeta":
        """Build from a dict; raises (KeyError/TypeError/ValueError) if malformed."""
        cleaned = dict(data)
        if cleaned.get("test_start_date") is None and "test_start_date" in cleaned:
            cleaned["test_start_date"] = ""
        return cls(**cleaned)


def current_sklearn_version() -> str:
    """Return the installed scikit-learn version string (monkeypatched in tests)."""
    return sklearn.__version__


def save(symbol: str, model: Any, meta: ModelMeta, models_dir: Path | None = None) -> bool:
    """Atomically save model + metadata. Returns True on success, False on failure (RG15).

    Requirements:
    - `models_dir` defaults to DEFAULT_MODELS_DIR; create it if missing.
    - Validate `symbol` against ^[A-Za-z0-9._-]{1,20}$ and reject anything else with ValueError
      (e.g. "../evil", "a/b"). This ValueError is the ONLY exception `save` may raise.
    - Atomic write (ENF8): dump to a temporary file in the SAME folder, then `os.replace`.
      Do this for both files. No `.tmp` leftovers after success or failure.
    - Any OSError / pickling error -> clean up temp files, leave existing files untouched,
      return False. Never raise to the caller (the analysis must continue, RG15).
    """
    _validate_symbol(symbol)

    if models_dir is None:
        models_dir = DEFAULT_MODELS_DIR

    temp_joblib: Path | None = None
    temp_json: Path | None = None

    try:
        models_dir.mkdir(parents=True, exist_ok=True)

        token = uuid.uuid4().hex
        temp_joblib = models_dir / f"{symbol}_{token}.joblib.tmp"
        temp_json = models_dir / f"{symbol}_{token}.json.tmp"

        joblib.dump(model, temp_joblib)
        temp_json.write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")

        dest_joblib = models_dir / f"{symbol}.joblib"
        dest_json = models_dir / f"{symbol}.json"

        os.replace(temp_joblib, dest_joblib)
        temp_joblib = None

        os.replace(temp_json, dest_json)
        temp_json = None

        return True
    except Exception:
        return False
    finally:
        if temp_joblib is not None and temp_joblib.exists():
            try:
                temp_joblib.unlink()
            except OSError:
                pass
        if temp_json is not None and temp_json.exists():
            try:
                temp_json.unlink()
            except OSError:
                pass


def load(symbol: str, models_dir: Path | None = None) -> tuple[Any, ModelMeta] | None:
    """Load (model, meta) for a symbol, or None if absent / unreadable / corrupt (EF17).

    Never raises for file problems: missing file, corrupt joblib, corrupt or malformed JSON,
    missing one of the two files -> None. Invalid symbol -> ValueError (same rule as `save`).
    """
    _validate_symbol(symbol)

    if models_dir is None:
        models_dir = DEFAULT_MODELS_DIR

    joblib_path = models_dir / f"{symbol}.joblib"
    json_path = models_dir / f"{symbol}.json"

    if not joblib_path.is_file() or not json_path.is_file():
        return None

    try:
        raw_json = json_path.read_text(encoding="utf-8")
        data = json.loads(raw_json)
        meta = ModelMeta.from_dict(data)
        model = joblib.load(joblib_path)
        return model, meta
    except Exception:
        return None


def is_valid(
    meta: ModelMeta,
    expected_features: list[str],
    max_age_days: float,
    now: datetime | None = None,
) -> bool:
    """Return True if a saved model may be reused (RG10, RG11).

    False when ANY of these holds:
    - age (now - trained_at) >= max_age_days (default `now` = current UTC time;
      a naive `trained_at` is interpreted as UTC; unparsable -> False),
    - meta.sklearn_version != current_sklearn_version(),
    - meta.features != expected_features (same names AND same order).
    """
    if meta.sklearn_version != current_sklearn_version():
        return False

    if meta.features != expected_features:
        return False

    try:
        trained_at_dt = datetime.fromisoformat(meta.trained_at)
        if trained_at_dt.tzinfo is None:
            trained_at_dt = trained_at_dt.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return False

    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    age_days = (now - trained_at_dt).total_seconds() / 86400.0
    if age_days < 0 or age_days >= max_age_days:
        return False

    return True


def delete(symbol: str, models_dir: Path | None = None) -> None:
    """Delete both files of a symbol if they exist (no error if absent)."""
    _validate_symbol(symbol)

    if models_dir is None:
        models_dir = DEFAULT_MODELS_DIR

    if not models_dir.exists():
        return

    joblib_path = models_dir / f"{symbol}.joblib"
    json_path = models_dir / f"{symbol}.json"

    try:
        joblib_path.unlink(missing_ok=True)
    except OSError:
        pass

    try:
        json_path.unlink(missing_ok=True)
    except OSError:
        pass
