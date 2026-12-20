"""Data acquisition, loading and validation.

The raw CSV is not committed to Git. ``ensure_raw_data`` downloads it from the
public TidyTuesday repository the first time it is needed, so the project (and
the deployed dashboard) can always rebuild its data from the original source.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from src import config

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when a dataset does not have the structure the project expects."""


# --------------------------------------------------------------------------- #
# Acquisition
# --------------------------------------------------------------------------- #
def download_dataset(
    url: str = config.DATASET_URL,
    destination: Path = config.RAW_CSV,
    timeout: int = 60,
) -> Path:
    """Download the raw CSV to ``destination`` and return its path.

    The file is written to a temporary name first and renamed when complete,
    so an interrupted download never leaves a truncated CSV behind.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")

    logger.info("Downloading dataset from %s", url)
    request = Request(url, headers={"User-Agent": "music-data-analysis/1.0"})
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 (fixed https URL)
        tmp_path.write_bytes(response.read())
    tmp_path.replace(destination)
    logger.info("Saved %s (%.1f MB)", destination, destination.stat().st_size / 1e6)
    return destination


def ensure_raw_data(path: Path = config.RAW_CSV) -> Path:
    """Return the raw CSV path, downloading the file if it is missing."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        download_dataset(destination=path)
    return path


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw_data(path: Path | None = None, download_if_missing: bool = True) -> pd.DataFrame:
    """Load the raw Spotify songs CSV.

    Text columns are read as strings so that IDs and release dates are never
    silently converted to numbers.
    """
    path = Path(path) if path else config.RAW_CSV
    if download_if_missing:
        ensure_raw_data(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python -m src.pipeline` "
            "or download it from " + config.DATASET_URL
        )
    dtype = {col: "string" for col in config.TEXT_COLUMNS}
    return pd.read_csv(path, dtype=dtype)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class ValidationReport:
    """Result of :func:`validate_raw_data`."""

    n_rows: int
    n_columns: int
    missing_columns: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    missing_values: dict[str, int] = field(default_factory=dict)
    exact_duplicate_rows: int = 0
    duplicate_track_ids: int = 0
    out_of_range: dict[str, int] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """True when every expected column is present (other issues are cleanable)."""
        return not self.missing_columns and self.n_rows > 0

    def to_dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "missing_columns": self.missing_columns,
            "unexpected_columns": self.unexpected_columns,
            "missing_values": self.missing_values,
            "exact_duplicate_rows": self.exact_duplicate_rows,
            "duplicate_track_ids": self.duplicate_track_ids,
            "out_of_range": self.out_of_range,
            "is_valid": self.is_valid,
        }


def validate_raw_data(df: pd.DataFrame, strict: bool = False) -> ValidationReport:
    """Check schema, missing values, duplicates and value ranges.

    Parameters
    ----------
    df:
        Raw dataframe.
    strict:
        When True, raise :class:`DataValidationError` if required columns are
        missing or the frame is empty.
    """
    missing_cols = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    unexpected = [c for c in df.columns if c not in config.EXPECTED_COLUMNS]

    na_counts = df.isna().sum()
    missing_values = {k: int(v) for k, v in na_counts.items() if v > 0}

    out_of_range: dict[str, int] = {}
    for col in config.UNIT_FEATURES:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            out_of_range[col] = int(((values < 0) | (values > 1)).sum())
    if "track_popularity" in df.columns:
        pop = pd.to_numeric(df["track_popularity"], errors="coerce")
        out_of_range["track_popularity"] = int(((pop < 0) | (pop > 100)).sum())
    if "tempo" in df.columns:
        out_of_range["tempo"] = int((pd.to_numeric(df["tempo"], errors="coerce") <= 0).sum())
    if "duration_ms" in df.columns:
        out_of_range["duration_ms"] = int(
            (pd.to_numeric(df["duration_ms"], errors="coerce") <= 0).sum()
        )
    out_of_range = {k: v for k, v in out_of_range.items() if v > 0}

    report = ValidationReport(
        n_rows=len(df),
        n_columns=df.shape[1],
        missing_columns=missing_cols,
        unexpected_columns=unexpected,
        missing_values=missing_values,
        exact_duplicate_rows=int(df.duplicated().sum()),
        duplicate_track_ids=int(df["track_id"].duplicated().sum()) if "track_id" in df else 0,
        out_of_range=out_of_range,
    )

    if strict and not report.is_valid:
        raise DataValidationError(
            f"Dataset failed validation: missing columns={missing_cols}, rows={len(df)}"
        )
    return report


# --------------------------------------------------------------------------- #
# Processed data
# --------------------------------------------------------------------------- #
def load_processed_data(build_if_missing: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(tracks, memberships)`` from ``data/processed``.

    If the processed files do not exist yet (fresh clone or fresh cloud
    container) the full pipeline is run to create them.
    """
    if not (config.TRACKS_CSV.exists() and config.MEMBERSHIPS_CSV.exists()):
        if not build_if_missing:
            raise FileNotFoundError("Processed data missing. Run `python -m src.pipeline`.")
        from src.pipeline import run_pipeline  # local import avoids a cycle

        run_pipeline()

    tracks = pd.read_csv(
        config.TRACKS_CSV,
        dtype={"track_id": "string", "track_album_id": "string"},
        parse_dates=["release_date"],
    )
    memberships = pd.read_csv(config.MEMBERSHIPS_CSV, dtype="string")
    return tracks, memberships
