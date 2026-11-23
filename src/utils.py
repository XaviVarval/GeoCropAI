"""Core utility helpers for the GeoCropAI framework.

This module centralizes generic filesystem, serialization, time,
console, and validation utilities. It intentionally excludes
domain-specific business logic.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import pandas as pd


PathLike = str | Path


def _to_path(path: PathLike) -> Path:
    """Convert a path-like value to ``Path``."""

    return path if isinstance(path, Path) else Path(path)


def _print_block(title: str, separator: str) -> None:
    """Print a titled block with a repeated separator line."""

    line = separator * 60
    print(f"\n{line}")
    print(title)
    print(line)


def _print_message(label: str, message: str) -> None:
    """Print a standardized console message."""

    print(f"[{label}] {message}")


# ==========================================================
# Filesystem
# ==========================================================

def create_directory(path: PathLike) -> Path:
    """Create a directory if it does not exist and return it."""

    directory = _to_path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_parent_dir(file_path: PathLike) -> Path:
    """Ensure the parent directory for a file path exists and return it."""

    parent_dir = _to_path(file_path).parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    return parent_dir


def file_exists(path: PathLike) -> bool:
    """Return ``True`` when the path exists."""

    return _to_path(path).exists()


def validate_file_exists(path: PathLike) -> Path:
    """Validate that a file exists and return it as ``Path``."""

    file_path = _to_path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not file_path.is_file():
        raise FileNotFoundError(f"Expected a file path: {file_path}")

    return file_path


def validate_directory(path: PathLike) -> Path:
    """Validate that a directory exists and return it as ``Path``."""

    directory = _to_path(path)

    if not directory.exists():
        raise NotADirectoryError(f"Directory not found: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory path: {directory}")

    return directory


def get_file_size_mb(path: PathLike) -> float:
    """Return file size in megabytes."""

    file_path = validate_file_exists(path)
    return file_path.stat().st_size / (1024 * 1024)


# ==========================================================
# Serialization
# ==========================================================

def save_json(data: Any, output_path: PathLike) -> Path:
    """Save JSON-serializable data to disk and return the output path."""

    output = _to_path(output_path)
    ensure_parent_dir(output)

    with output.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    return output


def load_json(input_path: PathLike) -> Any:
    """Load JSON data from disk."""

    input_file = validate_file_exists(input_path)

    with input_file.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_txt(text: str, output_path: PathLike) -> Path:
    """Save plain text content to disk and return the output path."""

    output = _to_path(output_path)
    ensure_parent_dir(output)
    output.write_text(text, encoding="utf-8")
    return output


def save_csv(
    data: pd.DataFrame,
    output_path: PathLike,
    *,
    index: bool = False,
    **kwargs: Any,
) -> Path:
    """Save a pandas DataFrame to CSV and return the output path."""

    output = _to_path(output_path)
    ensure_parent_dir(output)
    data.to_csv(output, index=index, **kwargs)
    return output


def load_csv(input_path: PathLike, **kwargs: Any) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""

    input_file = validate_file_exists(input_path)
    return pd.read_csv(input_file, **kwargs)


def save_pickle(data: Any, output_path: PathLike) -> Path:
    """Serialize an object with pickle and return the output path."""

    output = _to_path(output_path)
    ensure_parent_dir(output)

    with output.open("wb") as file:
        pickle.dump(data, file)

    return output


def load_pickle(input_path: PathLike) -> Any:
    """Load a pickled object from disk."""

    input_file = validate_file_exists(input_path)

    with input_file.open("rb") as file:
        return pickle.load(file)


# ==========================================================
# Time
# ==========================================================

def timestamp() -> str:
    """Return the current timestamp formatted as ``YYYY-MM-DD HH:MM:SS``."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def date_stamp() -> str:
    """Return the current date formatted as ``YYYY-MM-DD``."""

    return datetime.now().strftime("%Y-%m-%d")


def time_stamp() -> str:
    """Return the current time formatted as ``HH:MM:SS``."""

    return datetime.now().strftime("%H:%M:%S")


def format_seconds(seconds: float | int) -> str:
    """Format seconds as ``HH:MM:SS``."""

    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass
class Timer:
    """Simple timer utility based on ``perf_counter``."""

    _start_time: float = field(default_factory=perf_counter)
    _end_time: float | None = None

    def reset(self) -> None:
        """Reset the timer and start counting again."""

        self._start_time = perf_counter()
        self._end_time = None

    def elapsed_seconds(self) -> float:
        """Return the elapsed time in seconds."""

        end_time = self._end_time if self._end_time is not None else perf_counter()
        return end_time - self._start_time

    def elapsed(self) -> str:
        """Return the elapsed time formatted as ``HH:MM:SS``."""

        return format_seconds(self.elapsed_seconds())

    def stop(self) -> float:
        """Stop the timer and return the elapsed seconds."""

        if self._end_time is None:
            self._end_time = perf_counter()

        return self.elapsed_seconds()


# ==========================================================
# Console
# ==========================================================

def print_header(title: str) -> None:
    """Print a formatted main header."""

    _print_block(title, "=")


def print_section(title: str) -> None:
    """Print a formatted section header."""

    _print_block(title, "=")


def print_subsection(title: str) -> None:
    """Print a formatted subsection header."""

    _print_block(title, "-")


def print_info(message: str) -> None:
    """Print an informational message."""

    _print_message("INFO", message)


def print_success(message: str) -> None:
    """Print a success message."""

    _print_message("OK", message)


def print_warning(message: str) -> None:
    """Print a warning message."""

    _print_message("WARN", message)


def print_error(message: str) -> None:
    """Print an error message."""

    _print_message("ERROR", message)


# ==========================================================
# Validation
# ==========================================================

def safe_divide(
    numerator: float | int,
    denominator: float | int,
    default: float | int = 0,
) -> float | int:
    """Safely divide two numeric values."""

    if denominator == 0:
        return default

    return numerator / denominator


def validate_required_columns(
    df: Any,
    required_columns: Iterable[str],
) -> list[str]:
    """Validate that a tabular object contains the required columns."""

    if not hasattr(df, "columns"):
        raise TypeError("The provided object does not contain a 'columns' attribute.")

    required = list(required_columns)
    available_columns = set(df.columns)
    missing_columns = [column for column in required if column not in available_columns]

    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Missing required columns: {missing}")

    return required
