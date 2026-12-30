"""Pure-stdlib path and upload validation helpers for the HDFS Web App."""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable

DEFAULT_ALLOWED_EXTENSIONS: set[str] = {
    ".csv",
    ".txt",
    ".json",
    ".log",
    ".parquet",
}

_INVALID_NAME_RE = re.compile(r"[\x00-\x1f/\\]")


def parse_allowed_extensions(raw: str | None) -> set[str]:
    """Parse a comma-separated extension list (e.g. '.csv,.txt')."""
    if not raw or not raw.strip():
        return set(DEFAULT_ALLOWED_EXTENSIONS)
    exts: set[str] = set()
    for part in raw.split(","):
        cleaned = part.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = "." + cleaned
        exts.add(cleaned)
    return exts or set(DEFAULT_ALLOWED_EXTENSIONS)


def sanitize_hdfs_path(raw_path: str | None) -> str:
    """Normalize an HDFS path and reject traversal attempts or null bytes."""
    if raw_path is None:
        return "/"
    if "\x00" in raw_path:
        raise ValueError("Path contains null byte.")

    unified = raw_path.replace("\\", "/").strip()
    if not unified:
        return "/"

    parts = [p for p in unified.split("/") if p != ""]
    if any(p == ".." for p in parts):
        raise ValueError("Path traversal ('..') is not allowed.")

    normalized = posixpath.normpath("/" + "/".join(parts))
    if not normalized.startswith("/"):
        raise ValueError("Normalized path must be absolute.")
    return normalized


def sanitize_entry_name(name: str | None) -> str:
    """Validate a single file or directory name (no slashes, '..', or control chars)."""
    if not name or not name.strip():
        raise ValueError("Entry name must not be empty.")
    cleaned = os.path.basename(name.replace("\\", "/")).strip()
    if cleaned in ("", ".", "..") or _INVALID_NAME_RE.search(cleaned):
        raise ValueError(f"Invalid entry name: {name!r}")
    return cleaned


def is_allowed_extension(
    filename: str, allowed_extensions: Iterable[str] = DEFAULT_ALLOWED_EXTENSIONS
) -> bool:
    """Return True if filename has an allowed lowercase extension."""
    _, ext = os.path.splitext(filename.lower())
    return ext in {e.lower() for e in allowed_extensions}


def resolve_model_path(filename: str, search_dirs: Iterable[str] | None = None) -> str:
    """Locate a model artifact across common repo directories."""
    candidates = list(search_dirs) if search_dirs is not None else [".", "hdfs_web"]
    for directory in candidates:
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            return path
    return os.path.join(candidates[0], filename)
