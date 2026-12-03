"""Single-source-of-truth Semantic Versioning (MAJOR.MINOR.PATCH) loader."""

from __future__ import annotations

import re
from pathlib import Path

SEMVER_PATTERN = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)

_ROOT_VERSION_FILE = Path(__file__).resolve().parent.parent / "VERSION"
_FALLBACK_VERSION = "1.0.0"


def get_version() -> str:
    """Return the project SemVer string from the root VERSION file."""
    if _ROOT_VERSION_FILE.is_file():
        raw = _ROOT_VERSION_FILE.read_text(encoding="utf-8").strip()
        if SEMVER_PATTERN.match(raw):
            return raw
    return _FALLBACK_VERSION


__version__: str = get_version()
