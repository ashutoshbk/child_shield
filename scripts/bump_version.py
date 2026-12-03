"""Semantic Versioning (MAJOR.MINOR.PATCH) validator and bump utility."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT_DIR / "VERSION"
FRONTEND_PKG = ROOT_DIR / "frontend" / "package.json"
CHANGELOG_FILE = ROOT_DIR / "CHANGELOG.md"

SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)


def parse_semver(version: str) -> tuple[int, int, int]:
    """Validate and parse MAJOR.MINOR.PATCH components."""
    match = SEMVER_RE.match(version.strip())
    if not match:
        raise ValueError(f"Invalid SemVer string: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def read_current_version() -> str:
    """Read and validate the root VERSION file."""
    if not VERSION_FILE.is_file():
        raise FileNotFoundError(f"Missing version file: {VERSION_FILE}")
    version = VERSION_FILE.read_text(encoding="utf-8").strip()
    parse_semver(version)
    return version


def check_consistency() -> int:
    """Verify VERSION, backend loader, frontend/package.json, and CHANGELOG.md match."""
    errors: list[str] = []
    try:
        root_ver = read_current_version()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # Check backend version loader without requiring heavy ML imports
    sys.path.insert(0, str(ROOT_DIR))
    try:
        from backend._version import get_version

        backend_ver = get_version()
        if backend_ver != root_ver:
            errors.append(f"backend._version.get_version()={backend_ver!r} != VERSION={root_ver!r}")
    except Exception as exc:
        errors.append(f"Failed to load backend._version: {exc}")

    # Check frontend/package.json
    pkg_data = json.loads(FRONTEND_PKG.read_text(encoding="utf-8"))
    pkg_ver = str(pkg_data.get("version", ""))
    if pkg_ver != root_ver:
        errors.append(f"frontend/package.json version={pkg_ver!r} != VERSION={root_ver!r}")

    # Check CHANGELOG.md heading
    if not CHANGELOG_FILE.is_file():
        errors.append("Missing CHANGELOG.md")
    else:
        cl_text = CHANGELOG_FILE.read_text(encoding="utf-8")
        if f"## [{root_ver}]" not in cl_text:
            errors.append(f"CHANGELOG.md does not contain heading '## [{root_ver}]'")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(f"OK: SemVer {root_ver} is consistent across VERSION, backend, frontend/package.json, and CHANGELOG.md")
    return 0


def compute_next_version(current: str, target: str) -> str:
    """Compute the next SemVer version from 'patch'|'minor'|'major' or explicit SemVer."""
    major, minor, patch = parse_semver(current)
    if target == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if target == "minor":
        return f"{major}.{minor + 1}.0"
    if target == "major":
        return f"{major + 1}.0.0"
    parse_semver(target)
    return target


def update_changelog(new_version: str) -> None:
    """Insert a dated release heading under ## [Unreleased] if not already present."""
    today = dt.date.today().isoformat()
    header = f"## [{new_version}] - {today}"
    text = CHANGELOG_FILE.read_text(encoding="utf-8") if CHANGELOG_FILE.is_file() else "# Changelog\n\n## [Unreleased]\n"
    if f"## [{new_version}]" in text:
        return
    unreleased = "## [Unreleased]"
    if unreleased in text:
        text = text.replace(unreleased, f"{unreleased}\n\n{header}\n\n### Changed\n- Version bumped to `{new_version}`.", 1)
    else:
        text = f"# Changelog\n\n{unreleased}\n\n{header}\n\n" + text
    CHANGELOG_FILE.write_text(text.rstrip() + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or bump SemVer version across the repository.")
    parser.add_argument("target", nargs="?", help="patch, minor, major, or explicit MAJOR.MINOR.PATCH")
    parser.add_argument("--check", action="store_true", help="Verify version consistency across all files")
    parser.add_argument("--tag", action="store_true", help="Create a local annotated git tag v<version>")
    args = parser.parse_args()

    if args.check:
        return check_consistency()

    if not args.target:
        parser.print_help()
        return 2

    current = read_current_version()
    new_version = compute_next_version(current, args.target)

    VERSION_FILE.write_text(f"{new_version}\n", encoding="utf-8")

    pkg_data = json.loads(FRONTEND_PKG.read_text(encoding="utf-8"))
    pkg_data["version"] = new_version
    FRONTEND_PKG.write_text(json.dumps(pkg_data, indent=2) + "\n", encoding="utf-8")

    update_changelog(new_version)
    print(f"Updated version: {current} -> {new_version}")

    if args.tag:
        tag_name = f"v{new_version}"
        subprocess.run(["git", "tag", "-a", tag_name, "-m", f"Release {tag_name}"], cwd=ROOT_DIR, check=True)
        print(f"Created local annotated git tag: {tag_name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
