"""Safe static-bundle builder & pull-before-push deployer for Beacon.host.

Pulls the currently live jobs, results, heatmaps, thumbs, and videos from
https://<slug>.beacon.host/ before merging local COMPLETED jobs from
storage/jobs.db so older hosted videos are never overwritten or deleted.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_PUBLIC = ROOT_DIR / "frontend" / "dist" / "public"
DB_PATH = ROOT_DIR / "storage" / "jobs.db"
BEACON_API = "https://beacon.host"
BEACON_CLIENT = "camex-deploy/1.0"

MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".mp4": "video/mp4",
}


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from .env without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _resolve_api_key(explicit: str | None = None) -> str:
    """Resolve Beacon API key from CLI arg, env var, or ~/.config/beacon/config.json."""
    if explicit and explicit.strip():
        return explicit.strip()
    env_key = os.environ.get("BEACON_API_KEY", "").strip()
    if env_key:
        return env_key
    cfg = Path.home() / ".config" / "beacon" / "config.json"
    if cfg.is_file():
        data = json.loads(cfg.read_text(encoding="utf-8"))
        key = str(data.get("apiKey", "")).strip()
        if key:
            return key
    raise RuntimeError(
        "Missing Beacon API key. Set BEACON_API_KEY in .env or save {\"apiKey\": \"chk_...\"} in ~/.config/beacon/config.json."
    )


def _basic_auth_headers(user: str | None, password: str | None) -> dict[str, str]:
    if not user or password is None or password == "":
        return {}
    token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def _http_get_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": BEACON_CLIENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _build_frontend(root_dir: Path) -> None:
    """Build production frontend bundle with delete actions disabled for Beacon mode."""
    pnpm_bin = shutil.which("pnpm")
    npx_bin = shutil.which("npx")
    if pnpm_bin:
        cmd = [pnpm_bin, "exec", "vite", "build"]
    elif npx_bin:
        cmd = [npx_bin, "vite", "build"]
    else:
        raise RuntimeError("Neither pnpm nor npx was found in PATH to build frontend/.")

    env = os.environ.copy()
    env["VITE_DISABLE_DELETE"] = "true"
    print("Building frontend production bundle (VITE_DISABLE_DELETE=true)...")
    subprocess.run(cmd, cwd=str(root_dir / "frontend"), env=env, check=True)


def _prepare_stage(dist_dir: Path, stage_dir: Path) -> None:
    if not dist_dir.is_dir():
        raise FileNotFoundError(f"Missing frontend build output: {dist_dir}")
    shutil.copytree(dist_dir, stage_dir, dirs_exist_ok=True)
    idx_html = stage_dir / "index.html"
    if idx_html.is_file():
        html_txt = idx_html.read_text(encoding="utf-8")
        html_txt = re.sub(r'<script[^>]*%VITE_ANALYTICS_ENDPOINT%[^>]*></script>\s*', "", html_txt)
        idx_html.write_text(html_txt, encoding="utf-8")
    (stage_dir / "beacon-data" / "results").mkdir(parents=True, exist_ok=True)


def _download_asset(base_url: str, rel_url: str, dest: Path, headers: dict[str, str]) -> bool:
    """Download a relative media asset if non-empty; return False on 404."""
    clean_rel = rel_url.lstrip("/").split("?")[0]
    url = f"{base_url.rstrip('/')}/{clean_rel}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.write_bytes(_http_get_bytes(url, headers=headers, timeout=180))
        return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def _pull_remote_jobs(base_url: str, stage_dir: Path, site_headers: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Fetch currently live jobs and their media assets; fail closed on auth or network errors."""
    jobs_url = f"{base_url.rstrip('/')}/beacon-data/jobs.json"
    try:
        raw_jobs = _http_get_bytes(jobs_url, headers=site_headers, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RuntimeError(
                f"Live site {base_url} returned HTTP 401 Unauthorized. "
                "Set BEACON_SITE_USER and BEACON_SITE_PASS in .env (or pass --site-user/--site-pass) "
                "so existing videos can be fetched and preserved before deploying."
            ) from exc
        raise RuntimeError(
            f"Refusing to overwrite {base_url}: failed to fetch existing jobs.json (HTTP {exc.code}). "
            "Pass --fresh only if deploying to a brand-new site or intentionally resetting."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Refusing to overwrite {base_url}: could not read existing jobs.json ({exc}). "
            "Pass --fresh only if deploying to a brand-new site or intentionally resetting."
        ) from exc

    parsed = json.loads(raw_jobs.decode("utf-8"))
    remote_list = parsed.get("jobs")
    if not isinstance(remote_list, list):
        raise RuntimeError("Invalid live beacon-data/jobs.json structure; aborting deploy.")

    remote_map: dict[str, dict[str, Any]] = {}
    for summary in remote_list:
        job_id = str(summary.get("id", "")).strip()
        if not job_id:
            continue
        res_bytes = _http_get_bytes(
            f"{base_url.rstrip('/')}/beacon-data/results/{job_id}.json",
            headers=site_headers,
            timeout=30,
        )
        res = json.loads(res_bytes.decode("utf-8"))
        (stage_dir / "beacon-data" / "results" / f"{job_id}.json").write_bytes(res_bytes)

        media_dir = stage_dir / "media" / job_id
        media_dir.mkdir(parents=True, exist_ok=True)
        video_rel = str(res.get("video") or f"/media/{job_id}/video.mp4")
        if not _download_asset(base_url, video_rel, media_dir / "video.mp4", site_headers):
            raise RuntimeError(f"Missing live video asset for existing job {job_id}; aborting to prevent data loss.")

        heatmap_rel = str(res.get("heatmap") or f"/media/{job_id}/heatmap.jpg")
        _download_asset(base_url, heatmap_rel, media_dir / "heatmap.jpg", site_headers)

        for alert in res.get("alerts", []):
            thumb_rel = str(alert.get("thumb", "")).strip()
            if thumb_rel:
                thumb_name = Path(thumb_rel.split("?")[0]).name
                _download_asset(base_url, thumb_rel, media_dir / "thumbs" / thumb_name, site_headers)

        remote_map[job_id] = summary
    return remote_map


def _stage_local_jobs(root_dir: Path, stage_dir: Path, job_filter: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """Stage COMPLETED local jobs from storage/jobs.db and storage/jobs/ into stage_dir."""
    db_file = root_dir / "storage" / "jobs.db"
    if not db_file.is_file():
        return {}

    con = sqlite3.connect(str(db_file))
    con.row_factory = sqlite3.Row
    rows = [
        dict(r)
        for r in con.execute("SELECT * FROM jobs WHERE status = 'COMPLETED' ORDER BY created_at DESC").fetchall()
    ]
    con.close()

    local_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        job_id = str(row["id"])
        if job_filter and job_id not in job_filter:
            continue
        job_dir = root_dir / "storage" / "jobs" / job_id
        res_path = job_dir / "result.json"
        if not res_path.is_file():
            continue

        res = json.loads(res_path.read_text(encoding="utf-8"))
        playable = job_dir / "playable.mp4"
        src_video = playable if playable.is_file() else Path(str(row["video_path"]))
        if not src_video.is_file():
            continue

        media_dir = stage_dir / "media" / job_id
        (media_dir / "thumbs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_video, media_dir / "video.mp4")

        heatmap = job_dir / "heatmap.jpg"
        if heatmap.is_file():
            shutil.copy2(heatmap, media_dir / "heatmap.jpg")

        res["video"] = f"/media/{job_id}/video.mp4"
        for alert in res.get("alerts", []):
            thumb_val = str(alert.get("thumb", "")).strip()
            if not thumb_val:
                continue
            thumb_name = Path(thumb_val.split("?")[0]).name
            src_thumb = job_dir / "thumbs" / thumb_name
            if src_thumb.is_file():
                shutil.copy2(src_thumb, media_dir / "thumbs" / thumb_name)

        (stage_dir / "beacon-data" / "results" / f"{job_id}.json").write_text(
            json.dumps(res, indent=2),
            encoding="utf-8",
        )

        alerts = res.get("alerts", [])
        local_map[job_id] = {
            "id": job_id,
            "filename": row["filename"],
            "feed_id": row["feed_id"],
            "status": "COMPLETED",
            "progress": 100,
            "stage_label": "Completed",
            "error": None,
            "created_at": row["created_at"],
            "duration": res.get("duration"),
            "alertCount": len(alerts),
            "criticalCount": sum(1 for a in alerts if str(a.get("severity", "")).upper() == "CRITICAL"),
            "sceneType": res.get("sceneType"),
            "previewThumb": alerts[0].get("thumb") if alerts else res.get("heatmap"),
            "headline": res.get("insights", {}).get("headline"),
        }
    return local_map


def _merge_and_write_jobs(
    stage_dir: Path,
    remote_map: dict[str, dict[str, Any]],
    local_map: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    """Merge remote + local job summaries (local updates matching IDs; all remote IDs preserved)."""
    merged = dict(remote_map)
    merged.update(local_map)

    missing_remote = set(remote_map.keys()) - set(merged.keys())
    if missing_remote:
        raise RuntimeError(f"Safety invariant violated; lost remote job IDs: {sorted(missing_remote)}")

    ordered = sorted(merged.values(), key=lambda j: float(j.get("created_at") or 0.0), reverse=True)
    (stage_dir / "beacon-data" / "jobs.json").write_text(
        json.dumps({"jobs": ordered}, indent=2),
        encoding="utf-8",
    )
    return {
        "preserved": sorted(set(remote_map.keys()) - set(local_map.keys())),
        "updated": sorted(set(remote_map.keys()) & set(local_map.keys())),
        "added": sorted(set(local_map.keys()) - set(remote_map.keys())),
        "all": [str(j["id"]) for j in ordered],
    }


def _collect_manifest(stage_dir: Path) -> tuple[list[dict[str, Any]], dict[str, tuple[bytes, str]]]:
    files_manifest: list[dict[str, Any]] = []
    file_map: dict[str, tuple[bytes, str]] = {}
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file() or p.name == ".gitkeep":
            continue
        rel = p.relative_to(stage_dir).as_posix()
        raw = p.read_bytes()
        ctype = MIME_OVERRIDES.get(p.suffix.lower()) or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        digest = hashlib.sha256(raw).hexdigest()
        files_manifest.append({
            "path": rel,
            "size": len(raw),
            "contentType": ctype,
            "hash": f"sha256:{digest}",
        })
        file_map[rel] = (raw, ctype)
    return files_manifest, file_map


def _publish_version(
    slug: str,
    api_key: str,
    files_manifest: list[dict[str, Any]],
    file_map: dict[str, tuple[bytes, str]],
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-Beacon-Client": BEACON_CLIENT,
        "Content-Type": "application/json",
    }
    payload = json.dumps({"files": files_manifest}).encode("utf-8")
    ver_req = urllib.request.Request(
        f"{BEACON_API}/v1/sites/{slug}/versions",
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(ver_req, timeout=45) as resp:
            ver_resp = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            create_req = urllib.request.Request(
                f"{BEACON_API}/v1/sites",
                data=json.dumps({"slug": slug, "files": files_manifest}).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(create_req, timeout=45) as resp:
                ver_resp = json.loads(resp.read().decode("utf-8"))
        else:
            raise

    pending = ver_resp.get("uploads", {}).get("pending", [])
    skipped = ver_resp.get("uploads", {}).get("skipped", [])
    print(f"Pending uploads: {len(pending)}, deduplicated skipped: {len(skipped)}")

    for item in pending:
        rel_path = item["path"]
        raw, ctype = file_map[rel_path]
        put_req = urllib.request.Request(
            item["uploadUrl"],
            data=raw,
            headers={"Content-Type": ctype},
            method="PUT",
        )
        with urllib.request.urlopen(put_req, timeout=180) as put_resp:
            if put_resp.status not in (200, 201, 204):
                raise RuntimeError(f"PUT {rel_path} failed with HTTP {put_resp.status}")
        print(f"  Uploaded {rel_path} ({len(raw)} bytes)")

    fin_path = ver_resp["version"]["finalizeUrl"]
    fin_url = fin_path if fin_path.startswith("http") else f"{BEACON_API}{fin_path}"
    fin_req = urllib.request.Request(
        fin_url,
        data=b"",
        headers={"Authorization": f"Bearer {api_key}", "X-Beacon-Client": BEACON_CLIENT},
        method="POST",
    )
    with urllib.request.urlopen(fin_req, timeout=45) as fin_resp:
        fin_data = json.loads(fin_resp.read().decode("utf-8"))

    return {
        "url": ver_resp.get("site", {}).get("url") or f"https://{slug}.beacon.host",
        "versionId": fin_data.get("version", {}).get("id") or ver_resp.get("version", {}).get("id"),
        "status": fin_data.get("version", {}).get("status"),
        "fileCount": len(files_manifest),
    }


def main(argv: list[str] | None = None) -> int:
    _load_dotenv(ROOT_DIR / ".env")
    parser = argparse.ArgumentParser(
        description="Safely merge local analyzed videos with live Beacon site and deploy a new snapshot."
    )
    parser.add_argument("--slug", default=os.environ.get("BEACON_SLUG", "camex-safety-monitor"))
    parser.add_argument("--site-user", default=os.environ.get("BEACON_SITE_USER", ""))
    parser.add_argument("--site-pass", default=os.environ.get("BEACON_SITE_PASS", ""))
    parser.add_argument("--job-id", action="append", help="Optional specific local job_id to stage/merge (repeatable)")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing frontend/dist/public without rebuilding")
    parser.add_argument("--fresh", action="store_true", help="Do not pull existing remote jobs (for brand-new slugs only)")
    parser.add_argument("--dry-run", action="store_true", help="Stage, merge, and verify manifest without uploading")
    args = parser.parse_args(argv)

    if not args.skip_build:
        _build_frontend(ROOT_DIR)

    base_url = f"https://{args.slug}.beacon.host"
    site_headers = _basic_auth_headers(args.site_user, args.site_pass)
    job_filter = set(args.job_id) if args.job_id else None

    with tempfile.TemporaryDirectory(prefix="camex-beacon-") as tmp_dir:
        stage_dir = Path(tmp_dir)
        _prepare_stage(DIST_PUBLIC, stage_dir)

        remote_map: dict[str, dict[str, Any]] = {}
        if not args.fresh:
            print(f"Fetching existing live jobs from {base_url} to preserve older videos...")
            remote_map = _pull_remote_jobs(base_url, stage_dir, site_headers)
            print(f"Pulled {len(remote_map)} existing live job(s): {sorted(remote_map.keys())}")

        local_map = _stage_local_jobs(ROOT_DIR, stage_dir, job_filter=job_filter)
        print(f"Staged {len(local_map)} local COMPLETED job(s): {sorted(local_map.keys())}")
        if not remote_map and not local_map:
            raise RuntimeError("No remote or local COMPLETED jobs found; nothing to deploy.")

        summary = _merge_and_write_jobs(stage_dir, remote_map, local_map)
        print(
            "Merge plan -> "
            f"preserved={len(summary['preserved'])} {summary['preserved']}, "
            f"updated={len(summary['updated'])} {summary['updated']}, "
            f"added={len(summary['added'])} {summary['added']}, "
            f"total={len(summary['all'])}"
        )

        manifest, file_map = _collect_manifest(stage_dir)
        total_bytes = sum(f["size"] for f in manifest)
        print(f"Manifest ready: {len(manifest)} files, {total_bytes} bytes")

        if args.dry_run:
            print("DRY RUN complete (no changes uploaded).")
            return 0

        api_key = _resolve_api_key()
        result = _publish_version(args.slug, api_key, manifest, file_map)
        print("DEPLOY COMPLETE:", json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
