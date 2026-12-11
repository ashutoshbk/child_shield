"""Central PipelineOrchestrator: GPU serialization, early-exit gates, caching, and progress."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from .action_detector import ActionDetector
from .database import JobDatabase
from .spatial_tracker import SpatialTracker
from .vlm_analyzer import analyze_video_with_vlm


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class PipelineOrchestrator:
    """Coordinates GPU inference, early-exit cost saving, caching, and WebSocket progress."""

    def __init__(
        self,
        db: JobDatabase,
        storage_dir: Path,
        vdet_repo: Path,
        vdet_checkpoint: Path,
        yolo_model: str = "yolov8n.pt",
        device: str = "cuda",
    ):
        self.db = db
        self.storage_dir = storage_dir
        self.jobs_dir = storage_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.vdet_repo = vdet_repo
        self.vdet_checkpoint = vdet_checkpoint
        self.yolo_model = yolo_model
        self.device = device

        # Serialize GPU work to prevent 4GB VRAM CUDA OOM on RTX 2050
        self._gpu_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._spatial: Optional[SpatialTracker] = None
        self._action: Optional[ActionDetector] = None

        # WebSocket subscribers per job_id
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self._sub_lock = threading.Lock()

    def _get_spatial(self) -> SpatialTracker:
        if self._spatial is None:
            self._spatial = SpatialTracker(self.yolo_model, device=self.device)
        return self._spatial

    def _get_action(self) -> ActionDetector:
        if self._action is None:
            self._action = ActionDetector(self.vdet_repo, self.vdet_checkpoint, device=self.device)
        return self._action

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self._sub_lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self._sub_lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, qq) for lp, qq in subs if qq is not q]

    def _emit_progress(self, job_id: str, status: str, progress: int, stage_label: str) -> None:
        self.db.update_job(job_id, status=status, progress=progress, stage_label=stage_label)
        payload = {"jobId": job_id, "status": status, "progress": progress, "stage": stage_label}
        with self._sub_lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, q in subs:
            loop.call_soon_threadsafe(q.put_nowait, payload)

    def submit(self, job_id: str, video_path: Path, feed_id: str, use_openai: bool = True) -> None:
        self._executor.submit(self._run_job, job_id, video_path, feed_id, use_openai)

    def _run_job(self, job_id: str, video_path: Path, feed_id: str, use_openai: bool) -> None:
        try:
            job_out = self.jobs_dir / job_id
            job_out.mkdir(parents=True, exist_ok=True)
            heatmap_path = job_out / "heatmap.jpg"
            thumbs_dir = job_out / "thumbs"

            # Convert non-MP4 (e.g., .avi/.mov/.mkv) to browser-playable H.264 MP4
            playable_mp4 = job_out / "playable.mp4"
            if video_path.suffix.lower() != ".mp4" and not playable_mp4.is_file():
                self._emit_progress(job_id, "RUNNING", 3, "Transcoding video for browser playback...")
                import imageio_ffmpeg
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                subprocess.run(
                    [
                        ffmpeg_exe, "-y", "-i", str(video_path),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                        "-movflags", "+faststart", "-an", str(playable_mp4),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

            # Stage 1B: Spatial tracking (YOLOv8n + ByteTrack)
            self._emit_progress(job_id, "RUNNING", 5, "Waiting for GPU lock...")
            with self._gpu_lock:
                self._emit_progress(job_id, "RUNNING", 10, "Running YOLOv8n + ByteTrack...")
                spatial = self._get_spatial().analyze(
                    video_path,
                    heatmap_path,
                    sample_fps=10.0,
                    progress_cb=lambda pct, msg: self._emit_progress(
                        job_id, "RUNNING", 10 + int(pct * 0.35), msg
                    ),
                )

                # Early-exit if empty room (0 people)
                if spatial["kpi"]["uniquePeople"] == 0 and spatial["kpi"]["peakOccupancy"] == 0:
                    self._emit_progress(job_id, "RUNNING", 90, "Empty scene detected — skipping heavy stages")
                    action = {"topScore": 0.0, "topTime": 0.0, "events": [], "timeline": {"t": [], "p": []}}
                    candidates: list[dict[str, Any]] = []
                else:
                    # Stage 1A: VideoMAE-S
                    self._emit_progress(job_id, "RUNNING", 50, "Running VideoMAE-S action scoring...")
                    action = self._get_action().analyze(video_path, on_threshold=0.45)
                    candidates = self._merge_candidates(action, spatial)

            # Stage 2: Extract distinct 2x2 temporal+zoom strips & analyze (chunked for >3m clips)
            self._emit_progress(job_id, "RUNNING", 85, "Extracting 2x2 zoom keyframes & analyzing with OpenAI...")
            if thumbs_dir.exists():
                shutil.rmtree(thumbs_dir, ignore_errors=True)
            vlm = analyze_video_with_vlm(
                video_path,
                candidates,
                thumbs_dir,
                spatial,
                action,
                use_openai=use_openai,
                max_frames=10,
            )

            # Assemble exact CamEx DATA schema
            result = self._build_camex_payload(
                job_id=job_id,
                feed_id=feed_id,
                spatial=spatial,
                action=action,
                vlm=vlm,
            )

            result_path = job_out / "result.json"
            result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            self.db.update_job(
                job_id,
                status="COMPLETED",
                progress=100,
                stage_label="Completed",
                error="",
                result_path=str(result_path),
            )
            self._emit_progress(job_id, "COMPLETED", 100, "Completed")

        except Exception as e:
            self._emit_progress(job_id, "FAILED", 0, f"Error: {e}")
            self.db.update_job(job_id, status="FAILED", error=str(e))

    @staticmethod
    def _local_action_score(
        timeline: dict[str, Any],
        t_sec: float,
        fallback: float,
        radius: float = 1.5,
    ) -> float:
        """Return max VideoMAE probability near t_sec so sub-samples reflect local intensity."""
        ts = timeline.get("t") or []
        ps = timeline.get("p") or []
        nearby = [float(p) for t, p in zip(ts, ps) if abs(float(t) - t_sec) <= radius]
        return round(max(nearby), 3) if nearby else round(fallback, 3)

    @staticmethod
    def _merge_candidates(action: dict[str, Any], spatial: dict[str, Any]) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        timeline = action.get("timeline", {})
        action_events = action.get("events", [])

        # Include 1-2 pre-incident context frames before the first VideoMAE spike for buildup visibility
        if action_events:
            first_start = min(float(ev["start"]) for ev in action_events)
            pre_offsets = [4.0, 1.5] if first_start >= 4.5 else ([1.5] if first_start >= 2.0 else [])
            for off in pre_offsets:
                t_pre = max(0.5, round(first_start - off, 2))
                if not any(abs(c["t"] - t_pre) < 1.5 for c in candidates):
                    candidates.append(
                        {
                            "t": t_pre,
                            "start": max(0.0, round(t_pre - 1.5, 2)),
                            "end": round(t_pre + 1.5, 2),
                            "score": PipelineOrchestrator._local_action_score(timeline, t_pre, 0.25),
                            "source": "pre_incident",
                            "detail_order": 0,
                            "zone": "Primary view",
                        }
                    )

        for ev in action_events:
            ev_start = float(ev["start"])
            ev_end = float(ev["end"])
            peak_score = float(ev.get("peak", ev.get("score", 0.7)))
            dur = ev_end - ev_start
            t_mid = round((ev_start + ev_end) / 2.0, 2)

            if dur > 4.5:
                # Guarantee 1 primary frame per event, then space extra checkpoints >= 6.5s apart
                candidates.append(
                    {
                        "t": t_mid,
                        "start": max(ev_start, round(t_mid - 2.5, 2)),
                        "end": min(ev_end, round(t_mid + 2.5, 2)),
                        "score": PipelineOrchestrator._local_action_score(timeline, t_mid, peak_score),
                        "source": "videomae",
                        "detail_order": 0,
                        "zone": "Primary view",
                    }
                )
                sample_t = ev_start + 1.5
                detail_idx = 0
                while sample_t <= ev_end - 0.5:
                    t_cur = round(sample_t, 2)
                    if abs(t_cur - t_mid) >= 4.0:
                        candidates.append(
                            {
                                "t": t_cur,
                                "start": max(ev_start, round(t_cur - 2.5, 2)),
                                "end": min(ev_end, round(t_cur + 2.5, 2)),
                                "score": PipelineOrchestrator._local_action_score(timeline, t_cur, peak_score),
                                "source": "videomae_detail",
                                "detail_order": detail_idx,
                                "zone": "Primary view",
                            }
                        )
                        detail_idx += 1
                    sample_t += 6.5
            else:
                candidates.append(
                    {
                        "t": t_mid,
                        "start": ev_start,
                        "end": ev_end,
                        "score": PipelineOrchestrator._local_action_score(timeline, t_mid, peak_score),
                        "source": "videomae",
                        "detail_order": 0,
                        "zone": "Primary view",
                    }
                )
        # Add close-call VideoMAE peak if no formal alert fired
        if not candidates and action.get("topScore", 0.0) >= 0.20:
            candidates.append(
                {
                    "t": action["topTime"],
                    "start": max(0.0, action["topTime"] - 1.5),
                    "end": action["topTime"] + 1.5,
                    "score": action["topScore"],
                    "source": "videomae_close",
                    "zone": "Primary view",
                }
            )
        # Add spatial cluster events that don't overlap existing candidates
        for ce in spatial.get("clusterEvents", []):
            t_mid = round((ce["start"] + ce["end"]) / 2.0, 2)
            if not any(abs(c["t"] - t_mid) < 2.0 for c in candidates):
                candidates.append(
                    {
                        "t": t_mid,
                        "start": ce["start"],
                        "end": ce["end"],
                        "score": 0.45,
                        "source": "cluster",
                        "zone": ce["zone"],
                    }
                )
        # Add crowd surge events that don't overlap existing candidates
        for ev in spatial.get("events", []):
            if ev.get("type") != "CROWD_SURGE":
                continue
            t_ev = float(ev["t"])
            if not any(abs(c["t"] - t_ev) < 2.0 for c in candidates):
                candidates.append(
                    {
                        "t": round(t_ev, 2),
                        "start": max(0.0, t_ev - 1.5),
                        "end": t_ev + 2.5,
                        "score": 0.40,
                        "source": "surge",
                        "zone": ev.get("zone", "Primary view"),
                    }
                )
        # Add high-motion peaks for supplementary visual diversity
        for mp in spatial.get("motionPeaks", []):
            t_mp = float(mp["t"])
            if not any(abs(c["t"] - t_mp) < 2.5 for c in candidates):
                candidates.append(
                    {
                        "t": t_mp,
                        "start": max(0.0, t_mp - 1.5),
                        "end": t_mp + 2.0,
                        "score": 0.25,
                        "source": "motion",
                        "zone": "Primary view",
                    }
                )
        # Fuse YOLO-Pose and ByteTrack (encirclement/rush) cues + tight ROIs into
        # overlapping candidates, or add standalone candidates when no spike overlaps.
        cue_sources = [
            ("pose", pe, 0.82 if pe.get("type") == "POSE_STRIKE" else 0.78, 3)
            for pe in spatial.get("poseEvents", [])
        ] + [
            ("track", te, 0.72 if te.get("type") == "ENCIRCLEMENT" else 0.68, 2)
            for te in spatial.get("trackEvents", [])
        ]
        for src_kind, ev, fallback_score, roi_rank in cue_sources:
            t_mid = round((ev["start"] + ev["end"]) / 2.0, 2)
            ev_type = str(ev.get("type", src_kind.upper()))
            matched = False
            for c in candidates:
                if abs(c["t"] - t_mid) <= 2.5 or (ev["start"] - 1.0 <= c["t"] <= ev["end"] + 1.0):
                    matched = True
                    cues = c.setdefault("cues", [])
                    if ev_type not in cues:
                        cues.append(ev_type)
                    if ev.get("roi") and (not c.get("roi") or c.get("_roi_rank", 0) < roi_rank):
                        c["roi"] = ev["roi"]
                        c["_roi_rank"] = roi_rank
                    if ev.get("zone") and c.get("zone") == "Primary view":
                        c["zone"] = ev["zone"]
            if not matched:
                candidates.append(
                    {
                        "t": t_mid,
                        "start": ev["start"],
                        "end": ev["end"],
                        "score": fallback_score,
                        "source": src_kind,
                        "zone": ev.get("zone", "Primary view"),
                        "roi": ev.get("roi"),
                        "cues": [ev_type],
                        "_roi_rank": roi_rank,
                    }
                )
        # Attach per-second active ROI to any candidate that lacks an explicit ROI
        roi_by_sec = spatial.get("roiBySec", {})
        for c in candidates:
            c.pop("_roi_rank", None)
            if not c.get("roi"):
                sec_key = int(c["t"])
                roi = roi_by_sec.get(sec_key) or roi_by_sec.get(str(sec_key))
                if roi:
                    c["roi"] = roi
        candidates.sort(key=lambda c: c["t"])
        return candidates

    @staticmethod
    def _build_camex_payload(
        job_id: str,
        feed_id: str,
        spatial: dict[str, Any],
        action: dict[str, Any],
        vlm: dict[str, Any],
    ) -> dict[str, Any]:
        alerts = [
            {
                "t": a["t"],
                "severity": a["severity"],
                "category": a.get("category", "ALTERCATION"),
                "zone": a["zone"],
                "headline": a["headline"],
                "description": a["description"],
                "thumb": f"/media/{job_id}/thumbs/{a['thumb_name']}",
            }
            for a in vlm["alerts"]
        ]
        kpi = dict(spatial["kpi"])
        kpi["incidentCount"] = len(alerts)

        return {
            "jobId": job_id,
            "video": f"/media/{job_id}/video",
            "heatmap": f"/media/{job_id}/heatmap.jpg",
            "feedId": feed_id,
            "fps": spatial["fps"],
            "duration": spatial["duration"],
            "width": spatial["width"],
            "height": spatial["height"],
            "incidentWindows": vlm["incidentWindows"],
            "alerts": alerts,
            "occupancy": spatial["occupancy"],
            "events": spatial["events"],
            "kpi": kpi,
            "insights": vlm["insights"],
            "sceneType": vlm["sceneType"],
            "actionTimeline": action.get("timeline", {"t": [], "p": []}),
            "vlmUsed": vlm.get("vlmUsed", False),
        }
