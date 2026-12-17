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

            analysis_video = playable_mp4 if playable_mp4.is_file() else video_path

            # Stage 1B: Spatial tracking (YOLOv8n + ByteTrack)
            self._emit_progress(job_id, "RUNNING", 5, "Waiting for GPU lock...")
            with self._gpu_lock:
                self._emit_progress(job_id, "RUNNING", 10, "Running YOLOv8n + ByteTrack...")
                spatial = self._get_spatial().analyze(
                    analysis_video,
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
                    action = self._get_action().analyze(analysis_video, on_threshold=0.45)
                    candidates = self._merge_candidates(action, spatial)

            # Stage 2: Extract distinct 2x2 temporal+zoom strips & analyze (chunked for >3m clips)
            self._emit_progress(job_id, "RUNNING", 85, "Extracting 2x2 zoom keyframes & analyzing with OpenAI...")
            if thumbs_dir.exists():
                shutil.rmtree(thumbs_dir, ignore_errors=True)
            vlm = analyze_video_with_vlm(
                analysis_video,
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
                        **({"roi": ev["roi"]} if ev.get("roi") else {}),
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
                                **({"roi": ev["roi"]} if ev.get("roi") else {}),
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
                        **({"roi": ev["roi"]} if ev.get("roi") else {}),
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
    def _box_matches_roi(box: list[Any], roi: list[float]) -> bool:
        """Return True if a tracked person box overlaps significantly with or is centered inside roi."""
        bx1, by1, bx2, by2 = float(box[1]), float(box[2]), float(box[3]), float(box[4])
        rx1, ry1, rx2, ry2 = float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])
        cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            return True
        ix1, iy1 = max(bx1, rx1), max(by1, ry1)
        ix2, iy2 = min(bx2, rx2), min(by2, ry2)
        if ix2 <= ix1 or iy2 <= iy1:
            return False
        inter = (ix2 - ix1) * (iy2 - iy1)
        b_area = max(1e-5, (bx2 - bx1) * (by2 - by1))
        return (inter / b_area) >= 0.45

    @staticmethod
    def _tight_norm_union(boxes: list[list[Any]], pad_ratio: float = 0.10, min_frac: float = 0.14) -> list[float]:
        """Compute tight padded normalized [x1, y1, x2, y2] around a list of [id, x1, y1, x2, y2, role] boxes."""
        x1 = min(float(b[1]) for b in boxes)
        y1 = min(float(b[2]) for b in boxes)
        x2 = max(float(b[3]) for b in boxes)
        y2 = max(float(b[4]) for b in boxes)
        bw = min(1.0, max(min_frac, (x2 - x1) * (1.0 + 2.0 * pad_ratio)))
        bh = min(1.0, max(min_frac, (y2 - y1) * (1.0 + 2.0 * pad_ratio)))
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        nx1 = max(0.0, min(1.0 - bw, cx - bw * 0.5))
        ny1 = max(0.0, min(1.0 - bh, cy - bh * 0.5))
        return [round(nx1, 3), round(ny1, 3), round(min(1.0, nx1 + bw), 3), round(min(1.0, ny1 + bh), 3)]

    @classmethod
    def _refine_incident_focus(
        cls,
        frame_tracks: list[dict[str, Any]],
        incident_windows: list[dict[str, Any]],
        alerts: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Map gpt-6-luna incidentBox ROIs onto tracked people, keeping bystanders green (role=0)."""
        tracks = [
            {
                "t": item["t"],
                "boxes": [[int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), 0] for b in item.get("boxes", [])],
            }
            for item in frame_tracks
        ]
        windows = [dict(w) for w in incident_windows]
        if not tracks or not windows:
            return tracks, windows

        sev_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        ordered_windows = sorted(
            windows,
            key=lambda w: (
                sev_rank.get(str(w.get("severity", "LOW")).upper(), 0),
                -(float(w["end"]) - float(w["start"])),
            ),
        )

        for win in ordered_windows:
            w_start = float(win["start"])
            w_end = float(win["end"])
            win_alerts = [
                a for a in alerts if (w_start - 1.0) <= float(a["t"]) <= (w_end + 1.0)
            ]

            vlm_roi: Optional[list[float]] = win.get("roi")
            if not vlm_roi:
                for a in win_alerts:
                    if a.get("roi"):
                        vlm_roi = list(a["roi"])
                        break
            if not vlm_roi or len(vlm_roi) != 4:
                continue

            win["roi"] = [round(float(v), 3) for v in vlm_roi]
            seed_times = [float(a["t"]) for a in win_alerts if a.get("roi")] or [(w_start + w_end) * 0.5]
            locked_ids: set[int] = set()
            for st in seed_times:
                for tr in tracks:
                    if abs(float(tr["t"]) - st) <= 0.55:
                        for box in tr["boxes"]:
                            if cls._box_matches_roi(box, vlm_roi):
                                locked_ids.add(int(box[0]))

            vcx = (float(vlm_roi[0]) + float(vlm_roi[2])) * 0.5
            vcy = (float(vlm_roi[1]) + float(vlm_roi[3])) * 0.5
            prev_focus: list[float] | None = None

            for tr in tracks:
                t_val = float(tr["t"])
                if not (w_start - 0.1 <= t_val <= w_end + 0.1):
                    continue
                for b in tr["boxes"]:
                    b[5] = 0
                matched_boxes: list[list[Any]] = []
                for box in tr["boxes"]:
                    tid = int(box[0])
                    bcx = (float(box[1]) + float(box[3])) * 0.5
                    bcy = (float(box[2]) + float(box[4])) * 0.5
                    near_vlm = ((bcx - vcx) ** 2 + (bcy - vcy) ** 2) ** 0.5 <= 0.28
                    if (tid in locked_ids and near_vlm) or (not locked_ids and cls._box_matches_roi(box, vlm_roi)):
                        box[5] = 1
                        matched_boxes.append(box)

                raw_focus = (
                    cls._tight_norm_union(matched_boxes, pad_ratio=0.05, min_frac=0.10)
                    if matched_boxes
                    else list(vlm_roi)
                )
                if prev_focus is not None:
                    alpha = 0.60
                    smooth = [
                        round(prev_focus[k] + alpha * (raw_focus[k] - prev_focus[k]), 3)
                        for k in range(4)
                    ]
                else:
                    smooth = [round(float(v), 3) for v in raw_focus]
                prev_focus = smooth
                tr["focus"] = smooth

        return tracks, windows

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
                **({"roi": a["roi"]} if a.get("roi") else {}),
            }
            for a in vlm["alerts"]
        ]
        refined_tracks, refined_windows = PipelineOrchestrator._refine_incident_focus(
            spatial.get("frameTracks", []),
            vlm["incidentWindows"],
            alerts,
        )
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
            "incidentWindows": refined_windows,
            "alerts": alerts,
            "occupancy": spatial["occupancy"],
            "frameTracks": refined_tracks,
            "events": spatial["events"],
            "kpi": kpi,
            "insights": vlm["insights"],
            "sceneType": vlm["sceneType"],
            "actionTimeline": action.get("timeline", {"t": [], "p": []}),
            "vlmUsed": vlm.get("vlmUsed", False),
        }
