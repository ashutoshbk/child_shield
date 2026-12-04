"""Scenario-agnostic spatial & occupancy tracker using YOLOv8n + ByteTrack."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np


def _grid_zone_name(cx_norm: float, cy_norm: float) -> str:
    """Convert normalized (0..1, 0..1) coordinates into a human-readable frame zone."""
    horiz = "Left" if cx_norm < 0.33 else "Right" if cx_norm > 0.66 else "Center"
    vert = "Upper" if cy_norm < 0.33 else "Lower" if cy_norm > 0.66 else "Middle"
    if horiz == "Center" and vert == "Middle":
        return "Center view"
    return f"{vert}-{horiz.lower()} zone"


class SpatialTracker:
    """Tracks people, occupancy, proximity clusters, motion energy, and heatmaps."""

    def __init__(self, model_path: str = "yolov8n.pt", device: str = "cuda"):
        from ultralytics import YOLO

        self.device = device
        self.model = YOLO(model_path)

    def analyze(
        self,
        video_path: Path,
        heatmap_out: Path,
        sample_fps: float = 10.0,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
        duration = total_frames / src_fps

        step = max(1, int(round(src_fps / sample_fps)))
        heatmap_acc = np.zeros((height, width), dtype=np.float32)
        ref_frame: Optional[np.ndarray] = None

        per_second_counts: dict[int, list[int]] = defaultdict(list)
        per_second_energy: dict[int, list[float]] = defaultdict(list)
        track_times: dict[int, list[float]] = defaultdict(list)
        cluster_events: list[dict[str, Any]] = []

        prev_gray: Optional[np.ndarray] = None
        active_cluster_start: Optional[float] = None
        active_cluster_peak_count = 0
        active_cluster_zone = "Center view"

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                t = frame_idx / src_fps
                sec = int(t)

                if ref_frame is None and t >= min(2.0, duration * 0.1):
                    ref_frame = frame.copy()

                # Motion energy
                gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180))
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    energy = float(np.mean(diff > 20))
                    per_second_energy[sec].append(energy)
                prev_gray = gray

                # YOLOv8n + ByteTrack (class 0 = person) at higher resolution for small/occluded people
                results = self.model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=0.20,
                    iou=0.55,
                    imgsz=960,
                    half=(self.device == "cuda"),
                    device=self.device,
                    verbose=False,
                )

                boxes_xyxy: list[tuple[float, float, float, float]] = []
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    ids = (
                        boxes.id.int().cpu().tolist()
                        if boxes.id is not None
                        else list(range(len(xyxy)))
                    )
                    for box, tid in zip(xyxy, ids):
                        x1, y1, x2, y2 = map(float, box)
                        boxes_xyxy.append((x1, y1, x2, y2))
                        track_times[int(tid)].append(t)

                        # Accumulate foot/lower-center point into heatmap
                        fx = int(np.clip((x1 + x2) / 2.0, 0, width - 1))
                        fy = int(np.clip(y1 + (y2 - y1) * 0.85, 0, height - 1))
                        r = max(12, int((y2 - y1) * 0.18))
                        cv2.circle(heatmap_acc, (fx, fy), r, 1.0, -1)

                count = len(boxes_xyxy)
                per_second_counts[sec].append(count)

                # Proximity cluster check (scene-agnostic: pairs closer than 0.65 * avg height)
                close_pairs = 0
                cluster_pts: list[tuple[float, float]] = []
                if count >= 2:
                    centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in boxes_xyxy]
                    heights = [max(20.0, b[3] - b[1]) for b in boxes_xyxy]
                    for i in range(count):
                        for j in range(i + 1, count):
                            dist = math.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1])
                            thresh = 0.80 * max(heights[i], heights[j])
                            if dist < thresh:
                                close_pairs += 1
                                cluster_pts.append(centers[i])
                                cluster_pts.append(centers[j])

                if close_pairs >= 1:
                    if active_cluster_start is None:
                        active_cluster_start = t
                        active_cluster_peak_count = close_pairs
                    else:
                        active_cluster_peak_count = max(active_cluster_peak_count, close_pairs)
                    if cluster_pts:
                        mx = sum(p[0] for p in cluster_pts) / len(cluster_pts) / width
                        my = sum(p[1] for p in cluster_pts) / len(cluster_pts) / height
                        active_cluster_zone = _grid_zone_name(mx, my)
                else:
                    if active_cluster_start is not None and (t - active_cluster_start) >= 1.0:
                        cluster_events.append(
                            {
                                "start": round(active_cluster_start, 2),
                                "end": round(t, 2),
                                "zone": active_cluster_zone,
                                "pairIntensity": active_cluster_peak_count,
                            }
                        )
                    active_cluster_start = None
                    active_cluster_peak_count = 0

                if progress_cb and frame_idx % (step * 5) == 0:
                    pct = min(99, int((frame_idx / total_frames) * 100))
                    progress_cb(pct, f"Tracking people & occupancy ({pct}%)")

            frame_idx += 1

        if active_cluster_start is not None and (duration - active_cluster_start) >= 1.0:
            cluster_events.append(
                {
                    "start": round(active_cluster_start, 2),
                    "end": round(duration, 2),
                    "zone": active_cluster_zone,
                    "pairIntensity": active_cluster_peak_count,
                }
            )

        cap.release()

        # Render heatmap.jpg
        if ref_frame is None:
            ref_frame = np.zeros((height, width, 3), dtype=np.uint8)
        self._save_heatmap(ref_frame, heatmap_acc, heatmap_out)

        # Build 1-second occupancy series
        max_sec = max(1, int(math.ceil(duration)))
        occupancy: list[dict[str, Any]] = []
        last_c = 0
        for s in range(max_sec):
            vals = per_second_counts.get(s)
            c = int(round(sum(vals) / len(vals))) if vals else last_c
            last_c = c
            occupancy.append({"t": s, "count": c})

        counts = [o["count"] for o in occupancy] or [0]
        avg_occ = round(sum(counts) / len(counts))
        peak_occ = max(counts)
        min_occ = min(counts)

        # 5-second peak window
        best_win = {"start": 0.0, "end": min(5.0, duration), "avg": float(avg_occ), "max": peak_occ}
        if len(counts) >= 5:
            best_avg = -1.0
            for i in range(0, len(counts) - 4):
                w = counts[i : i + 5]
                w_avg = sum(w) / 5.0
                if w_avg > best_avg:
                    best_avg = w_avg
                    best_win = {
                        "start": float(i),
                        "end": float(i + 4.9),
                        "avg": round(w_avg, 1),
                        "max": max(w),
                    }

        # Track stats (lingering = present > max(8s, 20% of clip))
        linger_thresh = max(8.0, duration * 0.20)
        lingering_tracks = 0
        transit_tracks = 0
        events: list[dict[str, Any]] = []

        for tid, times in track_times.items():
            dwell = max(times) - min(times)
            if dwell >= linger_thresh:
                lingering_tracks += 1
            else:
                transit_tracks += 1

        # Relative surge events (count > mean + 1.5 * std and >= 3)
        mean_c = float(np.mean(counts))
        std_c = float(np.std(counts))
        surge_thresh = max(3.0, mean_c + 1.5 * std_c)
        in_surge = False
        for o in occupancy:
            if o["count"] >= surge_thresh and not in_surge:
                in_surge = True
                events.append(
                    {
                        "t": float(o["t"]),
                        "type": "CROWD_SURGE",
                        "zone": "Primary view",
                        "count": o["count"],
                        "dwell": None,
                    }
                )
            elif o["count"] < surge_thresh * 0.85:
                in_surge = False

        for ce in cluster_events:
            events.append(
                {
                    "t": ce["start"],
                    "type": "CLUSTER_PROXIMITY",
                    "zone": ce["zone"],
                    "count": None,
                    "dwell": round(ce["end"] - ce["start"], 1),
                }
            )
        events.sort(key=lambda e: e["t"])

        # Top local motion-energy peaks spaced at least 3s apart for supplementary keyframe diversity
        sec_energy = [
            (s, sum(per_second_energy[s]) / len(per_second_energy[s]))
            for s in sorted(per_second_energy.keys())
            if per_second_energy[s]
        ]
        motion_peaks: list[dict[str, Any]] = []
        if sec_energy:
            e_vals = [e for _, e in sec_energy]
            e_thresh = float(np.mean(e_vals) + 0.35 * np.std(e_vals))
            for s, e in sorted(sec_energy, key=lambda item: item[1], reverse=True):
                if e < e_thresh and len(motion_peaks) >= 4:
                    break
                if not any(abs(mp["t"] - float(s)) < 3.0 for mp in motion_peaks):
                    motion_peaks.append(
                        {"t": round(float(s) + 0.5, 2), "energy": round(e, 4)}
                    )
                if len(motion_peaks) >= 10:
                    break
            motion_peaks.sort(key=lambda mp: mp["t"])

        return {
            "fps": round(src_fps, 2),
            "duration": round(duration, 2),
            "width": width,
            "height": height,
            "occupancy": occupancy,
            "clusterEvents": cluster_events,
            "motionPeaks": motion_peaks,
            "events": events,
            "kpi": {
                "avgOccupancy": avg_occ,
                "peakOccupancy": peak_occ,
                "minOccupancy": min_occ,
                "peakWindow": best_win,
                "uniquePeople": len(track_times),
                "transitTracks": transit_tracks,
                "lingeringTracks": lingering_tracks,
                "clusterEvents": len(cluster_events),
                "surgeEvents": sum(1 for e in events if e["type"] == "CROWD_SURGE"),
            },
        }

    @staticmethod
    def _save_heatmap(ref_frame: np.ndarray, acc: np.ndarray, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if np.max(acc) > 0:
            blurred = cv2.GaussianBlur(acc, (0, 0), sigmaX=25, sigmaY=25)
            norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
            mask = (norm > 25).astype(np.float32)[..., None]
            blended = (ref_frame * (1.0 - 0.55 * mask) + colored * (0.55 * mask)).astype(np.uint8)
        else:
            blended = ref_frame
        cv2.imwrite(str(out_path), blended)
