"""Scenario-agnostic spatial & occupancy tracker using YOLOv8n + ByteTrack."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np


def _normalize_roi(
    boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    pad_ratio: float = 0.22,
    min_frac: float = 0.38,
) -> tuple[float, float, float, float]:
    """Compute a padded, 16:9-friendly normalized [x1, y1, x2, y2] ROI around target boxes."""
    x1 = min(b[0] for b in boxes) / max(1, width)
    y1 = min(b[1] for b in boxes) / max(1, height)
    x2 = max(b[2] for b in boxes) / max(1, width)
    y2 = max(b[3] for b in boxes) / max(1, height)

    bw = max(min_frac, (x2 - x1) * (1.0 + 2.0 * pad_ratio))
    bh = max(min_frac, (y2 - y1) * (1.0 + 2.0 * pad_ratio))
    side = min(1.0, max(bw, bh))
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    nx1 = max(0.0, min(1.0 - side, cx - side / 2.0))
    ny1 = max(0.0, min(1.0 - side, cy - side / 2.0))
    return (round(nx1, 3), round(ny1, 3), round(min(1.0, nx1 + side), 3), round(min(1.0, ny1 + side), 3))


def _detect_pose_signals(
    boxes_xyxy: list[tuple[float, float, float, float]],
    ids: list[int],
    kpts_data: Optional[np.ndarray],
    prev_wrists: dict[int, tuple[tuple[float, float] | None, tuple[float, float] | None]],
    dt: float,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Identify aggressive wrist/arm strikes near others and horizontal/fallen postures."""
    strike_boxes: list[tuple[float, float, float, float]] = []
    down_boxes: list[tuple[float, float, float, float]] = []
    n = len(boxes_xyxy)
    if n == 0:
        return strike_boxes, down_boxes

    centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in boxes_xyxy]
    heights = [max(20.0, b[3] - b[1]) for b in boxes_xyxy]

    for i in range(n):
        bx1, by1, bx2, by2 = boxes_xyxy[i]
        bw = max(1.0, bx2 - bx1)
        bh = heights[i]
        tid = int(ids[i])

        kp = kpts_data[i] if kpts_data is not None and i < len(kpts_data) else None
        is_down = bw > 1.35 * bh
        if kp is not None and len(kp) >= 13:
            # Shoulders (5, 6) and hips (11, 12)
            sh_pts = [kp[idx] for idx in (5, 6) if kp[idx][2] >= 0.35]
            hip_pts = [kp[idx] for idx in (11, 12) if kp[idx][2] >= 0.35]
            if sh_pts and hip_pts:
                sh_x = sum(float(p[0]) for p in sh_pts) / len(sh_pts)
                sh_y = sum(float(p[1]) for p in sh_pts) / len(sh_pts)
                hip_x = sum(float(p[0]) for p in hip_pts) / len(hip_pts)
                hip_y = sum(float(p[1]) for p in hip_pts) / len(hip_pts)
                if abs(hip_y - sh_y) < 0.42 * max(1.0, abs(hip_x - sh_x)):
                    is_down = True

        if is_down:
            down_boxes.append(boxes_xyxy[i])

        if kp is None or len(kp) < 11:
            continue

        # Check proximity to any other person before flagging wrist motion
        near_other = any(
            j != i and math.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1]) < 1.25 * max(bh, heights[j])
            for j in range(n)
        )
        prev_lw, prev_rw = prev_wrists.get(tid, (None, None))
        cur_lw = (float(kp[9][0]), float(kp[9][1])) if kp[9][2] >= 0.35 else None
        cur_rw = (float(kp[10][0]), float(kp[10][1])) if kp[10][2] >= 0.35 else None
        prev_wrists[tid] = (cur_lw, cur_rw)

        if not near_other:
            continue

        aggressive = False
        for sh_idx, w_cur, w_prev in ((5, cur_lw, prev_lw), (6, cur_rw, prev_rw)):
            if w_cur is None:
                continue
            if kp[sh_idx][2] >= 0.35:
                sx, sy = float(kp[sh_idx][0]), float(kp[sh_idx][1])
                # Raised wrist at/above shoulder or extended arm strike
                if w_cur[1] <= sy + 0.04 * bh or math.hypot(w_cur[0] - sx, w_cur[1] - sy) > 0.42 * bh:
                    aggressive = True
                    break
            if w_prev is not None and dt > 0:
                speed = math.hypot(w_cur[0] - w_prev[0], w_cur[1] - w_prev[1]) / dt
                if speed > 1.25 * bh:
                    aggressive = True
                    break

        if aggressive:
            strike_boxes.append(boxes_xyxy[i])

    return strike_boxes, down_boxes


def _detect_track_dynamics(
    boxes_xyxy: list[tuple[float, float, float, float]],
    ids: list[int],
    t: float,
    track_history: dict[int, deque[tuple[float, float, float]]],
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Detect ByteTrack encirclement (>=3 surrounding a stationary person) and sudden rush convergence."""
    encircle_boxes: list[tuple[float, float, float, float]] = []
    rush_boxes: list[tuple[float, float, float, float]] = []
    n = len(boxes_xyxy)
    if n == 0:
        return encircle_boxes, rush_boxes

    centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in boxes_xyxy]
    heights = [max(20.0, b[3] - b[1]) for b in boxes_xyxy]
    velocities: list[tuple[float, float] | None] = [None] * n

    for i in range(n):
        tid = int(ids[i])
        cx, cy = centers[i]
        hist = track_history[tid]
        # Pick an anchor sample ~0.35s ago (at least 0.15s old) to suppress 1-frame bbox jitter
        anchor: tuple[float, float, float] | None = None
        for sample_t, sx, sy in hist:
            age = t - sample_t
            if 0.15 <= age <= 0.85:
                anchor = (sample_t, sx, sy)
        if anchor is not None:
            dt = t - anchor[0]
            velocities[i] = ((cx - anchor[1]) / dt, (cy - anchor[2]) / dt)
        hist.append((t, cx, cy))

    encircle_seen: set[int] = set()
    rush_seen: set[int] = set()

    for i in range(n):
        cx_i, cy_i = centers[i]
        bh_i = heights[i]
        vel_i = velocities[i]
        speed_norm = (math.hypot(vel_i[0], vel_i[1]) / bh_i) if vel_i is not None else 0.0

        # 1. Encirclement / cornering: >=3 neighbors spanning >=190 deg around a stationary person
        if n >= 4 and speed_norm <= 0.45:
            angles: list[float] = []
            neighbors: list[int] = []
            for j in range(n):
                if j == i:
                    continue
                dx = centers[j][0] - cx_i
                dy = centers[j][1] - cy_i
                dist = math.hypot(dx, dy)
                max_h = max(bh_i, heights[j])
                if 0.12 * bh_i < dist <= 1.45 * max_h:
                    neighbors.append(j)
                    angles.append(math.atan2(dy, dx))
            if len(neighbors) >= 3:
                angles.sort()
                gaps = [angles[k + 1] - angles[k] for k in range(len(angles) - 1)]
                gaps.append((2.0 * math.pi) - (angles[-1] - angles[0]))
                if max(gaps) <= math.radians(170.0):
                    for idx in [i, *neighbors]:
                        encircle_seen.add(idx)

        # 2. Sudden rush / convergence: fast-moving person closing rapidly toward another person
        if vel_i is not None and speed_norm >= 1.55:
            vx, vy = vel_i
            for j in range(n):
                if j == i:
                    continue
                rx = centers[j][0] - cx_i
                ry = centers[j][1] - cy_i
                dist = math.hypot(rx, ry)
                max_h = max(bh_i, heights[j])
                if 0.25 * bh_i < dist <= 3.2 * max_h:
                    closing_rate = ((vx * rx) + (vy * ry)) / dist
                    if closing_rate >= 1.15 * bh_i:
                        rush_seen.add(i)
                        rush_seen.add(j)

    encircle_boxes = [boxes_xyxy[idx] for idx in sorted(encircle_seen)]
    rush_boxes = [boxes_xyxy[idx] for idx in sorted(rush_seen)]
    return encircle_boxes, rush_boxes


class _IntervalTracker:
    """Groups consecutive spatial detection frames into bounded ROI-tagged events."""

    def __init__(self, event_type: str, min_duration: float):
        self.event_type = event_type
        self.min_duration = min_duration
        self.start: Optional[float] = None
        self.boxes: list[tuple[float, float, float, float]] = []

    def update(
        self,
        t: float,
        boxes: list[tuple[float, float, float, float]],
        width: int,
        height: int,
        out: list[dict[str, Any]],
    ) -> None:
        if boxes:
            if self.start is None:
                self.start = t
                self.boxes = list(boxes)
            else:
                self.boxes.extend(boxes)
        elif self.start is not None:
            if (t - self.start) >= self.min_duration and self.boxes:
                self._emit(t, width, height, out)
            self.start = None
            self.boxes = []

    def finalize(self, end_t: float, width: int, height: int, out: list[dict[str, Any]]) -> None:
        if self.start is not None and (end_t - self.start) >= self.min_duration and self.boxes:
            self._emit(end_t, width, height, out)

    def _emit(self, end_t: float, width: int, height: int, out: list[dict[str, Any]]) -> None:
        roi = _normalize_roi(self.boxes, width, height)
        out.append(
            {
                "start": round(float(self.start), 2),
                "end": round(end_t, 2),
                "type": self.event_type,
                "zone": _grid_zone_name((roi[0] + roi[2]) / 2.0, (roi[1] + roi[3]) / 2.0),
                "roi": roi,
            }
        )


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
        per_second_rois: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
        track_times: dict[int, list[float]] = defaultdict(list)
        cluster_events: list[dict[str, Any]] = []
        pose_events: list[dict[str, Any]] = []
        track_events: list[dict[str, Any]] = []
        prev_wrists: dict[int, tuple[tuple[float, float] | None, tuple[float, float] | None]] = {}
        track_history: dict[int, deque[tuple[float, float, float]]] = defaultdict(lambda: deque(maxlen=8))

        prev_gray: Optional[np.ndarray] = None
        prev_sample_t: Optional[float] = None
        active_cluster_start: Optional[float] = None
        active_cluster_peak_count = 0
        active_cluster_zone = "Center view"
        strike_tracker = _IntervalTracker("POSE_STRIKE", min_duration=0.4)
        down_tracker = _IntervalTracker("PERSON_DOWN", min_duration=1.5)
        encircle_tracker = _IntervalTracker("ENCIRCLEMENT", min_duration=0.6)
        rush_tracker = _IntervalTracker("RUSH", min_duration=0.3)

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
                ids: list[int] = []
                kpts_data: Optional[np.ndarray] = None
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    ids = (
                        boxes.id.int().cpu().tolist()
                        if boxes.id is not None
                        else list(range(len(xyxy)))
                    )
                    if getattr(results[0], "keypoints", None) is not None and results[0].keypoints.data is not None:
                        kpts_data = results[0].keypoints.data.cpu().numpy()
                    for box, tid in zip(xyxy, ids):
                        x1, y1, x2, y2 = map(float, box)
                        boxes_xyxy.append((x1, y1, x2, y2))
                        track_times[int(tid)].append(t)

                        # Accumulate foot/lower-center point into heatmap
                        fx = int(np.clip((x1 + x2) / 2.0, 0, width - 1))
                        fy = int(np.clip(y1 + (y2 - y1) * 0.85, 0, height - 1))
                        r = max(18, int((y2 - y1) * 0.22))
                        cv2.circle(heatmap_acc, (fx, fy), r, 1.0, -1)

                dt = (t - prev_sample_t) if prev_sample_t is not None else (step / src_fps)
                prev_sample_t = t
                strike_boxes, down_boxes = _detect_pose_signals(boxes_xyxy, ids, kpts_data, prev_wrists, dt)
                encircle_boxes, rush_boxes = _detect_track_dynamics(boxes_xyxy, ids, t, track_history)

                strike_tracker.update(t, strike_boxes, width, height, pose_events)
                down_tracker.update(t, down_boxes, width, height, pose_events)
                encircle_tracker.update(t, encircle_boxes, width, height, track_events)
                rush_tracker.update(t, rush_boxes, width, height, track_events)

                count = len(boxes_xyxy)
                per_second_counts[sec].append(count)

                # Proximity cluster check (scene-agnostic: pairs closer than 0.80 * max height)
                close_pairs = 0
                cluster_pts: list[tuple[float, float]] = []
                cluster_boxes: list[tuple[float, float, float, float]] = []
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
                                cluster_boxes.append(boxes_xyxy[i])
                                cluster_boxes.append(boxes_xyxy[j])

                roi_boxes = (
                    strike_boxes
                    or down_boxes
                    or rush_boxes
                    or encircle_boxes
                    or cluster_boxes
                    or boxes_xyxy
                )
                if roi_boxes:
                    per_second_rois[sec].append(_normalize_roi(roi_boxes, width, height))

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

        strike_tracker.finalize(duration, width, height, pose_events)
        down_tracker.finalize(duration, width, height, pose_events)
        encircle_tracker.finalize(duration, width, height, track_events)
        rush_tracker.finalize(duration, width, height, track_events)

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
        for te in track_events:
            events.append(
                {
                    "t": te["start"],
                    "type": te["type"],
                    "zone": te["zone"],
                    "count": None,
                    "dwell": round(te["end"] - te["start"], 1),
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

        roi_by_sec = {
            s: [
                round(sum(r[k] for r in rois) / len(rois), 3)
                for k in range(4)
            ]
            for s, rois in per_second_rois.items()
            if rois
        }

        return {
            "fps": round(src_fps, 2),
            "duration": round(duration, 2),
            "width": width,
            "height": height,
            "occupancy": occupancy,
            "clusterEvents": cluster_events,
            "poseEvents": pose_events,
            "trackEvents": track_events,
            "roiBySec": roi_by_sec,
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
                "encirclementEvents": sum(1 for te in track_events if te["type"] == "ENCIRCLEMENT"),
                "rushEvents": sum(1 for te in track_events if te["type"] == "RUSH"),
            },
        }

    @staticmethod
    def _save_heatmap(ref_frame: np.ndarray, acc: np.ndarray, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if np.max(acc) > 0:
            # Log-compress cumulative dwell so walkways remain visible while dense hotspots intensify
            compressed = np.log1p(acc)
            pos = compressed[compressed > 0]
            hi = max(float(np.percentile(pos, 96)) if len(pos) else 1.0, 1e-3)
            norm_f = np.clip(compressed / hi, 0.0, 1.0)
            norm_f = cv2.GaussianBlur(norm_f, (0, 0), sigmaX=7, sigmaY=7)

            # Custom Cool-Blue -> Warm-Amber -> Deep-Red thermal palette (BGR)
            stops = np.array([0.0, 0.42, 0.62, 1.0], dtype=np.float32)
            b_vals = np.array([182, 152, 66, 46], dtype=np.float32)
            g_vals = np.array([88, 102, 126, 62], dtype=np.float32)
            r_vals = np.array([38, 86, 208, 190], dtype=np.float32)

            overlay = np.stack(
                [
                    np.interp(norm_f, stops, b_vals),
                    np.interp(norm_f, stops, g_vals),
                    np.interp(norm_f, stops, r_vals),
                ],
                axis=-1,
            )
            alpha = 0.50
            blended = np.clip(ref_frame.astype(np.float32) * (1.0 - alpha) + overlay * alpha, 0, 255).astype(
                np.uint8
            )
        else:
            blended = ref_frame
        cv2.imwrite(str(out_path), blended)
