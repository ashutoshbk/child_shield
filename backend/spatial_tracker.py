"""Scenario-agnostic spatial & occupancy tracker using YOLOv8n + ByteTrack."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np


def _tight_roi(
    boxes: list[tuple[float, float, float, float]],
    width: int,
    height: int,
    pad_ratio: float = 0.10,
    min_frac: float = 0.12,
) -> tuple[float, float, float, float]:
    """Compute a tight normalized [x1, y1, x2, y2] box preserving natural incident aspect ratio."""
    w_safe = max(1, width)
    h_safe = max(1, height)
    x1 = min(b[0] for b in boxes) / w_safe
    y1 = min(b[1] for b in boxes) / h_safe
    x2 = max(b[2] for b in boxes) / w_safe
    y2 = max(b[3] for b in boxes) / h_safe

    bw = max(min_frac, (x2 - x1) * (1.0 + 2.0 * pad_ratio))
    bh = max(min_frac, (y2 - y1) * (1.0 + 2.0 * pad_ratio))
    bw = min(1.0, bw)
    bh = min(1.0, bh)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    nx1 = max(0.0, min(1.0 - bw, cx - bw / 2.0))
    ny1 = max(0.0, min(1.0 - bh, cy - bh / 2.0))
    return (round(nx1, 3), round(ny1, 3), round(min(1.0, nx1 + bw), 3), round(min(1.0, ny1 + bh), 3))


def _select_incident_boxes(
    strike_boxes: list[tuple[float, float, float, float]],
    down_boxes: list[tuple[float, float, float, float]],
    rush_boxes: list[tuple[float, float, float, float]],
    encircle_boxes: list[tuple[float, float, float, float]],
    cluster_boxes: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Union active high-signal cue boxes and pick the dominant spatial component."""
    primary = strike_boxes + down_boxes + rush_boxes + encircle_boxes
    pool = primary if primary else cluster_boxes
    if not pool:
        return []

    # Deduplicate near-identical box tuples while preserving order
    unique: list[tuple[float, float, float, float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for b in pool:
        key = (int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3])))
        if key not in seen:
            seen.add(key)
            unique.append(b)
    if len(unique) <= 1:
        return unique

    # Partition into connected spatial components so opposite-side events don't merge into a full-frame box
    n = len(unique)
    centers = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in unique]
    heights = [max(20.0, b[3] - b[1]) for b in unique]
    visited = [False] * n
    components: list[list[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for j in range(n):
                if visited[j]:
                    continue
                dist = math.hypot(centers[cur][0] - centers[j][0], centers[cur][1] - centers[j][1])
                if dist <= 1.35 * max(heights[cur], heights[j]):
                    visited[j] = True
                    stack.append(j)
        components.append(comp)

    best_comp = max(
        components,
        key=lambda comp: (
            len(comp),
            sum((unique[idx][2] - unique[idx][0]) * (unique[idx][3] - unique[idx][1]) for idx in comp),
        ),
    )
    return [unique[idx] for idx in best_comp]


def _postprocess_frame_tracks(
    raw_samples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Filter 1-frame flickers, bridge brief occlusion gaps, and smooth box trajectories."""
    if not raw_samples:
        return []

    n_samples = len(raw_samples)
    # 1. Count appearances and peak confidence per track ID to drop isolated false positives
    track_counts: dict[int, int] = defaultdict(int)
    track_max_conf: dict[int, float] = defaultdict(float)
    for sample in raw_samples:
        for tid, _x1, _y1, _x2, _y2, _role, conf in sample["items"]:
            track_counts[tid] += 1
            if conf > track_max_conf[tid]:
                track_max_conf[tid] = conf

    valid_ids = {
        tid
        for tid, cnt in track_counts.items()
        if n_samples < 4 or cnt >= 3 or track_max_conf[tid] >= 0.30
    }

    # 2. Index per-track observations by sample index for gap bridging & smoothing
    per_track: dict[int, list[tuple[int, float, float, float, float, int]]] = defaultdict(list)
    for s_idx, sample in enumerate(raw_samples):
        for tid, x1, y1, x2, y2, role, _conf in sample["items"]:
            if tid in valid_ids:
                per_track[tid].append((s_idx, x1, y1, x2, y2, role))

    # 3. Bridge gaps <= 0.55s (up to 5 missing samples) and apply velocity-aware bidirectional smoothing
    frame_boxes: list[list[list[Any]]] = [[] for _ in range(n_samples)]
    for tid, obs in per_track.items():
        if not obs:
            continue
        filled: list[tuple[int, float, float, float, float, int]] = [obs[0]]
        for cur in obs[1:]:
            prev = filled[-1]
            gap_idx = cur[0] - prev[0]
            gap_t = raw_samples[cur[0]]["t"] - raw_samples[prev[0]]["t"]
            if 1 < gap_idx <= 5 and gap_t <= 0.55:
                for step_i in range(1, gap_idx):
                    frac = step_i / gap_idx
                    filled.append(
                        (
                            prev[0] + step_i,
                            prev[1] + (cur[1] - prev[1]) * frac,
                            prev[2] + (cur[2] - prev[2]) * frac,
                            prev[3] + (cur[3] - prev[3]) * frac,
                            prev[4] + (cur[4] - prev[4]) * frac,
                            1 if (prev[5] or cur[5]) else 0,
                        )
                    )
            filled.append(cur)

        # Velocity-adaptive smoothing across contiguous segments
        smoothed_coords: list[tuple[float, float, float, float]] = []
        for k, entry in enumerate(filled):
            _, x1, y1, x2, y2, _ = entry
            if k == 0 or (entry[0] - filled[k - 1][0]) > 1:
                smoothed_coords.append((x1, y1, x2, y2))
                continue
            px1, py1, px2, py2 = smoothed_coords[-1]
            cx_prev, cy_prev = (px1 + px2) * 0.5, (py1 + py2) * 0.5
            cx_cur, cy_cur = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            h_cur = max(0.02, y2 - y1)
            move_norm = math.hypot(cx_cur - cx_prev, cy_cur - cy_prev) / h_cur
            # Low alpha when standing still (eliminates jitter); high alpha when moving fast (low lag)
            alpha = 0.85 if move_norm >= 0.14 else 0.45
            smoothed_coords.append(
                (
                    px1 + alpha * (x1 - px1),
                    py1 + alpha * (y1 - py1),
                    px2 + alpha * (x2 - px2),
                    py2 + alpha * (y2 - py2),
                )
            )

        for entry, (sx1, sy1, sx2, sy2) in zip(filled, smoothed_coords):
            s_idx = entry[0]
            role = entry[5]
            frame_boxes[s_idx].append(
                [
                    int(tid),
                    round(float(max(0.0, min(1.0, sx1))), 3),
                    round(float(max(0.0, min(1.0, sy1))), 3),
                    round(float(max(0.0, min(1.0, sx2))), 3),
                    round(float(max(0.0, min(1.0, sy2))), 3),
                    int(role),
                ]
            )

    # 4. Assemble final compact frameTracks (all people start with role=0 green bystander)
    tracks_out: list[dict[str, Any]] = []
    for s_idx, sample in enumerate(raw_samples):
        boxes_at_t = sorted(frame_boxes[s_idx], key=lambda b: b[0])
        tracks_out.append({"t": round(float(sample["t"]), 2), "boxes": boxes_at_t})
    return tracks_out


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
                # High raised wrist clearly above shoulder (avoid static arm-swing / hand-holding false positives)
                if w_cur[1] <= sy - 0.05 * bh:
                    aggressive = True
                    break
            if w_prev is not None and dt > 0:
                speed = math.hypot(w_cur[0] - w_prev[0], w_cur[1] - w_prev[1]) / dt
                if speed > 1.05 * bh:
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
        # Reset YOLO/ByteTrack state so IDs and Kalman filters never leak across jobs
        if getattr(self.model, "predictor", None) is not None:
            self.model.predictor = None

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
        raw_track_samples: list[dict[str, Any]] = []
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
                motion_mask: Optional[np.ndarray] = None
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    motion_mask = (diff > 20).astype(np.float32)
                    energy = float(np.mean(motion_mask))
                    per_second_energy[sec].append(energy)
                prev_gray = gray

                # YOLOv8n + ByteTrack (class 0 = person) at higher resolution for small/seated/occluded people
                results = self.model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=0.14,
                    iou=0.55,
                    imgsz=1280,
                    half=(self.device == "cuda"),
                    device=self.device,
                    verbose=False,
                )

                boxes_xyxy: list[tuple[float, float, float, float]] = []
                box_confs: list[float] = []
                ids: list[int] = []
                kpts_data: Optional[np.ndarray] = None
                if results and results[0].boxes is not None:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = (
                        boxes.conf.cpu().tolist()
                        if boxes.conf is not None
                        else [0.5] * len(xyxy)
                    )
                    ids = (
                        boxes.id.int().cpu().tolist()
                        if boxes.id is not None
                        else list(range(len(xyxy)))
                    )
                    if getattr(results[0], "keypoints", None) is not None and results[0].keypoints.data is not None:
                        kpts_data = results[0].keypoints.data.cpu().numpy()
                    for box, tid, bconf in zip(xyxy, ids, confs):
                        x1, y1, x2, y2 = map(float, box)
                        boxes_xyxy.append((x1, y1, x2, y2))
                        box_confs.append(float(bconf))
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

                incident_boxes = _select_incident_boxes(
                    strike_boxes, down_boxes, rush_boxes, encircle_boxes, cluster_boxes
                )
                roi_boxes = incident_boxes or boxes_xyxy
                if roi_boxes:
                    per_second_rois[sec].append(_normalize_roi(roi_boxes, width, height))

                w_safe, h_safe = max(1, width), max(1, height)
                sample_items = [
                    (
                        int(tid),
                        b[0] / w_safe,
                        b[1] / h_safe,
                        b[2] / w_safe,
                        b[3] / h_safe,
                        0,
                        bconf,
                    )
                    for b, tid, bconf in zip(boxes_xyxy, ids, box_confs)
                ]
                raw_track_samples.append({"t": t, "items": sample_items})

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

        frame_tracks = _postprocess_frame_tracks(raw_track_samples)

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
            "frameTracks": frame_tracks,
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
