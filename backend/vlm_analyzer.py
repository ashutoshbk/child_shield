"""Stage 2: Single-call low-cost OpenAI Vision analyzer with local fallback."""

from __future__ import annotations

import base64
import math
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .openai_utils import DEFAULT_OPENAI_MODEL, create_json_completion


def _resize_and_encode(frame: np.ndarray, max_side: int = 512) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")


_SOURCE_PRIORITY = {
    "videomae": 6,
    "pose": 5,
    "track": 5,
    "videomae_close": 5,
    "pre_incident": 4,
    "cluster": 4,
    "surge": 3,
    "videomae_detail": 2,
    "motion": 1,
    "scene": 0,
    "scene_fill": 0,
}


def _frame_signature(frame: np.ndarray) -> np.ndarray:
    """Return a blurred 160x90 grayscale signature for fast visual similarity checks."""
    gray = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def _is_visually_distinct(sig: np.ndarray, kept_sigs: list[np.ndarray]) -> bool:
    """Reject duplicate, near-identical, or minimal-change frames against already-selected frames."""
    for prev in kept_sigs:
        diff = cv2.absdiff(sig, prev)
        mad = float(np.mean(diff)) / 255.0
        if mad < 0.012:
            return False
        changed_ratio = float(np.mean(diff > 16))
        # Check localized 3x5 grid blocks (30x32 px each) so small-region activity in wide CCTV is preserved
        block_max = float(np.max(diff.reshape(3, 30, 5, 32).mean(axis=(1, 3)))) / 255.0
        if mad < 0.022 and changed_ratio < 0.035 and block_max < 0.065:
            return False
    return True


def _snap_to_peak_motion(
    cap: cv2.VideoCapture,
    t_center: float,
    fps: float,
    total_frames: int,
    radius: float = 1.5,
    step: float = 0.5,
) -> float:
    """Pick the timestamp in [t-radius, t+radius] balancing peak local motion and frame sharpness."""
    duration = total_frames / fps
    samples: list[tuple[float, float, float]] = []
    t = max(0.4, t_center - radius)
    limit = min(duration - 0.1, t_center + radius)
    while t <= limit:
        i1 = int(np.clip((t - 0.35) * fps, 0, total_frames - 1))
        i2 = int(np.clip(t * fps, 0, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i1)
        ok1, f1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, i2)
        ok2, f2 = cap.read()
        if ok1 and ok2 and f1 is not None and f2 is not None:
            g1 = cv2.cvtColor(cv2.resize(f1, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(cv2.resize(f2, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(g1, g2)
            block_max = float(np.max(diff.reshape(3, 30, 5, 32).mean(axis=(1, 3))))
            g2_hi = cv2.cvtColor(cv2.resize(f2, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(g2_hi, cv2.CV_64F).var())
            samples.append((round(t, 2), block_max, sharpness))
        t += step

    if not samples:
        return t_center

    med_sharp = float(np.median([s[2] for s in samples]))
    filtered = [s for s in samples if s[2] >= 0.45 * med_sharp] or samples
    max_motion = max(s[1] for s in filtered) or 1.0
    max_sharp = max(s[2] for s in filtered) or 1.0
    best = max(
        filtered,
        key=lambda s: 0.75 * (s[1] / max_motion) + 0.25 * (s[2] / max_sharp),
    )
    return best[0]


def _resolve_action_roi(
    item: dict[str, Any],
    cap: cv2.VideoCapture,
    frame_t: np.ndarray,
    t: float,
    fps: float,
    total_frames: int,
) -> tuple[float, float, float, float]:
    """Return a normalized [x1, y1, x2, y2] ROI from spatial tracking or fallback motion diff."""
    roi = item.get("roi")
    if isinstance(roi, (list, tuple)) and len(roi) == 4:
        x1, y1, x2, y2 = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
        if x2 - x1 >= 0.15 and y2 - y1 >= 0.15:
            return (max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2))

    # Fallback: locate dominant motion cluster against frame 0.4s earlier
    prev_idx = int(np.clip((t - 0.4) * fps, 0, total_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
    ok_prev, f_prev = cap.read()
    if ok_prev and f_prev is not None:
        g_cur = cv2.cvtColor(cv2.resize(frame_t, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g_prv = cv2.cvtColor(cv2.resize(f_prev, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = cv2.absdiff(g_cur, g_prv) > 22
        ys, xs = np.where(mask)
        if len(xs) >= 40:
            x1, x2 = float(np.percentile(xs, 10)) / 160.0, float(np.percentile(xs, 90)) / 160.0
            y1, y2 = float(np.percentile(ys, 10)) / 90.0, float(np.percentile(ys, 90)) / 90.0
            side = min(1.0, max(0.42, (x2 - x1) * 1.4, (y2 - y1) * 1.4))
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            nx1 = max(0.0, min(1.0 - side, cx - side / 2.0))
            ny1 = max(0.0, min(1.0 - side, cy - side / 2.0))
            return (round(nx1, 3), round(ny1, 3), round(min(1.0, nx1 + side), 3), round(min(1.0, ny1 + side), 3))

    return (0.12, 0.12, 0.88, 0.88)


def _stamp_panel(panel: np.ndarray, label: str) -> np.ndarray:
    """Draw a compact dark label pill in the top-left corner of a strip panel."""
    out = panel.copy()
    cv2.rectangle(out, (6, 6), (6 + max(64, len(label) * 9 + 12), 28), (15, 18, 24), -1)
    cv2.putText(out, label, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 242, 250), 1, cv2.LINE_AA)
    return out


def _build_vlm_strip(
    cap: cv2.VideoCapture,
    t: float,
    fps: float,
    total_frames: int,
    frame_t: np.ndarray,
    roi: tuple[float, float, float, float],
) -> np.ndarray:
    """Build a 1024x576 2x2 grid: [FULL t, ZOOM t-0.4s, ZOOM t, ZOOM t+0.4s]."""
    cw, ch = 512, 288
    duration = total_frames / fps
    h, w = frame_t.shape[:2]

    def _read_frame(ts: float) -> np.ndarray:
        if abs(ts - t) < 1e-3:
            return frame_t
        idx = int(np.clip(ts * fps, 0, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        return f if ok and f is not None else frame_t

    rx1 = int(np.clip(roi[0] * w, 0, max(0, w - 2)))
    ry1 = int(np.clip(roi[1] * h, 0, max(0, h - 2)))
    rx2 = int(np.clip(roi[2] * w, rx1 + 2, w))
    ry2 = int(np.clip(roi[3] * h, ry1 + 2, h))

    def _crop_zoom(src: np.ndarray) -> np.ndarray:
        crop = src[ry1:ry2, rx1:rx2]
        return cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)

    full_vis = frame_t.copy()
    cv2.rectangle(full_vis, (rx1, ry1), (rx2, ry2), (240, 210, 40), 3)
    tl = _stamp_panel(cv2.resize(full_vis, (cw, ch), interpolation=cv2.INTER_AREA), f"FULL {t:.1f}s")
    tr = _stamp_panel(_crop_zoom(_read_frame(max(0.0, t - 0.4))), "ZOOM -0.4s")
    bl = _stamp_panel(_crop_zoom(frame_t), "ZOOM 0.0s")
    br = _stamp_panel(_crop_zoom(_read_frame(min(duration, t + 0.4))), "ZOOM +0.4s")

    return np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])])


def extract_alert_keyframes(
    video_path: Path,
    candidates: list[dict[str, Any]],
    thumbs_dir: Path,
    max_frames: int = 10,
    thumb_prefix: str = "alert",
    time_bounds: Optional[tuple[float, float]] = None,
) -> list[dict[str, Any]]:
    """Extract up to max_frames visually distinct 2x2 temporal+zoom keyframes from candidates."""
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    duration = total / fps
    win_start, win_end = time_bounds if time_bounds is not None else (0.0, duration)
    win_dur = max(0.5, win_end - win_start)

    pool = list(candidates)
    if not pool:
        count = max(2, min(max_frames, int(max(2, win_dur // 2))))
        pool = [
            {
                "t": round(win_start + win_dur * (i + 0.5) / count, 2),
                "source": "scene",
                "score": 0.0,
                "zone": "Primary view",
            }
            for i in range(count)
        ]
    elif len(pool) < max_frames and win_dur >= 3.0:
        # Add evenly-spaced fallback timestamps so visual dedup can still deliver up to max_frames distinct views
        for i in range(max_frames):
            t_fill = round(win_start + win_dur * (i + 0.5) / max_frames, 2)
            if not any(abs(float(c["t"]) - t_fill) < 2.0 for c in pool):
                pool.append(
                    {
                        "t": t_fill,
                        "source": "scene_fill",
                        "score": 0.10,
                        "zone": "Primary view",
                    }
                )

    prioritized = sorted(
        pool,
        key=lambda c: (
            -_SOURCE_PRIORITY.get(str(c.get("source", "")), 0),
            int(c.get("detail_order", 0)),
            -float(c.get("score", 0.0)),
            float(c.get("t", 0.0)),
        ),
    )

    kept: list[tuple[dict[str, Any], np.ndarray]] = []
    kept_sigs: list[np.ndarray] = []

    for item in prioritized:
        if len(kept) >= max_frames:
            break
        t = float(item["t"])
        if str(item.get("source", "")).startswith(("videomae", "pose", "track")) and float(item.get("score", 0.0)) >= 0.68:
            t = _snap_to_peak_motion(cap, t, fps, total)
        frame_idx = int(np.clip(t * fps, 0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        sig = _frame_signature(frame)
        if not _is_visually_distinct(sig, kept_sigs):
            continue

        kept_sigs.append(sig)
        kept.append(({**item, "t": t}, frame))

    # Sort chronologically so VLM timeline & UI alerts appear in time order
    kept.sort(key=lambda pair: float(pair[0]["t"]))

    extracted: list[dict[str, Any]] = []
    for idx, (item, frame) in enumerate(kept):
        t = float(item["t"])
        thumb_name = f"{thumb_prefix}_{idx}_{int(t * 10)}.jpg"
        thumb_path = thumbs_dir / thumb_name
        cv2.imwrite(str(thumb_path), frame)

        roi = _resolve_action_roi(item, cap, frame, t, fps, total)
        strip = _build_vlm_strip(cap, t, fps, total, frame, roi)

        extracted.append(
            {
                **item,
                "idx": idx,
                "thumb_name": thumb_name,
                "roi": [round(float(v), 3) for v in roi],
                "b64": _resize_and_encode(strip, max_side=1024),
            }
        )

    cap.release()
    return extracted


_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "near", "by", "around", "to", "of",
    "with", "and", "or", "one", "two", "another", "other", "each", "student",
    "students", "group", "crowd", "people", "person", "corridor", "hallway",
}

_SEV_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def _parse_incident_box(
    raw_box: Any,
    fallback_roi: Optional[list[float] | tuple[float, ...]] = None,
) -> Optional[list[float]]:
    """Parse VLM 0..1000 (or 0..1) [x1, y1, x2, y2] box into clamped [0..1] coordinates."""
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            vals = [float(v) for v in raw_box]
            scale = 1000.0 if max(vals) > 1.5 else 1.0
            x1, y1, x2, y2 = (v / scale for v in vals)
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            x1 = max(0.0, min(1.0, x1))
            y1 = max(0.0, min(1.0, y1))
            x2 = max(0.0, min(1.0, x2))
            y2 = max(0.0, min(1.0, y2))
            bw, bh = x2 - x1, y2 - y1
            if bw >= 0.03 and bh >= 0.03 and not (bw > 0.92 and bh > 0.92):
                return [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]
        except (TypeError, ValueError):
            pass
    if isinstance(fallback_roi, (list, tuple)) and len(fallback_roi) == 4:
        return [round(float(v), 3) for v in fallback_roi]
    return None


def _headline_tokens(text: str) -> set[str]:
    words = [w.strip(".,!?:;\"'()").lower() for w in text.split()]
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _deduplicate_alerts(
    alerts: list[dict[str, Any]],
    incident_windows: list[dict[str, Any]],
    gap_sec: float = 6.0,
    surge_gap_sec: float = 15.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge nearby alerts that merely reword the same action/crowd within gap_sec."""
    if len(alerts) <= 1:
        return alerts, incident_windows

    paired = sorted(zip(alerts, incident_windows), key=lambda x: float(x[0]["t"]))
    kept_alerts: list[dict[str, Any]] = []
    kept_windows: list[dict[str, Any]] = []

    for alert, win in paired:
        cur_tokens = _headline_tokens(alert.get("headline", ""))
        merged_idx: int | None = None

        for i in range(len(kept_alerts) - 1, -1, -1):
            prev = kept_alerts[i]
            dt = float(alert["t"]) - float(prev["t"])
            same_cat = alert.get("category") == prev.get("category")
            is_adjacent_surge = same_cat and alert.get("category") == "CROWD_SURGE" and dt <= surge_gap_sec
            is_close_same_cat = same_cat and dt <= 4.5
            if not is_adjacent_surge and dt > gap_sec:
                continue
            prev_tokens = _headline_tokens(prev.get("headline", ""))
            overlap = (
                len(cur_tokens & prev_tokens) / max(1, min(len(cur_tokens), len(prev_tokens)))
                if cur_tokens and prev_tokens
                else 0.0
            )
            if is_adjacent_surge or is_close_same_cat or (same_cat and overlap >= 0.35) or overlap >= 0.55:
                merged_idx = i
                break

        if merged_idx is None:
            kept_alerts.append(alert)
            kept_windows.append(win)
        else:
            prev = kept_alerts[merged_idx]
            prev_win = kept_windows[merged_idx]
            # Keep the higher-severity alert and extend the incident window across both
            if _SEV_RANK.get(alert.get("severity", "LOW"), 0) > _SEV_RANK.get(prev.get("severity", "LOW"), 0):
                kept_alerts[merged_idx] = alert
                kept_windows[merged_idx] = {
                    "start": min(float(prev_win["start"]), float(win["start"])),
                    "end": max(float(prev_win["end"]), float(win["end"])),
                    "severity": alert["severity"],
                    "label": win.get("label") or alert["headline"].upper(),
                    **({"roi": win.get("roi") or prev_win.get("roi")} if (win.get("roi") or prev_win.get("roi")) else {}),
                }
            else:
                prev_win["end"] = max(float(prev_win["end"]), float(win["end"]))
                if not prev_win.get("roi") and win.get("roi"):
                    prev_win["roi"] = win["roi"]

    return kept_alerts, kept_windows


_FIGHT_KEYWORDS = (
    "fight", "brawl", "scuffle", "grappl", "punch", "hit", "kick", "shove", "push",
    "grab", "collar", "headlock", "strike", "bully", "corner", "surround", "pin",
    "standoff", "confront", "altercation", "physical contact", "person down", "knocked",
    "fallen", "violence", "no physical fight", "no violent",
)
_NON_FIGHT_NOISE = (
    "occupancy", "averaged", "average", "peak window", "transit", "lingering",
    "loiter", "congestion", "flow across", "person-seconds", "surge", "walking",
    "walked", "calmly",
)


def _build_fight_findings_from_alerts(alerts: list[dict[str, Any]]) -> list[str]:
    """Generate fight- and altercation-only key findings from alerts (excluding walking/crowd surges)."""
    fight_alerts = [
        a for a in alerts if str(a.get("category", "")).upper() != "CROWD_SURGE"
    ]
    if not fight_alerts:
        return ["No physical fights or violent altercations were detected in this video."]

    out: list[str] = []
    for a in fight_alerts[:5]:
        t_val = float(a.get("t", 0.0))
        mm = int(t_val // 60)
        ss = int(t_val % 60)
        sev = str(a.get("severity", "MEDIUM")).upper()
        zone = str(a.get("zone", "Primary view")).strip()
        headline = str(a.get("headline", "Safety Incident")).strip()
        desc = str(a.get("description", "")).strip()
        # Keep concise factual summary without generic verification boilerplate
        short_desc = desc.replace("Requires human verification.", "").strip(" .;")
        if short_desc and len(short_desc) <= 150:
            out.append(f"{mm:02d}:{ss:02d} ({sev}, {zone}) — {headline}: {short_desc}.")
        else:
            out.append(f"{mm:02d}:{ss:02d} ({sev}, {zone}) — {headline}.")
    return out


def _filter_fight_findings(
    raw_findings: list[str],
    alerts: list[dict[str, Any]],
) -> list[str]:
    """Keep only fight/altercation findings and strip occupancy, walking, or general crowd bullets."""
    kept: list[str] = []
    for item in raw_findings or []:
        text = str(item).strip()
        if not text:
            continue
        low = text.lower()
        if low.startswith(("occupancy", "peak occupancy", "overall occupancy", "the peak was")):
            continue
        has_fight = any(k in low for k in _FIGHT_KEYWORDS)
        has_noise = any(k in low for k in _NON_FIGHT_NOISE)
        if has_fight and not has_noise:
            kept.append(text)
        elif has_fight and any(
            strong in low
            for strong in ("fight", "grappl", "punch", "shove", "grab", "bully", "altercation", "confront", "headlock")
        ):
            kept.append(text)

    if kept:
        return list(dict.fromkeys(kept))[:5]
    return _build_fight_findings_from_alerts(alerts)


def _build_dynamic_operational_insights(
    spatial: dict[str, Any],
    action: dict[str, Any],
    alerts: list[dict[str, Any]],
) -> list[str]:
    """Synthesize clip-specific operational recommendations from tracking and alert telemetry."""
    kpi = spatial["kpi"]
    peak_w = kpi["peakWindow"]
    insights: list[str] = [
        (
            f"Prioritize staff supervision around {peak_w['start']:.1f}-{peak_w['end']:.1f}s, "
            f"when occupancy averaged {peak_w['avg']} and peaked at {kpi['peakOccupancy']} people."
        )
    ]

    fight_alerts = [a for a in alerts if str(a.get("category", "")).upper() != "CROWD_SURGE"]
    if fight_alerts:
        zones = list(dict.fromkeys(str(a.get("zone", "Primary view")) for a in fight_alerts))
        times = ", ".join(f"{float(a['t']):.1f}s" for a in fight_alerts[:4])
        insights.append(
            f"Inspect {', '.join(zones[:3])} footage closely around {times} to verify participant roles "
            "and follow up separately with involved individuals and nearby witnesses."
        )

    lingering = int(kpi.get("lingeringTracks", 0) or 0)
    transit = int(kpi.get("transitTracks", 0) or 0)
    if lingering > transit and lingering > 0:
        insights.append(
            f"Lingering tracks ({lingering}) exceeded transit tracks ({transit}); "
            "address static gathering points and check sightlines where stationary groups cluster."
        )
    elif transit > 0:
        insights.append(
            f"Traffic was predominantly transient ({transit} transit vs {lingering} lingering tracks); "
            "monitor transition corridors during peak movement bursts."
        )

    if not fight_alerts and float(action.get("topScore", 0.0)) > 0:
        insights.append(
            f"Automated motion intensity stayed below escalation thresholds (top score {float(action.get('topScore', 0.0)):.2f}); "
            "continue routine perimeter monitoring."
        )
    return insights[:4]


def _build_dynamic_data_caveats(
    spatial: dict[str, Any],
    action: dict[str, Any],
    alerts: list[dict[str, Any]],
    *,
    vlm_used: bool,
    model_caveat: str = "",
) -> str:
    """Return VLM-observed caveats or synthesize clip-specific CV/stream caveats dynamically."""
    cleaned = str(model_caveat or "").strip()
    if cleaned:
        return cleaned

    kpi = spatial["kpi"]
    dur = float(spatial.get("duration", 0.0) or 0.0)
    w = int(spatial.get("width", 0) or 0)
    h = int(spatial.get("height", 0) or 0)
    fps = float(spatial.get("fps", 0.0) or 0.0)
    peak_occ = int(kpi.get("peakOccupancy", 0) or 0)
    avg_occ = float(kpi.get("avgOccupancy", 0.0) or 0.0)
    top_score = float(action.get("topScore", 0.0) or 0.0)

    spec_parts = []
    if w > 0 and h > 0:
        spec_parts.append(f"{w}x{h}")
    if fps > 0:
        spec_parts.append(f"{fps:.1f} fps")
    spec_str = f" ({', '.join(spec_parts)})" if spec_parts else ""

    factors: list[str] = []
    if peak_occ >= 12 or avg_occ >= 8:
        factors.append(
            f"overlapping groups at up to {peak_occ} concurrent people can cause partial occlusion and undercounting"
        )
    else:
        factors.append(
            f"tracking across {kpi.get('uniquePeople', 0)} detected tracks over {dur:.1f}s may miss distant or edge-of-frame movement"
        )
    if w and w < 960:
        factors.append(f"moderate stream resolution ({w}x{h}) limits fine hand/facial detail")

    engine_note = (
        f"Vision reasoning and {len(alerts)} flagged event(s)"
        if vlm_used
        else f"Automated YOLO/VideoMAE scoring (peak score {top_score:.2f}) without VLM scene review"
    )
    return (
        f"Metrics from this {dur:.1f}s clip{spec_str} are computer-vision estimates: "
        f"{'; '.join(factors)}. {engine_note} should be treated as relative operational indicators requiring human verification."
    )


def _local_fallback(
    candidates: list[dict[str, Any]],
    keyframes: list[dict[str, Any]],
    spatial: dict[str, Any],
    action: dict[str, Any],
) -> dict[str, Any]:
    """Generate structured alerts and session debrief locally with zero API calls."""
    kpi = spatial["kpi"]
    dur = spatial["duration"]
    peak_w = kpi["peakWindow"]

    alerts: list[dict[str, Any]] = []
    incident_windows: list[dict[str, Any]] = []

    for kf in keyframes:
        if kf.get("source") in ("scene", "scene_fill"):
            continue
        score = float(kf.get("score", 0.0))
        if kf.get("source") == "pre_incident" and score < 0.30:
            continue
        severity = "CRITICAL" if score >= 0.75 else "HIGH" if score >= 0.55 else "MEDIUM"
        category = (
            "FIGHT"
            if severity == "CRITICAL"
            else "BULLYING"
            if severity == "HIGH"
            else "CROWD_SURGE"
        )
        headline = (
            "Physical Fight Detected"
            if category == "FIGHT"
            else "Possible Bullying / Confrontation"
            if category == "BULLYING"
            else "Tight Crowd Activity"
        )
        alerts.append(
            {
                "t": kf["t"],
                "severity": severity,
                "category": category,
                "zone": kf.get("zone", "Primary view"),
                "headline": headline,
                "description": (
                    f"Automated action scoring ({int(score * 100)}%) and spatial proximity "
                    f"flagged unusual physical interaction around {kf['t']:.1f}s in {kf.get('zone', 'Primary view')}. "
                    "Requires human verification."
                ),
                "thumb_name": kf["thumb_name"],
            }
        )
        incident_windows.append(
            {
                "start": kf.get("start", max(0.0, kf["t"] - 1.5)),
                "end": kf.get("end", min(dur, kf["t"] + 2.5)),
                "severity": severity,
                "label": headline.upper(),
            }
        )

    fight_alerts = [a for a in alerts if str(a.get("category", "")).upper() != "CROWD_SURGE"]
    insights = {
        "headline": (
            f"Over the {dur:.1f}s clip, occupancy averaged {kpi['avgOccupancy']} people "
            f"(peak {kpi['peakOccupancy']} at {peak_w['start']:.0f}-{peak_w['end']:.1f}s) "
            f"with {len(alerts)} flagged safety event(s)."
        ),
        "what_happened": (
            f"Automated tracking observed {kpi['uniquePeople']} unique person tracks "
            f"({kpi['transitTracks']} transiting, {kpi['lingeringTracks']} lingering). "
            f"Occupancy ranged from {kpi['minOccupancy']} to {kpi['peakOccupancy']} people, "
            f"peaking during {peak_w['start']:.1f}-{peak_w['end']:.1f}s. "
            f"Peak VideoMAE action score reached {action.get('topScore', 0):.2f}."
        ),
        "key_findings": _build_fight_findings_from_alerts(fight_alerts),
        "operational_insights": _build_dynamic_operational_insights(spatial, action, alerts),
        "safety_flags": [
            f"{a['severity']}: {a['headline']} at {a['t']:.1f}s ({a['zone']})." for a in alerts
        ]
        or ["No physical altercations confirmed during this interval."],
        "data_caveats": _build_dynamic_data_caveats(spatial, action, alerts, vlm_used=False),
    }

    return {
        "sceneType": "school or campus surveillance view",
        "alerts": alerts,
        "incidentWindows": incident_windows,
        "insights": insights,
        "vlmUsed": False,
    }


def analyze_with_single_openai_call(
    keyframes: list[dict[str, Any]],
    spatial: dict[str, Any],
    action: dict[str, Any],
    model: str = DEFAULT_OPENAI_MODEL,
) -> dict[str, Any]:
    """Make at most ONE OpenAI Vision call to label alerts and write the debrief."""
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or not keyframes:
        return _local_fallback([], keyframes, spatial, action)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        kpi = spatial["kpi"]
        dur = spatial["duration"]
        w = int(spatial.get("width", 0) or 0)
        h = int(spatial.get("height", 0) or 0)
        fps = float(spatial.get("fps", 0.0) or 0.0)
        stream_info = f"Stream: {w}x{h} @ {fps:.1f} fps. " if w and h else ""

        frame_lines = "\n".join(
            (
                f"- Image {i}: t={kf['t']:.1f}s, source={kf.get('source', 'videomae')}, "
                f"action_score={kf.get('score', 0):.2f}, approx_zone={kf.get('zone', 'Primary view')}"
                + (f", spatial_cues={','.join(kf['cues'])}" if kf.get("cues") else "")
            )
            for i, kf in enumerate(keyframes)
        )

        occ = spatial.get("occupancy", [])
        win_summaries = []
        for i in range(0, len(occ), 5):
            chunk = [p["count"] for p in occ[i : i + 5]]
            if chunk:
                win_summaries.append(
                    f"{i:.0f}-{min(dur, i + 4.9):.1f}s: avg {sum(chunk)/len(chunk):.1f}, max {max(chunk)}"
                )
        occ_summary = "; ".join(win_summaries[:20])

        prompt = (
            "You are a school/college safety AI analyzing CCTV keyframes from ANY campus area "
            "(corridor, cafeteria, classroom, playground, or gate).\n"
            "IMPORTANT IMAGE FORMAT: Each Image is a 2x2 temporal+zoom strip:\n"
            "  - Top-Left (`FULL`): Full camera view at `t` with a cyan box marking the active/crowded zone.\n"
            "  - Top-Right (`ZOOM -0.4s`), Bottom-Left (`ZOOM 0.0s`), Bottom-Right (`ZOOM +0.4s`): Zoomed-in 0.8s motion sequence of that active zone.\n"
            "Use the 3 zoomed frames together to spot punching, grabbing, headlocking, shoving, pushing against walls, or falls, and distinguish real aggression from calm walking or friendly play.\n"
            f"{stream_info}Clip duration: {dur:.1f}s. Unique people tracked: {kpi['uniquePeople']} "
            f"(transit: {kpi['transitTracks']}, lingering: {kpi['lingeringTracks']}). "
            f"Occupancy avg={kpi['avgOccupancy']}, min={kpi['minOccupancy']}, peak={kpi['peakOccupancy']} "
            f"(peak window {kpi['peakWindow']['start']:.0f}-{kpi['peakWindow']['end']:.1f}s).\n"
            f"5-second occupancy windows: {occ_summary}\n"
            f"Candidate keyframes:\n{frame_lines}\n\n"
            "Instructions:\n"
            "1. Identify `sceneType` (e.g., 'school corridor', 'cafeteria', 'playground', 'classroom', 'entrance gate').\n"
            "2. Judge each candidate 2x2 strip carefully according to the scene (sitting in a cafeteria/classroom or playing sport on a playground is normal unless someone is striking, pinning, or bullying).\n"
            "3. Inspect all candidate strips across the ENTIRE timeline—including early buildup (`pre_incident` / first 15s), mid-clip escalations, and peak moments—and select **5 to 7 genuinely distinct alerts** when multiple incidents/phases occur. Never drop the opening confrontation if early frames show a concern, and NEVER emit reworded duplicates of the exact same stationary crowding.\n"
            "   Each selected alert must represent a distinct **action, escalation, or phase**—for example: verbal confrontation, collar/shirt grab, shove against wall, cornering/surrounding, physical grappling/fighting, student knocked down, or crowd bottleneck.\n"
            "   Skip truly calm frames and skip consecutive strips within ~4s showing the exact same posture.\n"
            "4. Classify each alert into an explicit `category`: `FIGHT` (hitting, punching, kicking, headlocking, grappling, swinging arms), `BULLYING` (surrounding, cornering, pressing a student against a wall/stairs, intimidation, taking belongings), `CROWD_SURGE` (pure crowd bottleneck with no targeted victim or physical contact), `PERSON_DOWN` (fallen, seated defensively, or injured student), or `ALTERCATION` (verbal confrontation, collar grab, or isolated shove).\n"
            "   Also provide a crisp 1–3 word `actionLabel` in UPPERCASE describing the specific behavior (e.g., `CONFRONTATION`, `COLLAR GRAB`, `WALL SHOVE`, `CORNERING`, `PHYSICAL GRAPPLING`, `CROWD SURGE`, `PERSON DOWN`).\n"
            "   IMPORTANT: When `action_score >= 0.85`, `source=pose`, `source=track`, or `spatial_cues` includes `POSE_STRIKE`, `PERSON_DOWN`, `ENCIRCLEMENT`, or `RUSH`, inspect the 3 zoomed panels closely for punching, headlocking, raised arms, grappling, cornering/surrounding, sudden charging, or a fallen student.\n"
            "5. Assign `severity` proportionally to show natural escalation (do NOT mark everything `CRITICAL`):\n"
            "   - `CRITICAL`: Only active physical fighting, punching, grappling, headlocking, severe multi-student cornering/pinning against a wall, or `PERSON_DOWN` from violence.\n"
            "   - `HIGH`: Collar grabs, isolated shoves, active bullying/intimidation without sustained brawling, or dense crowd bottlenecks blocking exits.\n"
            "   - `MEDIUM`: Early verbal confrontation, tense posturing (`pre_incident`), non-violent crowding, or a student seated/fallen without active aggression.\n"
            "6. Write headlines and descriptions in SIMPLE, CLEAR, PLAIN ENGLISH so any school staff member understands immediately what happened (avoid vague phrases like 'Potential Altercation Detected'). Always refer to people as 'student' or 'students' (never 'peer' or 'individual'). Give each alert a distinct, specific headline.\n"
            "7. Output strict JSON with this exact structure:\n"
            "{\n"
            '  "sceneType": "string",\n'
            '  "alerts": [\n'
            '    {"imageIndex": 0, "category": "FIGHT|BULLYING|CROWD_SURGE|PERSON_DOWN|ALTERCATION", "actionLabel": "SHORT SUB-LABEL", "severity": "CRITICAL|HIGH|MEDIUM", "zone": "short location", "headline": "4-6 word specific plain-English title", "description": "1-2 short, simple sentences describing who is doing what. Requires human verification."}\n'
            '  ],\n'
            '  "insights": {\n'
            '    "headline": "1 detailed summary sentence with peak count and time window",\n'
            '    "what_happened": "3-4 factual sentences citing exact 5-second occupancy windows and incident progression",\n'
            '    "key_findings": ["3-5 concise bullets covering ONLY fights, bullying, physical altercations, shoving, grappling, or cornering with timestamps and zones — NEVER mention occupancy counts, walking/transit traffic, or calm crowds"],\n'
            '    "operational_insights": ["2-4 clip-specific operational/supervision recommendations citing exact time windows, zones, flow/dwell bottlenecks, and incident verification steps"],\n'
            '    "safety_flags": ["timestamped flag 1", "timestamped flag 2"],\n'
            '    "data_caveats": "1-2 sentences describing visual/measurement caveats specific to THIS clip (camera angle, lens distortion, lighting/backlighting, crowd occlusion at peak times, resolution/distance limits) and why counts/flags require human verification"\n'
            "  }\n"
            "}"
        )

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for kf in keyframes:
            if kf.get("b64"):
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{kf['b64']}",
                            "detail": "auto",
                        },
                    }
                )

        parsed = create_json_completion(
            client,
            model=model,
            messages=[{"role": "user", "content": content}],
            max_completion_tokens=2500,
        )

        alerts: list[dict[str, Any]] = []
        incident_windows: list[dict[str, Any]] = []
        for a in parsed.get("alerts", []):
            idx = int(a.get("imageIndex", 0))
            if not (0 <= idx < len(keyframes)):
                continue
            kf = keyframes[idx]
            sev = str(a.get("severity", "MEDIUM")).upper()
            if sev not in ("CRITICAL", "HIGH", "MEDIUM"):
                sev = "MEDIUM"
            cat = str(a.get("category", "ALTERCATION")).upper().replace(" ", "_")
            if cat not in ("FIGHT", "BULLYING", "CROWD_SURGE", "PERSON_DOWN", "ALTERCATION"):
                cat = "FIGHT" if sev == "CRITICAL" else "BULLYING" if sev == "HIGH" else "ALTERCATION"

            # Trust VLM escalation for MEDIUM/HIGH buildup; enforce CRITICAL only for FIGHT or high-score ALTERCATION
            action_score = float(kf.get("score", 0.0))
            is_pre = kf.get("source") == "pre_incident"
            if cat == "FIGHT":
                sev = "CRITICAL"
            elif not is_pre and cat == "ALTERCATION" and action_score >= 0.95 and sev == "HIGH":
                sev = "CRITICAL"
            elif not is_pre and action_score >= 0.75 and sev == "MEDIUM" and cat != "CROWD_SURGE":
                sev = "HIGH"
            headline = str(a.get("headline", "Safety Incident"))
            action_label = str(a.get("actionLabel") or headline).strip().upper()[:40]
            alerts.append(
                {
                    "t": kf["t"],
                    "severity": sev,
                    "category": cat,
                    "zone": str(a.get("zone", kf.get("zone", "Primary view"))),
                    "headline": headline,
                    "description": str(a.get("description", "")),
                    "thumb_name": kf["thumb_name"],
                }
            )
            incident_windows.append(
                {
                    "start": kf.get("start", max(0.0, kf["t"] - 1.5)),
                    "end": kf.get("end", min(dur, kf["t"] + 2.5)),
                    "severity": sev,
                    "label": action_label,
                }
            )

        alerts, incident_windows = _deduplicate_alerts(alerts, incident_windows, gap_sec=6.0)

        ins = parsed.get("insights", {})
        insights = {
            "headline": ins.get("headline") or f"Session analysis for {dur:.1f}s clip (peak {kpi['peakOccupancy']} people).",
            "what_happened": ins.get("what_happened") or (
                f"Observed {kpi['uniquePeople']} tracked people over {dur:.1f}s with occupancy averaging "
                f"{kpi['avgOccupancy']} and peaking at {kpi['peakOccupancy']} during "
                f"{kpi['peakWindow']['start']:.1f}-{kpi['peakWindow']['end']:.1f}s."
            ),
            "key_findings": _filter_fight_findings(ins.get("key_findings", []), alerts),
            "operational_insights": ins.get("operational_insights") or _build_dynamic_operational_insights(spatial, action, alerts),
            "safety_flags": ins.get("safety_flags") or [
                f"{a['severity']}: {a['headline']} at {a['t']:.1f}s ({a['zone']})." for a in alerts
            ] or ["No physical altercations confirmed during this interval."],
            "data_caveats": _build_dynamic_data_caveats(
                spatial,
                action,
                alerts,
                vlm_used=True,
                model_caveat=ins.get("data_caveats", ""),
            ),
        }

        return {
            "sceneType": parsed.get("sceneType", "campus surveillance view"),
            "alerts": alerts,
            "incidentWindows": incident_windows,
            "insights": insights,
            "vlmUsed": True,
        }
    except Exception as exc:
        print(f"[vlm_analyzer] OpenAI Vision fallback ({type(exc).__name__}): {exc}")
        return _local_fallback([], keyframes, spatial, action)


def _localize_alert_boxes_with_vlm(
    video_path: Path,
    alerts: list[dict[str, Any]],
    incident_windows: list[dict[str, Any]],
    model: str = DEFAULT_OPENAI_MODEL,
) -> None:
    """Query gpt-6-luna on clean 1024x576 detail='high' frames for each confirmed alert (without changing alert logic)."""
    if not alerts:
        return
    from concurrent.futures import ThreadPoolExecutor
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    frames_b64: list[Optional[str]] = []
    for a in alerts:
        idx = int(np.clip(float(a["t"]) * fps, 0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            resized = cv2.resize(frame, (1024, 576), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            frames_b64.append(base64.b64encode(buf.tobytes()).decode("utf-8") if ok_enc else None)
        else:
            frames_b64.append(None)
    cap.release()

    client = OpenAI(api_key=api_key)

    def _locate_one(idx: int) -> tuple[int, Optional[list[float]]]:
        b64 = frames_b64[idx]
        if not b64:
            return idx, None
        alert = alerts[idx]
        prompt = (
            "Inspect this 1024x576 CCTV frame. Find ONLY the real bullying/cornering/physical confrontation "
            f"(alert context: {alert.get('headline', '')} — {alert.get('category', '')}). "
            "Ignore seated students, calm walkers, or kids playfully messing around in open space if a real "
            "cornering/crowding confrontation is happening near a wall or stairwell. "
            'Return strict JSON: {"incidentBox": [x1, y1, x2, y2]} in integer 0..1000 normalized coordinates '
            "tightly enclosing only the people involved in that incident."
        )
        try:
            parsed = create_json_completion(
                client,
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                            },
                        ],
                    }
                ],
                max_completion_tokens=120,
                temperature=0.1,
            )
            return idx, _parse_incident_box(parsed.get("incidentBox"), None)
        except Exception as exc:
            print(f"[vlm_analyzer] incidentBox localization fallback ({type(exc).__name__}): {exc}")
            return idx, None

    with ThreadPoolExecutor(max_workers=min(6, len(alerts))) as pool:
        for idx, box in pool.map(_locate_one, range(len(alerts))):
            if box:
                alerts[idx]["roi"] = box
                if idx < len(incident_windows):
                    incident_windows[idx]["roi"] = box


def analyze_video_with_vlm(
    video_path: Path,
    candidates: list[dict[str, Any]],
    thumbs_dir: Path,
    spatial: dict[str, Any],
    action: dict[str, Any],
    *,
    use_openai: bool = True,
    max_frames: int = 10,
    chunk_threshold_sec: float = 180.0,
) -> dict[str, Any]:
    """Analyze short clips in 1 call, or partition long videos (>3m) into bounded chunks."""
    dur = float(spatial.get("duration", 0.0))
    if dur <= chunk_threshold_sec:
        keyframes = extract_alert_keyframes(video_path, candidates, thumbs_dir, max_frames=max_frames)
        if use_openai:
            res = analyze_with_single_openai_call(keyframes, spatial, action)
            if res.get("vlmUsed"):
                _localize_alert_boxes_with_vlm(video_path, res["alerts"], res["incidentWindows"])
            return res
        return _local_fallback(candidates, keyframes, spatial, action)

    n_chunks = min(6, max(2, int(math.ceil(dur / chunk_threshold_sec))))
    chunk_len = dur / n_chunks
    frames_per_chunk = max(6, min(8, max_frames))

    all_alerts: list[dict[str, Any]] = []
    all_windows: list[dict[str, Any]] = []
    chunk_summaries: list[str] = []
    key_findings: list[str] = []
    op_insights: list[str] = []
    safety_flags: list[str] = []
    chunk_caveats: list[str] = []
    scene_type = "campus surveillance view"
    any_vlm = False

    for c_idx in range(n_chunks):
        c_start = c_idx * chunk_len
        c_end = dur if c_idx == n_chunks - 1 else (c_idx + 1) * chunk_len
        c_cands = [c for c in candidates if c_start <= float(c["t"]) < c_end or (c_idx == n_chunks - 1 and float(c["t"]) == c_end)]
        kfs = extract_alert_keyframes(
            video_path,
            c_cands,
            thumbs_dir,
            max_frames=frames_per_chunk,
            thumb_prefix=f"c{c_idx}",
            time_bounds=(c_start, c_end),
        )
        res = (
            analyze_with_single_openai_call(kfs, spatial, action)
            if use_openai
            else _local_fallback(c_cands, kfs, spatial, action)
        )
        any_vlm = any_vlm or bool(res.get("vlmUsed"))
        if res.get("sceneType"):
            scene_type = res["sceneType"]
        all_alerts.extend(res.get("alerts", []))
        all_windows.extend(res.get("incidentWindows", []))

        ins = res.get("insights", {})
        if ins.get("what_happened"):
            chunk_summaries.append(f"[{c_start:.0f}-{c_end:.0f}s] {ins['what_happened']}")
        key_findings.extend(ins.get("key_findings", [])[:2])
        op_insights.extend(ins.get("operational_insights", [])[:2])
        safety_flags.extend(ins.get("safety_flags", [])[:2])
        if ins.get("data_caveats"):
            chunk_caveats.append(str(ins["data_caveats"]).strip())

    all_alerts, all_windows = _deduplicate_alerts(all_alerts, all_windows, gap_sec=6.0)
    if use_openai and any_vlm and all_alerts:
        _localize_alert_boxes_with_vlm(video_path, all_alerts, all_windows)
    kpi = spatial["kpi"]
    peak_w = kpi["peakWindow"]

    return {
        "sceneType": scene_type,
        "alerts": all_alerts,
        "incidentWindows": all_windows,
        "insights": {
            "headline": (
                f"Over the {dur:.1f}s session ({n_chunks} segments), occupancy averaged {kpi['avgOccupancy']} "
                f"(peak {kpi['peakOccupancy']} at {peak_w['start']:.0f}-{peak_w['end']:.1f}s) with {len(all_alerts)} alert(s)."
            ),
            "what_happened": " ".join(chunk_summaries) if chunk_summaries else f"Analyzed {n_chunks} segments across {dur:.1f}s.",
            "key_findings": _filter_fight_findings(key_findings, all_alerts),
            "operational_insights": list(dict.fromkeys(op_insights))[:5]
            or _build_dynamic_operational_insights(spatial, action, all_alerts),
            "safety_flags": list(dict.fromkeys(safety_flags))[:8]
            or [f"{a['severity']}: {a['headline']} at {a['t']:.1f}s ({a['zone']})." for a in all_alerts]
            or ["No physical altercations confirmed during this interval."],
            "data_caveats": _build_dynamic_data_caveats(
                spatial,
                action,
                all_alerts,
                vlm_used=any_vlm,
                model_caveat=chunk_caveats[0] if chunk_caveats else "",
            ),
        },
        "vlmUsed": any_vlm,
    }
