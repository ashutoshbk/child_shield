"""Stage 2: Single-call low-cost OpenAI Vision analyzer with local fallback."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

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
    "videomae_close": 5,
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
    """For high-action candidates, pick the timestamp in [t-radius, t+radius] with peak local motion."""
    duration = total_frames / fps
    best_t = t_center
    best_score = -1.0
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
            if block_max > best_score:
                best_score = block_max
                best_t = round(t, 2)
        t += step
    return best_t


def extract_alert_keyframes(
    video_path: Path,
    candidates: list[dict[str, Any]],
    thumbs_dir: Path,
    max_frames: int = 10,
) -> list[dict[str, Any]]:
    """Extract up to max_frames visually distinct peak frames from prioritized candidates."""
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    duration = total / fps

    pool = list(candidates)
    if not pool:
        count = max(2, min(max_frames, int(max(2, duration // 2))))
        pool = [
            {
                "t": round(duration * (i + 0.5) / count, 2),
                "source": "scene",
                "score": 0.0,
                "zone": "Primary view",
            }
            for i in range(count)
        ]
    elif len(pool) < max_frames and duration >= 3.0:
        # Add evenly-spaced fallback timestamps so visual dedup can still deliver up to max_frames distinct views
        for i in range(max_frames):
            t_fill = round(duration * (i + 0.5) / max_frames, 2)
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
        if str(item.get("source", "")).startswith("videomae") and float(item.get("score", 0.0)) >= 0.80:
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

    cap.release()

    # Sort chronologically so VLM timeline & UI alerts appear in time order
    kept.sort(key=lambda pair: float(pair[0]["t"]))

    extracted: list[dict[str, Any]] = []
    for idx, (item, frame) in enumerate(kept):
        t = float(item["t"])
        thumb_name = f"alert_{idx}_{int(t * 10)}.jpg"
        thumb_path = thumbs_dir / thumb_name
        cv2.imwrite(str(thumb_path), frame)

        extracted.append(
            {
                **item,
                "idx": idx,
                "thumb_name": thumb_name,
                "b64": _resize_and_encode(frame, max_side=768),
            }
        )

    return extracted


_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "near", "by", "around", "to", "of",
    "with", "and", "or", "one", "two", "another", "other", "each", "student",
    "students", "group", "crowd", "people", "person", "corridor", "hallway",
}

_SEV_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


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
            if not is_adjacent_surge and dt > gap_sec:
                continue
            prev_tokens = _headline_tokens(prev.get("headline", ""))
            overlap = (
                len(cur_tokens & prev_tokens) / max(1, min(len(cur_tokens), len(prev_tokens)))
                if cur_tokens and prev_tokens
                else 0.0
            )
            if is_adjacent_surge or (same_cat and overlap >= 0.35) or overlap >= 0.55:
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
                    "label": alert["headline"].upper(),
                }
            else:
                prev_win["end"] = max(float(prev_win["end"]), float(win["end"]))

    return kept_alerts, kept_windows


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
        "key_findings": [
            f"Occupancy averaged {kpi['avgOccupancy']} (min {kpi['minOccupancy']}, max {kpi['peakOccupancy']}).",
            f"Detected {kpi['clusterEvents']} tight person-proximity cluster(s) and {kpi['surgeEvents']} relative occupancy surge(s).",
            f"Flagged {len(alerts)} incident alert(s) for staff review.",
        ],
        "operational_insights": [
            f"Peak supervision window occurred at {peak_w['start']:.1f}-{peak_w['end']:.1f}s (avg {peak_w['avg']} people).",
            "Review the spatial heatmap to identify high-dwell bottlenecks in this camera view.",
        ],
        "safety_flags": [
            f"{a['severity']}: {a['headline']} at {a['t']:.1f}s ({a['zone']})." for a in alerts
        ]
        or ["No physical altercations confirmed during this interval."],
        "data_caveats": (
            "Counts and action scores are computer-vision estimates and should be treated as "
            "operational indicators requiring human verification."
        ),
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
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or not keyframes:
        return _local_fallback([], keyframes, spatial, action)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        kpi = spatial["kpi"]
        dur = spatial["duration"]

        frame_lines = "\n".join(
            f"- Image {i}: t={kf['t']:.1f}s, action_score={kf.get('score', 0):.2f}, approx_zone={kf.get('zone', 'Primary view')}"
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
            f"Clip duration: {dur:.1f}s. Unique people tracked: {kpi['uniquePeople']} "
            f"(transit: {kpi['transitTracks']}, lingering: {kpi['lingeringTracks']}). "
            f"Occupancy avg={kpi['avgOccupancy']}, min={kpi['minOccupancy']}, peak={kpi['peakOccupancy']} "
            f"(peak window {kpi['peakWindow']['start']:.0f}-{kpi['peakWindow']['end']:.1f}s).\n"
            f"5-second occupancy windows: {occ_summary}\n"
            f"Candidate keyframes:\n{frame_lines}\n\n"
            "Instructions:\n"
            "1. Identify `sceneType` (e.g., 'school corridor', 'cafeteria', 'playground', 'classroom', 'entrance gate').\n"
            "2. Judge each candidate image carefully according to the scene (sitting in a cafeteria/classroom or playing sport on a playground is normal unless someone is striking, pinning, or bullying).\n"
            "3. Inspect all candidate images and select **5 to 7 genuinely distinct alerts** when multiple incidents/phases occur (never collapse an active multi-phase clip into only 1–2 alerts, and NEVER emit reworded duplicates of the exact same stationary crowding).\n"
            "   Each selected alert must represent a distinct **action, escalation, or phase**—for example: initial surrounding/cornering, physical shoving/pushing, pinning against a wall, grappling/fighting, student knocked down or seated defensively, crowd surge blocking a doorway/stairs, or a renewed flare-up after a lull.\n"
            "   Skip truly calm frames and skip consecutive frames that only show the exact same posture/crowd with no new action.\n"
            "4. Classify each alert into an explicit `category`: `FIGHT` (hitting, punching, kicking, headlocking, grappling, swinging arms, physical shoving), `BULLYING` (surrounding, cornering, pressing a student against a wall/stairs, pushing, tripping, intimidation, taking belongings), `CROWD_SURGE` (ONLY pure crowd bottleneck with no targeted victim or physical contact), `PERSON_DOWN` (fallen, seated defensively, or injured student), or `ALTERCATION` (heated confrontation/grabbing).\n"
            "   IMPORTANT: When `action_score >= 0.85`, inspect the ENTIRE group closely—including students near walls, doorways, or behind foreground onlookers—for punching, headlocking, raised arms, grappling, or pinning; classify as `FIGHT` whenever grappling/punching/headlocking is visible, or `BULLYING` when a student is cornered/surrounded against a wall. If `action_score >= 0.95`, do NOT classify as `CROWD_SURGE` whenever any physical contact, grappling, or pushing is present.\n"
            "5. Assign `severity` strictly using these rules:\n"
            "   - `CRITICAL`: Any active physical fight, grappling, hitting, kicking, pushing someone against a wall/floor, OR any physical altercation where `action_score >= 0.90`.\n"
            "   - `HIGH`: Active bullying (cornering, surrounding, intimidation, shoving) or `action_score >= 0.70`.\n"
            "   - `MEDIUM`: Non-violent crowding, minor disturbance, or someone seated/fallen without active aggression.\n"
            "6. Write headlines and descriptions in SIMPLE, CLEAR, PLAIN ENGLISH so any school staff member understands immediately what happened (avoid vague phrases like 'Potential Altercation Detected' or 'tense interaction'). Always refer to people as 'student' or 'students' (never 'peer' or 'individual'). Give each alert a distinct, specific headline (e.g. 'Students cornering a student near stairs', 'Two students pushing and grabbing', 'Dense crowd blocking hallway').\n"
            "7. Output strict JSON with this exact structure:\n"
            "{\n"
            '  "sceneType": "string",\n'
            '  "alerts": [\n'
            '    {"imageIndex": 0, "category": "FIGHT|BULLYING|CROWD_SURGE|PERSON_DOWN|ALTERCATION", "severity": "CRITICAL|HIGH|MEDIUM", "zone": "short location", "headline": "4-6 word specific plain-English title", "description": "1-2 short, simple sentences describing who is doing what (e.g. Several students surround one student near the stairs while others watch. Requires human verification.)"}\n'
            "  ],\n"
            '  "insights": {\n'
            '    "headline": "1 detailed summary sentence with peak count and time window",\n'
            '    "what_happened": "3-4 factual sentences citing exact 5-second occupancy windows and incident progression",\n'
            '    "key_findings": ["bullet 1 with numbers", "bullet 2 with numbers", "bullet 3 with numbers"],\n'
            '    "operational_insights": ["actionable recommendation 1", "actionable recommendation 2"],\n'
            '    "safety_flags": ["timestamped flag 1", "timestamped flag 2"]\n'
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

            # Enforce severity floor from VideoMAE action_score so high-confidence fights/escalations stay CRITICAL/HIGH
            action_score = float(kf.get("score", 0.0))
            if cat == "FIGHT" or (action_score >= 0.95 and cat in ("ALTERCATION", "BULLYING")) or action_score >= 0.98:
                sev = "CRITICAL"
            elif action_score >= 0.70 and sev == "MEDIUM":
                sev = "HIGH"
            headline = str(a.get("headline", "Safety Incident"))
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
                    "label": headline.upper(),
                }
            )

        alerts, incident_windows = _deduplicate_alerts(alerts, incident_windows, gap_sec=6.0)

        ins = parsed.get("insights", {})
        insights = {
            "headline": ins.get("headline", f"Session analysis for {dur:.1f}s clip."),
            "what_happened": ins.get("what_happened", ""),
            "key_findings": ins.get("key_findings", []),
            "operational_insights": ins.get("operational_insights", []),
            "safety_flags": ins.get("safety_flags", []),
            "data_caveats": (
                "Counts and incident flags are computer-vision estimates requiring human verification."
            ),
        }

        return {
            "sceneType": parsed.get("sceneType", "campus surveillance view"),
            "alerts": alerts,
            "incidentWindows": incident_windows,
            "insights": insights,
            "vlmUsed": True,
        }
    except Exception:
        return _local_fallback([], keyframes, spatial, action)
