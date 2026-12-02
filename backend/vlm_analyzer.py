"""Stage 2: Single-call low-cost OpenAI Vision analyzer with local fallback."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _resize_and_encode(frame: np.ndarray, max_side: int = 512) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def extract_alert_keyframes(
    video_path: Path,
    candidates: list[dict[str, Any]],
    thumbs_dir: Path,
    max_frames: int = 6,
) -> list[dict[str, Any]]:
    """Extract 1 peak frame per candidate alert (capped at max_frames)."""
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    duration = total / fps

    selected = candidates[:max_frames]
    if not selected:
        # Take 2 representative frames for scene-type detection if clip is quiet
        selected = [
            {"t": round(duration * 0.25, 2), "source": "scene", "score": 0.0, "zone": "Primary view"},
            {"t": round(duration * 0.70, 2), "source": "scene", "score": 0.0, "zone": "Primary view"},
        ]

    extracted: list[dict[str, Any]] = []
    for idx, item in enumerate(selected):
        t = float(item["t"])
        frame_idx = int(np.clip(t * fps, 0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        thumb_name = f"alert_{idx}_{int(t * 10)}.jpg"
        thumb_path = thumbs_dir / thumb_name
        cv2.imwrite(str(thumb_path), frame)

        extracted.append(
            {
                **item,
                "idx": idx,
                "thumb_name": thumb_name,
                "b64": _resize_and_encode(frame, max_side=512),
            }
        )

    cap.release()
    return extracted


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
        if kf.get("source") == "scene":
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
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Make at most ONE low-detail OpenAI Vision call to label alerts and write the debrief."""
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
            "3. For each image that shows a real concern (fight, bullying, crowd crush, person down), include an alert entry. Dismiss normal/play frames.\n"
            "4. Classify each alert into an explicit `category`: `FIGHT` (hitting, punching, kicking, grappling, physical shoving), `BULLYING` (surrounding, cornering, pushing, tripping, intimidation, taking belongings), `CROWD_SURGE` (dangerous crowding/bottleneck), `PERSON_DOWN` (fallen or injured student), or `ALTERCATION` (heated confrontation/shoving).\n"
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
                            "detail": "low",
                        },
                    }
                )

        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=1000,
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")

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
            if cat == "FIGHT" or (action_score >= 0.95 and cat in ("ALTERCATION", "BULLYING")):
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
