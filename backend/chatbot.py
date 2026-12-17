"""Option 1: Telemetry & Incident RAG Chatbot (text-only gpt-6-luna + local fallback)."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from .database import JobDatabase
from .openai_utils import DEFAULT_OPENAI_MODEL, create_json_completion


def _fmt_clock(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def _compact_video_context(res: dict[str, Any]) -> dict[str, Any]:
    """Build a compact JSON summary of a processed video for low-token LLM querying."""
    occ = res.get("occupancy", [])
    occ_windows = []
    for i in range(0, len(occ), 10):
        chunk = [p["count"] for p in occ[i : i + 10]]
        if chunk:
            occ_windows.append(
                {
                    "from": i,
                    "to": min(int(res.get("duration", i + 10)), i + 9),
                    "avg": round(sum(chunk) / len(chunk), 1),
                    "max": max(chunk),
                }
            )

    return {
        "jobId": res.get("jobId"),
        "feedId": res.get("feedId"),
        "sceneType": res.get("sceneType"),
        "duration": res.get("duration"),
        "kpi": res.get("kpi"),
        "alerts": [
            {
                "t": a.get("t"),
                "time": _fmt_clock(float(a.get("t", 0))),
                "severity": a.get("severity"),
                "category": a.get("category", "ALTERCATION"),
                "zone": a.get("zone"),
                "headline": a.get("headline"),
                "description": a.get("description"),
            }
            for a in res.get("alerts", [])
        ],
        "incidentWindows": res.get("incidentWindows", []),
        "occupancyWindows": occ_windows[:30],
        "insights": res.get("insights", {}),
    }


def _fmt_short_time(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m}:{s:02d}"


def _clean_sentence(alert: dict[str, Any]) -> str:
    """Extract a crisp, plain-English single clause from an alert's description/headline."""
    raw = str(alert.get("description") or alert.get("headline") or "something unusual happened").strip()
    # Strip verification boilerplate and take the first clean clause
    first = raw.split(";")[0].strip()
    first = first.split(".")[0].strip()
    low = first.lower()
    for noise in (
        "requires human verification",
        "requires immediate human verification",
        "human verification is required",
        "staff should verify",
        "verify from the full footage",
    ):
        if noise in low:
            first = first[: low.index(noise)].strip(" ,;-")
            break
    if not first:
        first = str(alert.get("headline") or "something unusual happened").strip().rstrip(".")
    return first[0].lower() + first[1:] if len(first) > 1 else first.lower()


_SEV_SCORE = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}


def _matches_question(q: str, alert: dict[str, Any]) -> bool:
    cat = str(alert.get("category", "")).lower()
    hay = f"{alert.get('headline', '')} {alert.get('description', '')} {cat}".lower()
    if "fight" in q:
        return cat == "fight" or (
            alert.get("severity") == "CRITICAL" and cat != "person_down"
        ) or any(w in hay for w in ("grappl", "shove", "altercation"))
    if "bully" in q:
        return cat == "bullying" or any(
            w in hay for w in ("bully", "crowd", "surround", "corner", "intimid", "push", "shove", "hold", "pin")
        )
    if any(k in q for k in ("down", "fall", "hurt", "injur", "floor")):
        return cat == "person_down" or any(w in hay for w in ("down", "floor", "fall", "kneel"))
    if any(k in q for k in ("crowd", "surge", "busy", "peak", "occupancy")):
        return "surge" in cat or "crowd" in cat
    return True


def _pick_relevant(
    items: list[tuple[dict[str, Any], dict[str, Any], str]],
    limit: int,
    q: str,
) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    if len(items) <= limit:
        return items
    if "fight" in q or "bully" in q:
        # Prioritize highest-severity / exact-category moments, then restore time order
        ranked = sorted(
            items,
            key=lambda it: (
                1 if ("fight" in q and str(it[0].get("category", "")).upper() == "FIGHT")
                or ("bully" in q and str(it[0].get("category", "")).upper() == "BULLYING") else 0,
                _SEV_SCORE.get(str(it[0].get("severity", "MEDIUM")).upper(), 1),
                float(it[0].get("t", 0)),
            ),
            reverse=True,
        )[:limit]
        return sorted(ranked, key=lambda it: float(it[0].get("t", 0)))
    # General summary across >limit events: opening, climax, and latest event
    peak_idx = max(
        range(1, len(items) - 1),
        key=lambda i: _SEV_SCORE.get(str(items[i][0].get("severity", "MEDIUM")).upper(), 1),
    )
    idxs = sorted({0, peak_idx, len(items) - 1})
    return [items[i] for i in idxs[:limit]]


def _direct_verdict_lead(items: list[tuple[dict[str, Any], dict[str, Any], str]]) -> str:
    """Build a direct 1-sentence plain-English headline telling what kind of event occurred."""
    cats = {str(a.get("category", "")).upper() for a, _, _ in items}
    scene = next((sc for _, _, sc in items if sc), "")
    where = f" in this {scene}" if scene else ""

    if "FIGHT" in cats and "BULLYING" in cats:
        what = "There's bullying that turns into a fight"
    elif "FIGHT" in cats and "PERSON_DOWN" in cats:
        what = "There's a fight where a student ends up on the floor"
    elif "FIGHT" in cats:
        what = "There's a physical fight happening"
    elif "BULLYING" in cats and "PERSON_DOWN" in cats:
        what = "There's bullying where a student ends up on the floor"
    elif "BULLYING" in cats:
        what = "There's bullying happening"
    elif "PERSON_DOWN" in cats:
        what = "A student drops onto the floor"
    elif "CROWD_SURGE" in cats:
        what = "There's heavy crowding"
    else:
        what = "Students are having a tense confrontation"
    return f"{what}{where}."


def _local_chat_fallback(question: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic conversational fallback if OPENAI_API_KEY is missing or API fails."""
    q = question.lower()
    asking_crowd = any(k in q for k in ("crowd", "surge", "busy", "peak", "occupancy"))
    asking_specific = any(k in q for k in ("fight", "bully", "down", "fall", "hurt", "injur"))

    matched_items: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    peak_note: Optional[str] = None
    peak_ts: Optional[dict[str, Any]] = None

    for ctx in contexts:
        feed = ctx.get("feedId", "CAM")
        job_id = ctx.get("jobId")
        scene = str(ctx.get("sceneType") or "").strip()
        for a in ctx.get("alerts", []):
            if _matches_question(q, a):
                ts_obj = {
                    "t": a["t"],
                    "label": f"{a['time']} · {a.get('category', a.get('severity', 'ALERT'))}",
                    "jobId": job_id,
                    "feedId": feed,
                    "severity": a.get("severity", "HIGH"),
                }
                matched_items.append((a, ts_obj, scene))

        if asking_crowd and peak_note is None:
            pw = ctx.get("kpi", {}).get("peakWindow", {})
            if pw and pw.get("max", 0) > 0:
                peak_ts = {
                    "t": float(pw.get("start", 0)),
                    "label": f"{_fmt_clock(float(pw.get('start', 0)))} · PEAK ({pw.get('max')} people)",
                    "jobId": job_id,
                    "feedId": feed,
                    "severity": "MEDIUM",
                }
                place = f"in the {scene}" if scene else "here"
                peak_note = (
                    f"It got busiest {place} between {_fmt_short_time(float(pw.get('start', 0)))} and "
                    f"{_fmt_short_time(float(pw.get('end', 0)))}, with up to {pw.get('max')} people in view."
                )

    if asking_crowd and not asking_specific and peak_note and peak_ts is not None:
        return {"answer": peak_note, "timestamps": [peak_ts]}

    if not matched_items and not peak_note:
        if "fight" in q:
            return {"answer": "No fighting showed up in this video.", "timestamps": []}
        if "bully" in q:
            return {"answer": "I didn't spot clear bullying in this video.", "timestamps": []}
        return {"answer": "Nothing unusual showed up for that in this video.", "timestamps": []}

    limit = 2 if asking_specific else 3
    chosen = _pick_relevant(matched_items, limit, q)
    timestamps = [item[1] for item in chosen]
    if peak_ts and asking_crowd:
        timestamps.append(peak_ts)

    sentences: list[str] = []
    if not asking_specific:
        sentences.append(_direct_verdict_lead(matched_items))

    if len(chosen) == 1:
        a, _, _ = chosen[0]
        prefix = "Yes — around" if asking_specific else "Around"
        sentences.append(f"{prefix} {_fmt_short_time(float(a['t']))}, {_clean_sentence(a)}.")
    elif len(chosen) == 2:
        a1, a2 = chosen[0][0], chosen[1][0]
        prefix = "Yes — around" if asking_specific else "Around"
        sentences.append(f"{prefix} {_fmt_short_time(float(a1['t']))}, {_clean_sentence(a1)}.")
        sentences.append(f"Then around {_fmt_short_time(float(a2['t']))}, {_clean_sentence(a2)}.")
    elif len(chosen) >= 3:
        a1, a2, a3 = chosen[0][0], chosen[1][0], chosen[2][0]
        sentences.append(
            f"First around {_fmt_short_time(float(a1['t']))}, {_clean_sentence(a1)}."
        )
        sentences.append(
            f"By {_fmt_short_time(float(a2['t']))}, {_clean_sentence(a2)}, and around {_fmt_short_time(float(a3['t']))}, {_clean_sentence(a3)}."
        )

    if peak_note and asking_crowd:
        sentences.append(peak_note)

    return {
        "answer": " ".join(sentences),
        "timestamps": timestamps[:5],
    }


def answer_safety_query(
    db: JobDatabase,
    question: str,
    job_id: Optional[str] = None,
    scope: str = "current",
    history: Optional[list[dict[str, str]]] = None,
    model: str = DEFAULT_OPENAI_MODEL,
) -> dict[str, Any]:
    """Query processed CCTV telemetry & incidents using text-only gpt-6-luna."""
    contexts: list[dict[str, Any]] = []

    if scope == "all":
        for j in db.list_jobs(limit=15):
            if j.get("status") == "COMPLETED":
                res = db.load_result(j["id"])
                if res:
                    contexts.append(_compact_video_context(res))
    else:
        target_id = job_id
        if not target_id:
            for j in db.list_jobs(limit=10):
                if j.get("status") == "COMPLETED":
                    target_id = j["id"]
                    break
        if target_id:
            res = db.load_result(target_id)
            if res:
                contexts.append(_compact_video_context(res))

    if not contexts:
        return {
            "answer": "No processed videos are available yet. Upload and analyze a video first.",
            "timestamps": [],
        }

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return _local_chat_fallback(question, contexts)

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        system_prompt = (
            "You are a helpful school safety teammate answering questions about CCTV clips. "
            "Reply ONLY using the provided processed video telemetry JSON, in natural, conversational plain English "
            "(refer to people as 'student' or 'students'). Always give the direct answer first in your opening sentence "
            "(e.g., 'There's bullying that turns into a fight in this corridor.' or 'Yes, two students fight around 0:19.'), "
            "then briefly explain what happens in 1–2 short everyday sentences (~25–50 words total).\n"
            "STRICT FORMATTING RULES:\n"
            "- NEVER use bullet points, numbered lists, or line-by-line logs.\n"
            "- NEVER include bracketed IDs or uppercase labels in the text (NO `[2A0CA5CD4817]`, NO `(BULLYING):`, NO `(HIGH)`).\n"
            "- Mention times naturally like 'around 0:11' or 'at 0:19', and put the clickable entries in `timestamps`.\n"
            "Return strict JSON:\n"
            "{\n"
            '  "answer": "1-2 short conversational human sentences without bullets or tags.",\n'
            '  "timestamps": [\n'
            '    {"t": 46.41, "label": "00:46 · FIGHT", "jobId": "exact jobId", "feedId": "exact feedId", "severity": "CRITICAL|HIGH|MEDIUM"}\n'
            "  ]\n"
            "}"
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for h in (history or [])[-4:]:
            role = h.get("role", "user")
            if role in ("user", "assistant") and h.get("content"):
                messages.append({"role": role, "content": h["content"]})

        messages.append(
            {
                "role": "user",
                "content": f"Processed CCTV Data:\n{json.dumps(contexts)}\n\nQuestion: {question}",
            }
        )

        parsed = create_json_completion(
            client,
            model=model,
            messages=messages,
            max_completion_tokens=220,
        )
        timestamps = []
        for ts in parsed.get("timestamps", []):
            if "t" in ts:
                timestamps.append(
                    {
                        "t": float(ts["t"]),
                        "label": str(ts.get("label", _fmt_clock(float(ts["t"])))),
                        "jobId": ts.get("jobId") or contexts[0].get("jobId"),
                        "feedId": str(ts.get("feedId") or contexts[0].get("feedId", "CAM")),
                        "severity": str(ts.get("severity", "HIGH")).upper(),
                    }
                )
        return {
            "answer": str(parsed.get("answer", "No matching information found.")),
            "timestamps": timestamps[:8],
        }
    except Exception:
        return _local_chat_fallback(question, contexts)

