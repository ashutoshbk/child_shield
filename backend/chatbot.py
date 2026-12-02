"""Option 1: Telemetry & Incident RAG Chatbot (text-only gpt-4o-mini + local fallback)."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from .database import JobDatabase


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


def _local_chat_fallback(question: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic fallback if OPENAI_API_KEY is missing or API fails."""
    q = question.lower()
    matched_ts: list[dict[str, Any]] = []
    lines: list[str] = []

    for ctx in contexts:
        feed = ctx.get("feedId", "CAM")
        job_id = ctx.get("jobId")
        for a in ctx.get("alerts", []):
            cat = str(a.get("category", "")).lower()
            text = f"{a.get('headline', '')} {a.get('description', '')} {cat}".lower()
            is_match = (
                ("fight" in q and ("fight" in text or "altercation" in text or a.get("severity") == "CRITICAL"))
                or ("bully" in q and "bully" in text)
                or ("crowd" in q or "surge" in q)
                or not any(k in q for k in ("fight", "bully", "crowd", "surge", "peak"))
            )
            if is_match:
                matched_ts.append(
                    {
                        "t": a["t"],
                        "label": f"{a['time']} · {a.get('category', a.get('severity', 'ALERT'))}",
                        "jobId": job_id,
                        "feedId": feed,
                        "severity": a.get("severity", "HIGH"),
                    }
                )
                lines.append(f"• [{feed}] {a['time']} ({a.get('category', a['severity'])}): {a['headline']} — {a['description']}")

        if "crowd" in q or "peak" in q or "occupancy" in q:
            pw = ctx.get("kpi", {}).get("peakWindow", {})
            if pw:
                matched_ts.append(
                    {
                        "t": float(pw.get("start", 0)),
                        "label": f"{_fmt_clock(float(pw.get('start', 0)))} · PEAK ({pw.get('max')} people)",
                        "jobId": job_id,
                        "feedId": feed,
                        "severity": "MEDIUM",
                    }
                )
                lines.append(
                    f"• [{feed}] Peak occupancy was {pw.get('max')} people between {_fmt_clock(pw.get('start', 0))} and {_fmt_clock(pw.get('end', 0))}."
                )

    if not lines:
        return {
            "answer": "No matching incidents were found in the processed results for that query.",
            "timestamps": [],
        }

    return {
        "answer": "Here is what was found in the processed results:\n" + "\n".join(lines[:6]),
        "timestamps": matched_ts[:6],
    }


def answer_safety_query(
    db: JobDatabase,
    question: str,
    job_id: Optional[str] = None,
    scope: str = "current",
    history: Optional[list[dict[str, str]]] = None,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Query processed CCTV telemetry & incidents using text-only gpt-4o-mini."""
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
            "You are the CamEx AI Safety Assistant inside a school/college CCTV dashboard. "
            "Answer the user's question ONLY using the provided processed video telemetry JSON. "
            "Be concise, clear, and use plain English (refer to people as 'student' or 'students'). "
            "Whenever you mention an incident or peak occupancy moment, include its exact entry in `timestamps` "
            "so the user can click to jump the video player straight to that second.\n"
            "Return strict JSON:\n"
            "{\n"
            '  "answer": "Concise helpful answer in 1-4 sentences.",\n'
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

        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
            max_tokens=400,
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")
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

