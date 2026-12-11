"""FastAPI server for the CamEx Fight & Spatial Analytics Backend."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

from dotenv import load_dotenv
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ._version import __version__
from .chatbot import answer_safety_query
from .database import JobDatabase
from .orchestrator import PipelineOrchestrator, sha256_file

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
VDET_REPO = BASE_DIR / "backend" / "vendor" / "Violence-Detection"
VDET_CHECKPOINT = BASE_DIR / "models" / "vdet_small.pt"
_POSE_MODEL = BASE_DIR / "models" / "yolov8n-pose.pt"
YOLO_MODEL = str(_POSE_MODEL if _POSE_MODEL.exists() else BASE_DIR / "models" / "yolov8n.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

db = JobDatabase(STORAGE_DIR / "jobs.db")
orchestrator = PipelineOrchestrator(
    db=db,
    storage_dir=STORAGE_DIR,
    vdet_repo=VDET_REPO,
    vdet_checkpoint=VDET_CHECKPOINT,
    yolo_model=YOLO_MODEL,
    device=DEVICE,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="CamEx Safety Analytics API", version=__version__, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "version": __version__,
        "device": DEVICE,
        "vdetCheckpoint": VDET_CHECKPOINT.exists(),
    }


def _summarize_job(job: dict) -> dict:
    """Attach lightweight result summary fields for completed jobs."""
    item = dict(job)
    rp = item.get("result_path")
    if item.get("status") != "COMPLETED" or not rp:
        return item
    p = Path(rp)
    if not p.is_file():
        return item
    try:
        res = json.loads(p.read_text(encoding="utf-8"))
        alerts = res.get("alerts", [])
        item["duration"] = res.get("duration")
        item["alertCount"] = len(alerts)
        item["criticalCount"] = sum(
            1 for a in alerts if str(a.get("severity", "")).upper() == "CRITICAL"
        )
        item["sceneType"] = res.get("sceneType")
        item["previewThumb"] = alerts[0].get("thumb") if alerts else res.get("heatmap")
        item["headline"] = res.get("insights", {}).get("headline")
    except Exception:
        pass
    return item


def _is_delete_disabled(request: Request) -> bool:
    """Block destructive job deletion on Beacon deployments or when DISABLE_DELETE is set."""
    host = (request.headers.get("host") or "").split(":")[0].lower()
    env_disabled = os.environ.get("DISABLE_DELETE", "").strip().lower() in ("1", "true", "yes")
    return env_disabled or host == "beacon.host" or host.endswith(".beacon.host")


@app.get("/api/jobs")
async def list_jobs():
    return {"jobs": [_summarize_job(job) for job in db.list_jobs()]}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/results/{job_id}")
async def get_result(job_id: str):
    result = db.load_result(job_id)
    if not result:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        raise HTTPException(status_code=409, detail=f"Job status is {job['status']}")
    return result


@app.post("/api/analyze")
async def analyze_video(
    file: Annotated[UploadFile, File()],
    feed_id: Annotated[str, Form()] = "CAM-01",
    use_openai: Annotated[bool, Form()] = True,
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    job_id = uuid.uuid4().hex[:12]
    dest = UPLOADS_DIR / f"{job_id}_{Path(file.filename).name}"
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)

    video_hash = sha256_file(dest)
    cached = db.find_cached_job(video_hash)
    if cached:
        # Remove duplicate upload and reuse cached result
        dest.unlink(missing_ok=True)
        return {"jobId": cached["id"], "cached": True, "status": "COMPLETED"}

    db.create_job(
        job_id=job_id,
        video_hash=video_hash,
        filename=file.filename,
        video_path=str(dest),
        feed_id=feed_id,
    )
    orchestrator.submit(job_id, dest, feed_id=feed_id, use_openai=use_openai)
    return {"jobId": job_id, "cached": False, "status": "QUEUED"}


@app.post("/api/jobs/{job_id}/reanalyze")
async def reanalyze_job(
    job_id: str,
    use_openai: Annotated[bool, Form()] = True,
):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") in ("QUEUED", "RUNNING"):
        raise HTTPException(status_code=409, detail="Job is already running")
    video_path = Path(job["video_path"])
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Source video file no longer exists on disk")

    db.update_job(
        job_id,
        status="QUEUED",
        progress=0,
        stage_label="Queued for re-analysis",
        error="",
    )
    orchestrator.submit(job_id, video_path, feed_id=job["feed_id"], use_openai=use_openai)
    return {"jobId": job_id, "status": "QUEUED"}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, request: Request):
    if _is_delete_disabled(request):
        raise HTTPException(status_code=403, detail="Delete is disabled in Beacon/deployed mode")

    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") in ("QUEUED", "RUNNING"):
        raise HTTPException(status_code=409, detail="Cannot delete an active job")

    job_dir = STORAGE_DIR / "jobs" / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)

    video_path_str = job.get("video_path")
    if video_path_str and db.count_jobs_using_video(video_path_str, exclude_job_id=job_id) == 0:
        Path(video_path_str).unlink(missing_ok=True)

    db.delete_job(job_id)
    return {"deleted": True, "jobId": job_id}


@app.get("/media/{job_id}/video")
async def stream_video(job_id: str):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Video not found")
    playable = STORAGE_DIR / "jobs" / job_id / "playable.mp4"
    if playable.is_file():
        return FileResponse(playable, media_type="video/mp4")
    if not Path(job["video_path"]).exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(job["video_path"], media_type="video/mp4")


@app.get("/media/{job_id}/{asset_path:path}")
async def get_job_asset(job_id: str, asset_path: str):
    target = (STORAGE_DIR / "jobs" / job_id / asset_path).resolve()
    root = (STORAGE_DIR / "jobs" / job_id).resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(target, headers={"Cache-Control": "no-cache, must-revalidate"})


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    jobId: Optional[str] = None
    scope: str = "current"
    history: list[ChatMessage] = []


@app.post("/api/chat")
async def chat_with_results(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    return answer_safety_query(
        db=db,
        question=req.question.strip(),
        job_id=req.jobId,
        scope=req.scope,
        history=[m.model_dump() for m in req.history],
    )


@app.websocket("/ws/jobs/{job_id}")
async def job_progress_ws(websocket: WebSocket, job_id: str):
    await websocket.accept()
    job = db.get_job(job_id)
    if job:
        await websocket.send_json(
            {
                "jobId": job_id,
                "status": job["status"],
                "progress": job["progress"],
                "stage": job["stage_label"],
            }
        )
        if job["status"] in ("COMPLETED", "FAILED"):
            await websocket.close()
            return

    loop = asyncio.get_running_loop()
    q = orchestrator.subscribe(job_id, loop)
    try:
        while True:
            msg = await q.get()
            await websocket.send_json(msg)
            if msg["status"] in ("COMPLETED", "FAILED"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        orchestrator.unsubscribe(job_id, q)
