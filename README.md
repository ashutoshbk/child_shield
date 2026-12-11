# CamEx Safety Monitor

A full-stack, scenario-agnostic **School & Campus CCTV Safety Analytics** platform combining local GPU action & spatial tracking (**VideoMAE-S + YOLOv8n + ByteTrack**), **single-call OpenAI Vision** enrichment, an **AI Safety Assistant Chatbot**, and a **SOC Terminal React Dashboard**.

---

## Architecture

```text
Video Upload (.mp4 / .avi / .mov)
        │
        ├──► 1. YOLOv8n + ByteTrack (10 FPS, GPU)
        │       └── Occupancy timeline, unique tracks, proximity clusters, heatmap.jpg
        │
        ├──► 2. VideoMAE-S (vdet_small.pt, GPU)
        │       └── Spatiotemporal fight & bullying action scoring
        │
        ├──► 3. Single-Call OpenAI Vision (gpt-6-luna, low-detail, max 10 distinct frames)
        │       └── Classifies FIGHT / BULLYING / CROWD_SURGE / PERSON_DOWN / ALTERCATION
        │       └── Generates plain-English descriptions & AI Session Debrief
        │
        └──► 4. FastAPI + SQLite + WebSocket Orchestrator
                └── SHA-256 caching, GPU lock, HTTP 206 video seeking, /api/chat RAG
```

---

## Project Structure

```text
camex-safety-monitor/
├── backend/                   # FastAPI API & GPU Orchestrator
│   ├── app.py                 # REST endpoints, WebSockets, media streaming
│   ├── orchestrator.py        # GPU semaphore, caching, AVI->H.264 transcoding
│   ├── action_detector.py     # VideoMAE-S wrapper
│   ├── spatial_tracker.py     # YOLOv8n + ByteTrack + heatmap generator
│   ├── vlm_analyzer.py        # 1-call OpenAI Vision + local fallback
│   ├── chatbot.py             # Telemetry RAG chatbot (/api/chat)
│   ├── database.py            # SQLite job & cache store
│   └── vendor/Violence-Detection/
├── models/                    # Local model weights (vdet_small.pt, yolov8n.pt)
├── frontend/                  # React 19 + Vite + Tailwind + TypeScript UI
├── scripts/                   # Convenience startup scripts
├── storage/                   # Runtime uploads, jobs, SQLite DB (git-ignored)
├── .env.example               # Environment template
├── CHANGELOG.md               # Keep a Changelog release history
├── VERSION                    # Single source of truth (MAJOR.MINOR.PATCH)
└── requirements.txt           # Python dependencies
```

---

## Quick Start

### 1. Environment Setup
1. Copy `.env.example` to `.env` and add your `OPENAI_API_KEY` (optional — falls back to local rule-based alerts if omitted).
2. Install Python dependencies (Python 3.10+ with CUDA recommended):
   ```bash
   pip install -r requirements.txt
   ```
3. Install frontend dependencies:
   ```bash
   cd frontend
   pnpm install
   ```

### 2. Run Locally
**Terminal 1 — Backend API (`port 8000`):**
```powershell
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
*(Or run `.\scripts\start_backend.ps1` if using `D:\ml_env`)*

**Terminal 2 — Frontend Dashboard (`port 3000`):**
```powershell
cd frontend
pnpm dev --port 3000
```
*(Or run `.\scripts\start_frontend.ps1`)*

Open **[http://localhost:3000/](http://localhost:3000/)** in your browser.

---

## Versioning & Releases

This project follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) (`MAJOR.MINOR.PATCH`) and [Keep a Changelog](https://keepachangelog.com/en/1.1.0/):

- **Single source of truth:** [`VERSION`](VERSION) (loaded by `backend/_version.py` for FastAPI & `/api/health`, and kept in sync with `frontend/package.json` and [`CHANGELOG.md`](CHANGELOG.md)).
- **Version bumps:**
  - `MAJOR` (`X.0.0`): Incompatible API or pipeline contract changes.
  - `MINOR` (`0.X.0`): Backward-compatible features or UI/model capabilities.
  - `PATCH` (`0.0.X`): Backward-compatible bug fixes and maintenance.
- **Verify consistency:**
  ```powershell
  python scripts/bump_version.py --check
  ```
- **Bump version (and optionally create a local annotated `vX.Y.Z` tag):**
  ```powershell
  python scripts/bump_version.py patch   # or: minor | major | 1.2.3 [--tag]
  ```
- **GitHub tags:** Release tags use the `vMAJOR.MINOR.PATCH` format (e.g., `v1.0.0`).

---

## Team Static Deployment (Beacon.host)

To append newly tested local videos to `https://camex-safety-monitor.beacon.host` **without overwriting or deleting older hosted videos**:

1. Set `BEACON_API_KEY`, `BEACON_SLUG=camex-safety-monitor`, and (if password-protected) `BEACON_SITE_USER` / `BEACON_SITE_PASS` in `.env`.
2. Analyze the test video locally at `http://localhost:3000/`.
3. Preview the merge plan safely (`--dry-run`) and then publish:
   ```powershell
   python scripts/deploy_beacon.py --dry-run
   python scripts/deploy_beacon.py
   ```
   `scripts/deploy_beacon.py` pulls all existing live jobs and media first and aborts automatically if the existing `jobs.json` cannot be read.
