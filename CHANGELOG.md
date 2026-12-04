# Changelog

All notable changes to **CamEx Safety Monitor** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`MAJOR.MINOR.PATCH`).

## [Unreleased]

## [1.1.0] - 2026-12-04

### Added
- Centralized Semantic Versioning (`VERSION`, `backend/_version.py`, `scripts/bump_version.py`, CI version consistency check, and version exposure in `/api/health`).
- **Analyzed Video Library** modal (`VideoLibraryDialog`) beside **Analyze Video** with search, thumbnail previews, alert/critical counts, job switching, and inline two-step deletion.
- `DELETE /api/jobs/{job_id}` endpoint and `JobDatabase` cleanup helpers, with automatic deletion disablement on Beacon deployments (`*.beacon.host`, `DISABLE_DELETE=true`, and `VITE_DISABLE_DELETE=true`).
- Enriched `/api/jobs` summaries (`duration`, `alertCount`, `criticalCount`, `sceneType`, `previewThumb`, `headline`).
- Visual keyframe deduplication (`max_frames=10`), peak-motion frame snapping (`_snap_to_peak_motion`), and post-VLM semantic alert deduplication (`_deduplicate_alerts`).

### Changed
- Upgraded OpenAI Vision and RAG Chatbot default model from `gpt-4o-mini` to `gpt-6-luna` via shared `backend/openai_utils.py` (`max_completion_tokens` and `reasoning_effort="none"`).
- Improved stage-1 action/proximity sensitivity, per-event primary coverage, and `IncidentLog` severity ordering (`LOW → MEDIUM → HIGH → CRITICAL`) including non-overlapping spatial events.

## [1.0.0] - 2026-12-03

### Added
- Full-stack school & campus CCTV safety analytics platform (`backend/` + `frontend/`).
- Local GPU spatial tracking (**YOLOv8n + ByteTrack**) with occupancy timelines and heatmaps.
- Spatiotemporal violence & bullying scoring (**VideoMAE-S**).
- Single-call **OpenAI Vision (`gpt-4o-mini`)** incident classification and AI Session Debrief with local fallback.
- FastAPI + SQLite + WebSocket orchestrator with SHA-256 caching and `/api/chat` RAG Safety Assistant.
- React 19 + Vite + Tailwind SOC terminal dashboard.
