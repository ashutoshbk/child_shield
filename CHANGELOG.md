# Changelog

All notable changes to **CamEx Safety Monitor** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`MAJOR.MINOR.PATCH`).

## [Unreleased]

## [1.3.0] - 2026-12-17

### Added
- Live canvas overlay in `VideoFeed` rendering interpolated all-people bounding boxes (`green` for bystanders, alert-severity color for involved participants) and an active `INCIDENT FOCUS` reticle with `Boxes` and `Focus` toggles.
- High-resolution per-frame person tracking (`frameTracks`) in `SpatialTracker` (`imgsz=1280`, `conf=0.14`) with tracker reset per job, occlusion gap bridging, and velocity-adaptive coordinate smoothing.
- High-detail (`1024x576`, `detail="high"`) `gpt-6-luna` `incidentBox` localization per confirmed alert (`_localize_alert_boxes_with_vlm`) mapped onto tracked participants in `PipelineOrchestrator._refine_incident_focus`.

### Changed
- Updated `backend/chatbot.py` and `SafetyChatbot.tsx` for cleaner conversational safety answers, question-matched event prioritization, and interactive timestamp navigation.
- Updated `VideoFeed` aspect-ratio mapping (`object-contain`) and added live `.env` reload in `vlm_analyzer.py`.

## [1.2.1] - 2026-12-11

### Added
- Safe pull-before-push team deployment script (`scripts/deploy_beacon.py`) with HTTP Basic Auth support, live job/media preservation, `--dry-run`, and fail-closed overwrite protection.
- Updated `.env.example` and `README.md` with Beacon team deployment variables and usage instructions.

### Fixed
- Updated `POST /api/jobs/{job_id}/reanalyze` to re-run and update existing Video Library entries in-place without creating duplicate job rows, while clearing stale alert thumbnails and skipping redundant `.mp4` transcoding in `PipelineOrchestrator`.

## [1.2.0] - 2026-12-05

### Added
- Switched spatial tracking to `models/yolov8n-pose.pt` for aggressive wrist/arm (`POSE_STRIKE`) and horizontal posture (`PERSON_DOWN`) signals with tight action ROIs.
- Added ByteTrack trajectory dynamics (`ENCIRCLEMENT` & `RUSH` detection) on CPU in `SpatialTracker` with unified `_IntervalTracker` grouping.
- Added pre-incident buildup context frames (`pre_incident`), 2x2 temporal+zoom VLM keyframe strips, and `actionTimeline` risk overlay + auto-scaled Y-axis in `OccupancyChart`.
- Added chronological `Time | Severity` sorting in `IncidentLog`, specific `actionLabel` sub-labels, updated Dezzex branding/assets, and Video Library + chat UX refinements.

### Changed
- Fused `poseEvents` and `trackEvents` spatial cues + prioritized ROIs directly into overlapping VideoMAE candidates and forwarded `spatial_cues` telemetry to `gpt-6-luna`.
- Enhanced foot-density heatmap rendering (`cool-blue -> warm-amber`) and added `Cache-Control: no-cache` headers on media routes.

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
