# Changelog

All notable changes to **CamEx Safety Monitor** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) (`MAJOR.MINOR.PATCH`).

## [Unreleased]

### Added
- Centralized Semantic Versioning (`VERSION`, `backend/_version.py`, `scripts/bump_version.py`, CI version consistency check, and version exposure in `/api/health`).

## [1.0.0] - 2026-12-03

### Added
- Full-stack school & campus CCTV safety analytics platform (`backend/` + `frontend/`).
- Local GPU spatial tracking (**YOLOv8n + ByteTrack**) with occupancy timelines and heatmaps.
- Spatiotemporal violence & bullying scoring (**VideoMAE-S**).
- Single-call **OpenAI Vision (`gpt-4o-mini`)** incident classification and AI Session Debrief with local fallback.
- FastAPI + SQLite + WebSocket orchestrator with SHA-256 caching and `/api/chat` RAG Safety Assistant.
- React 19 + Vite + Tailwind SOC terminal dashboard.
