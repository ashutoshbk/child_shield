"""Stage 1A: Local VideoMAE-S action/violence detector wrapper."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np


class ActionDetector:
    """Wraps VideoMAE-S (vdet_small.pt) to score 3.2s windows every 1s."""

    def __init__(self, repo_dir: Path, checkpoint_path: Path, device: str = "cuda"):
        self.repo_dir = repo_dir
        self.checkpoint_path = checkpoint_path
        self.device = device

        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        from vdet.stream import ViolenceDetector

        self.detector = ViolenceDetector(
            str(self.checkpoint_path), device=self.device, stride_sec=1.0
        )

    def analyze(self, video_path: Path, on_threshold: float = 0.45) -> dict[str, Any]:
        from vdet.stream import extract_events

        tl = self.detector.analyze(str(video_path), batch=8)
        pad = (tl.t_end[1] - tl.t_end[0]) / 2 if len(tl.t_end) > 1 else tl.window_sec / 2
        events = extract_events(
            tl.t_center,
            tl.smoothed(3),
            on=on_threshold,
            off=0.25,
            min_dur=0.5,
            merge_gap=0.8,
            pad=pad,
        )

        top_score = float(np.max(tl.prob)) if len(tl.prob) else 0.0
        top_time = float(tl.t_center[int(np.argmax(tl.prob))]) if len(tl.prob) else 0.0

        return {
            "duration": float(tl.duration),
            "fps": float(tl.fps),
            "topScore": round(top_score, 3),
            "topTime": round(top_time, 2),
            "events": [e.to_dict() for e in events],
            "timeline": {
                "t": np.round(tl.t_center, 2).tolist(),
                "p": np.round(tl.prob, 3).tolist(),
            },
        }
