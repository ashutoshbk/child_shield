// The CCTV "wall": video element + live tracking & incident focus canvas + transport controls.
import {
  useMonitor,
  type FrameTrackSample,
  type NormBox,
  type TrackedPersonBox,
} from "@/contexts/MonitorContext";
import { fmtClock, sevStyle } from "@/lib/monitor";
import {
  Crosshair,
  Pause,
  Play,
  RotateCcw,
  Scan,
  Volume2,
  VolumeX,
} from "lucide-react";
import {
  forwardRef,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace("#", "");
  const num = parseInt(clean, 16);
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpBox(a: NormBox, b: NormBox, t: number): NormBox {
  return [
    lerp(a[0], b[0], t),
    lerp(a[1], b[1], t),
    lerp(a[2], b[2], t),
    lerp(a[3], b[3], t),
  ];
}

function interpolateTracksAtTime(
  tracks: FrameTrackSample[],
  t: number,
  fallbackFocus: NormBox | null,
): { boxes: TrackedPersonBox[]; focus: NormBox | null } {
  if (!tracks.length) {
    return { boxes: [], focus: fallbackFocus };
  }

  let lo = 0;
  let hi = tracks.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (tracks[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }

  const prev = tracks[lo];
  const next = tracks[Math.min(tracks.length - 1, lo + 1)];
  const dt = next.t - prev.t;

  // Outside tracked span (>0.35s away), don't leave stale boxes hanging
  if (t < tracks[0].t - 0.35 || t > tracks[tracks.length - 1].t + 0.35) {
    return { boxes: [], focus: fallbackFocus };
  }

  const alpha =
    dt > 1e-4 ? Math.max(0, Math.min(1, (t - prev.t) / dt)) : 0;

  let boxes: TrackedPersonBox[];
  if (alpha <= 0.01 || prev === next || dt > 0.65) {
    const chosen = alpha > 0.5 ? next : prev;
    boxes = chosen.boxes;
  } else {
    const nextMap = new Map<number, TrackedPersonBox>();
    for (const nb of next.boxes) {
      nextMap.set(nb[0], nb);
    }
    const seen = new Set<number>();
    boxes = [];
    for (const pb of prev.boxes) {
      const nb = nextMap.get(pb[0]);
      if (nb) {
        seen.add(pb[0]);
        boxes.push([
          pb[0],
          lerp(pb[1], nb[1], alpha),
          lerp(pb[2], nb[2], alpha),
          lerp(pb[3], nb[3], alpha),
          lerp(pb[4], nb[4], alpha),
          pb[5] || nb[5] ? 1 : 0,
        ]);
      } else if (alpha < 0.6) {
        boxes.push(pb);
      }
    }
    if (alpha > 0.4) {
      for (const nb of next.boxes) {
        if (!seen.has(nb[0])) {
          boxes.push(nb);
        }
      }
    }
  }

  let focus: NormBox | null = null;
  if (prev.focus && next.focus && dt <= 0.65) {
    focus = lerpBox(prev.focus, next.focus, alpha);
  } else {
    focus = (alpha > 0.5 ? next.focus : prev.focus) ?? prev.focus ?? next.focus ?? null;
  }

  return { boxes, focus: focus ?? fallbackFocus };
}

function drawCornerBrackets(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  len: number,
  color: string,
  lineWidth: number,
) {
  const c = Math.min(len, w * 0.35, h * 0.35);
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + c);
  ctx.lineTo(x, y);
  ctx.lineTo(x + c, y);
  // Top-right
  ctx.moveTo(x + w - c, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + c);
  // Bottom-left
  ctx.moveTo(x, y + h - c);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x + c, y + h);
  // Bottom-right
  ctx.moveTo(x + w - c, y + h);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w, y + h - c);
  ctx.stroke();
}

export const VideoFeed = forwardRef<
  HTMLVideoElement,
  {
    currentTime: number;
    duration: number;
    playing: boolean;
    muted: boolean;
    activeSeverity: string | null;
    activeLabel: string | null;
    occupancy: number;
    onTogglePlay: () => void;
    onToggleMute: () => void;
    onSeek: (t: number) => void;
    onRestart: () => void;
  }
>(function VideoFeed(
  {
    currentTime,
    duration,
    playing,
    muted,
    activeSeverity,
    activeLabel,
    occupancy,
    onTogglePlay,
    onToggleMute,
    onSeek,
    onRestart,
  },
  ref,
) {
  const { data } = useMonitor();
  const localVideoRef = useRef<HTMLVideoElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [showBoxes, setShowBoxes] = useState(true);
  const [showFocus, setShowFocus] = useState(true);

  const setVideoRefs = useCallback(
    (node: HTMLVideoElement | null) => {
      localVideoRef.current = node;
      if (typeof ref === "function") {
        ref(node);
      } else if (ref) {
        ref.current = node;
      }
    },
    [ref],
  );

  const armed = activeSeverity !== null;
  const sev = armed ? sevStyle(activeSeverity!) : null;
  const dur = duration || data.duration;
  const pct = dur ? (currentTime / dur) * 100 : 0;
  const tracks = data.frameTracks ?? [];
  const hasTracks = tracks.length > 0;

  const activeWindow = useMemo(
    () =>
      data.incidentWindows.find(
        (w) => currentTime >= w.start && currentTime <= w.end,
      ) ?? null,
    [currentTime, data.incidentWindows],
  );

  const drawOverlay = useCallback(
    (tNow: number) => {
      const stage = stageRef.current;
      const canvas = canvasRef.current;
      const video = localVideoRef.current;
      if (!stage || !canvas) return;

      const cw = stage.clientWidth;
      const ch = stage.clientHeight;
      if (cw <= 0 || ch <= 0) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      // Compute rendered video rect for object-contain inside stage
      const vw = video?.videoWidth || data.width || 1280;
      const vh = video?.videoHeight || data.height || 720;
      const vidAspect = vw / Math.max(1, vh);
      const boxAspect = cw / Math.max(1, ch);
      let drawW = cw;
      let drawH = ch;
      let drawX = 0;
      let drawY = 0;
      if (vidAspect > boxAspect) {
        drawW = cw;
        drawH = cw / vidAspect;
        drawY = (ch - drawH) * 0.5;
      } else {
        drawH = ch;
        drawW = ch * vidAspect;
        drawX = (cw - drawW) * 0.5;
      }

      const curWin =
        data.incidentWindows.find((w) => tNow >= w.start && tNow <= w.end) ?? null;
      const winSeverity = curWin?.severity ?? activeSeverity;
      const isAlertActive = curWin !== null || armed;
      const alertHex = winSeverity ? sevStyle(winSeverity).hex : "#e5484d";
      const fallbackFocus = curWin?.roi ?? null;
      const { boxes, focus } = interpolateTracksAtTime(tracks, tNow, fallbackFocus);
      const activeFocus = isAlertActive ? focus : null;

      // 1. Compute active incident focus box rect (no blackout/dimming overlay)
      let focusPx: [number, number, number, number] | null = null;
      if (showFocus && activeFocus) {
        const fx = drawX + activeFocus[0] * drawW;
        const fy = drawY + activeFocus[1] * drawH;
        const fw = Math.max(24, (activeFocus[2] - activeFocus[0]) * drawW);
        const fh = Math.max(24, (activeFocus[3] - activeFocus[1]) * drawH);
        focusPx = [fx, fy, fw, fh];
      }

      // 2. All-people bounding boxes: Green for non-involved, alert severity color for involved (no ID labels)
      if (showBoxes && boxes.length > 0) {
        const bystanderHex = "#22c55e";

        for (const [_tid, x1, y1, x2, y2, role] of boxes) {
          const px = drawX + x1 * drawW;
          const py = drawY + y1 * drawH;
          const pw = Math.max(8, (x2 - x1) * drawW);
          const ph = Math.max(12, (y2 - y1) * drawH);

          const isInvolved = isAlertActive && role === 1;
          const boxHex = isInvolved ? alertHex : bystanderHex;

          ctx.fillStyle = hexToRgba(boxHex, isInvolved ? 0.14 : 0.05);
          ctx.fillRect(px, py, pw, ph);
          ctx.strokeStyle = hexToRgba(boxHex, isInvolved ? 0.90 : 0.72);
          ctx.lineWidth = isInvolved ? 1.8 : 1.3;
          ctx.strokeRect(px, py, pw, ph);

          drawCornerBrackets(
            ctx,
            px,
            py,
            pw,
            ph,
            Math.max(6, Math.min(14, pw * 0.28)),
            boxHex,
            isInvolved ? 2.5 : 1.9,
          );
        }
      }

      // 3. Incident Focus Box + Reticle + Severity Label (no shadow/glow)
      if (focusPx && showFocus) {
        const [fx, fy, fw, fh] = focusPx;

        ctx.strokeStyle = alertHex;
        ctx.lineWidth = 2.2;
        ctx.strokeRect(fx, fy, fw, fh);

        drawCornerBrackets(ctx, fx - 2, fy - 2, fw + 4, fh + 4, 18, "#ffffff", 2.4);

        const labelText = `INCIDENT FOCUS · ${(curWin?.label || activeLabel || "ACTIVE").slice(0, 28)}`;
        ctx.font = '700 10px "JetBrains Mono", ui-monospace, monospace';
        const ltw = ctx.measureText(labelText).width + 14;
        const lth = 18;
        const lx = Math.max(drawX + 4, Math.min(drawX + drawW - ltw - 4, fx));
        const ly = fy - lth - 4 >= drawY + 34 ? fy - lth - 4 : fy + fh + 4;
        ctx.fillStyle = hexToRgba(alertHex, 0.94);
        ctx.fillRect(lx, ly, ltw, lth);
        ctx.fillStyle = winSeverity === "MEDIUM" ? "#0b0b0b" : "#ffffff";
        ctx.textBaseline = "middle";
        ctx.fillText(labelText, lx + 7, ly + lth * 0.5 + 0.5);
      }
    },
    [
      activeLabel,
      activeSeverity,
      armed,
      data.height,
      data.incidentWindows,
      data.width,
      showBoxes,
      showFocus,
      tracks,
    ],
  );

  // Smooth 60 FPS overlay loop while playing
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    const tick = () => {
      const v = localVideoRef.current;
      drawOverlay(v ? v.currentTime : currentTime);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, currentTime, drawOverlay]);

  // Redraw when paused, seeking, resizing, or toggling controls
  useEffect(() => {
    drawOverlay(currentTime);
  }, [currentTime, showBoxes, showFocus, activeWindow, data.jobId, drawOverlay]);

  useEffect(() => {
    const stage = stageRef.current;
    if (!stage || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      const v = localVideoRef.current;
      drawOverlay(v ? v.currentTime : currentTime);
    });
    ro.observe(stage);
    return () => ro.disconnect();
  }, [currentTime, drawOverlay]);

  return (
    <div
      className={`relative overflow-hidden rounded-md border bg-black transition-[border-color,box-shadow] duration-300 ${
        armed
          ? `${sev!.border} shadow-[0_0_40px_-8px_oklch(0.63_0.24_25/40%)]`
          : "border-border"
      }`}
    >
      {/* Video + Overlay Stage */}
      <div ref={stageRef} className="scanlines relative aspect-video w-full overflow-hidden bg-black">
        <video
          ref={setVideoRefs}
          src={data.video}
          className="h-full w-full object-contain"
          playsInline
          preload="auto"
        />
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full"
        />

        {/* Top-left HUD */}
        <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2 font-mono text-[11px]">
          <span className="flex items-center gap-1.5 rounded bg-black/55 px-2 py-1 backdrop-blur-sm">
            <span
              className={`inline-block h-1.5 w-1.5 rounded-full bg-[oklch(0.63_0.24_25)] ${playing ? "animate-breathe" : "opacity-50"}`}
            />
            <span className="font-700 tracking-wider text-white/90">
              {data.feedId} · LIVE
            </span>
          </span>
        </div>

        {/* Top-right occupancy chip */}
        <div className="pointer-events-none absolute right-3 top-3 rounded bg-black/55 px-2 py-1 font-mono text-[11px] backdrop-blur-sm">
          <span className="tracking-wider text-white/60">OCC </span>
          <span className="font-700 tabular-nums text-[oklch(0.85_0.13_200)]">
            {occupancy}
          </span>
        </div>

        {/* Incident banner overlay */}
        {armed && (
          <div
            className={`animate-alertin pointer-events-none absolute inset-x-0 bottom-3 mx-3 flex items-center gap-2 rounded border ${sev!.border} bg-black/70 px-3 py-2 backdrop-blur-sm`}
          >
            <span className={`inline-block h-2.5 w-2.5 rounded-full ${sev!.dot} animate-breathe`} />
            <span className={`font-mono text-xs font-700 tracking-wider ${sev!.text}`}>
              INCIDENT · {activeLabel}
            </span>
            <span className="ml-auto rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] tracking-wider text-white/70">
              {sev!.label}
            </span>
          </div>
        )}

        {/* Corner brackets for camera framing */}
        <div className="pointer-events-none absolute inset-2.5">
          {(["left-0 top-0 border-l-2 border-t-2", "right-0 top-0 border-r-2 border-t-2", "left-0 bottom-0 border-l-2 border-b-2", "right-0 bottom-0 border-r-2 border-b-2"] as const).map(
            (c, i) => (
              <span
                key={i}
                className={`absolute h-4 w-4 ${c} border-white/25`}
              />
            ),
          )}
        </div>
      </div>

      {/* Transport bar */}
      <div className="flex flex-wrap items-center gap-2.5 border-t border-border bg-card px-3 py-2.5">
        <button
          onClick={onTogglePlay}
          className="flex h-9 w-9 items-center justify-center rounded bg-primary text-primary-foreground transition-transform duration-150 active:scale-95"
          aria-label={playing ? "Pause" : "Play"}
        >
          {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 translate-x-px" />}
        </button>
        <button
          onClick={onRestart}
          className="flex h-9 w-9 items-center justify-center rounded border border-border bg-secondary text-secondary-foreground transition-transform duration-150 hover:bg-accent active:scale-95"
          aria-label="Restart"
        >
          <RotateCcw className="h-4 w-4" />
        </button>

        {/* Scrubber with incident markers */}
        <div className="relative min-w-[140px] flex-1">
          <div className="relative h-1.5 w-full rounded-full bg-secondary">
            <div
              className="absolute inset-y-0 left-0 rounded-full bg-primary/70"
              style={{ width: `${pct}%` }}
            />
            {/* incident window bands */}
            {data.incidentWindows.map((w, i) => {
              const s = sevStyle(w.severity);
              return (
                <span
                  key={i}
                  className={`absolute inset-y-0 ${s.dot} opacity-70`}
                  style={{
                    left: `${(w.start / dur) * 100}%`,
                    width: `${((w.end - w.start) / dur) * 100}%`,
                    borderRadius: 2,
                  }}
                />
              );
            })}
            {/* playhead */}
            <span
              className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-primary-foreground bg-primary shadow"
              style={{ left: `${pct}%` }}
            />
          </div>
          <input
            type="range"
            min={0}
            max={dur}
            step={0.1}
            value={currentTime}
            onChange={(e) => onSeek(parseFloat(e.target.value))}
            className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
            aria-label="Seek"
          />
        </div>

        <span className="font-mono text-xs tabular-nums text-muted-foreground">
          {fmtClock(currentTime)} / {fmtClock(dur)}
        </span>

        {/* Overlay & Incident Focus Controls */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowBoxes((v) => !v)}
            title={
              hasTracks
                ? "Toggle person bounding boxes"
                : "No box telemetry in this cached result — click Reanalyze to generate"
            }
            className={`flex h-8 items-center gap-1 rounded border px-2 font-mono text-[11px] font-600 transition-colors ${
              showBoxes
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-400"
                : "border-border bg-secondary text-muted-foreground hover:bg-accent"
            }`}
          >
            <Scan className="h-3.5 w-3.5" />
            Boxes
          </button>

          <button
            type="button"
            onClick={() => setShowFocus((v) => !v)}
            title="Toggle incident focus box"
            className={`flex h-8 items-center gap-1 rounded border px-2 font-mono text-[11px] font-600 transition-colors ${
              showFocus
                ? "border-amber-500/50 bg-amber-500/15 text-amber-400"
                : "border-border bg-secondary text-muted-foreground hover:bg-accent"
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            Focus
          </button>
        </div>

        <button
          onClick={onToggleMute}
          className="flex h-9 w-9 items-center justify-center rounded border border-border bg-secondary text-secondary-foreground transition-transform duration-150 hover:bg-accent active:scale-95"
          aria-label={muted ? "Unmute" : "Mute"}
        >
          {muted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
        </button>
      </div>
    </div>
  );
});
