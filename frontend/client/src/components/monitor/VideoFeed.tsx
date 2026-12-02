// The CCTV "wall": video element + HUD overlay + transport controls + severity-tinted frame.
import { useMonitor } from "@/contexts/MonitorContext";
import { fmtClock, sevStyle } from "@/lib/monitor";
import { Pause, Play, RotateCcw, Volume2, VolumeX } from "lucide-react";
import { forwardRef } from "react";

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
  const armed = activeSeverity !== null;
  const sev = armed ? sevStyle(activeSeverity!) : null;
  const dur = duration || data.duration;
  const pct = dur ? (currentTime / dur) * 100 : 0;

  return (
    <div
      className={`relative overflow-hidden rounded-md border bg-black transition-[border-color,box-shadow] duration-300 ${
        armed
          ? `${sev!.border} shadow-[0_0_40px_-8px_oklch(0.63_0.24_25/40%)]`
          : "border-border"
      }`}
    >
      {/* Video */}
      <div className="scanlines relative aspect-video w-full">
        <video
          ref={ref}
          src={data.video}
          className="h-full w-full object-cover"
          playsInline
          preload="auto"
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
            className={`animate-alertin pointer-events-none absolute inset-x-0 bottom-14 mx-3 flex items-center gap-2 rounded border ${sev!.border} bg-black/70 px-3 py-2 backdrop-blur-sm`}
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
      <div className="flex items-center gap-3 border-t border-border bg-card px-3 py-2.5">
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
        <div className="relative flex-1">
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
