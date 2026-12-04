/**
 * School Corridor Safety Monitor — SOC Terminal dashboard.
 * DESIGN: near-black slate canvas, JetBrains Mono data voice + Inter Tight prose,
 * cyan brand accent, severity scale green→yellow→amber→red reserved for alerts.
 * The HTML5 video playhead is the single source of truth: as it plays,
 * alerts fire, the live occupancy ticks, and timeline/log state updates.
 */
import { useMonitor } from "@/contexts/MonitorContext";
import { StatusBar } from "@/components/monitor/StatusBar";
import { VideoFeed } from "@/components/monitor/VideoFeed";
import { AlertRail, type FiredAlert } from "@/components/monitor/AlertRail";
import { KpiGrid } from "@/components/monitor/KpiGrid";
import { OccupancyChart } from "@/components/monitor/OccupancyChart";
import { IncidentLog } from "@/components/monitor/IncidentLog";
import { HeatmapPanel } from "@/components/monitor/HeatmapPanel";
import { SessionDebrief } from "@/components/monitor/SessionDebrief";
import { SafetyChatbot } from "@/components/monitor/SafetyChatbot";
import { VideoLibraryDialog } from "@/components/monitor/VideoLibraryDialog";
import { sevStyle } from "@/lib/monitor";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Cpu, Film, Loader2, Radio, RefreshCw, Upload } from "lucide-react";

export default function Home() {
  const {
    data,
    jobs,
    activeJobId,
    backendOnline,
    analyzing,
    progress,
    stageLabel,
    selectJob,
    deleteJob,
    uploadVideo,
    reanalyzeCurrent,
    refreshJobs,
  } = useMonitor();
  const [libraryOpen, setLibraryOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState<number>(data.duration);
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(true);
  const [fired, setFired] = useState<FiredAlert[]>([]);
  const firedSet = useRef<Set<number>>(new Set());

  // Reset playhead when switching jobs/videos
  useEffect(() => {
    firedSet.current.clear();
    setFired([]);
    setCurrentTime(0);
    setDuration(data.duration);
    setPlaying(false);
  }, [data.jobId, data.duration]);

  // occupancy lookup keyed by integer second
  const occByT = useMemo(() => {
    const m = new Map<number, number>();
    data.occupancy.forEach((o) => m.set(o.t, o.count));
    return m;
  }, [data.occupancy]);
  const occupancy = occByT.get(Math.floor(currentTime)) ?? data.kpi.avgOccupancy;

  // active incident window at the current playhead
  const activeWindow = useMemo(
    () =>
      data.incidentWindows.find(
        (w) => currentTime >= w.start && currentTime <= w.end,
      ) ?? null,
    [currentTime, data.incidentWindows],
  );
  const activeSeverity = activeWindow?.severity ?? null;
  const activeLabel = activeWindow?.label ?? null;

  // fire alerts as the playhead crosses each alert timestamp
  const handleTimeUpdate = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    const t = v.currentTime;
    setCurrentTime(t);
    data.alerts.forEach((a, idx) => {
      if (t >= a.t && !firedSet.current.has(idx)) {
        firedSet.current.add(idx);
        const fa: FiredAlert = { ...(a as FiredAlert), firedAtIndex: idx };
        setFired((prev) => [...prev, fa]);
        const s = sevStyle(a.severity);
        toast.custom(
          () => (
            <div
              className={`flex items-center gap-2 rounded-md border ${s.border} ${s.bg} bg-card/95 px-3 py-2 shadow-lg backdrop-blur`}
            >
              <span className={`inline-block h-2 w-2 rounded-full ${s.dot}`} />
              <span className={`font-mono text-[11px] font-700 tracking-wider ${s.text}`}>
                {s.label}
              </span>
              <span className="text-[13px] font-600 text-foreground">
                {a.headline}
              </span>
            </div>
          ),
          { duration: a.severity === "CRITICAL" ? 6000 : 4000 },
        );
      }
    });
  }, [data.alerts]);

  // reset fired alerts if user seeks backward before an alert
  useEffect(() => {
    data.alerts.forEach((a, idx) => {
      if (currentTime < a.t - 0.2 && firedSet.current.has(idx)) {
        firedSet.current.delete(idx);
        setFired((prev) => prev.filter((f) => f.firedAtIndex !== idx));
      }
    });
  }, [currentTime, data.alerts]);

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) v.play();
    else v.pause();
  }, []);

  const toggleMute = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    v.muted = !v.muted;
    setMuted(v.muted);
  }, []);

  const seek = useCallback((t: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = t;
    setCurrentTime(t);
  }, []);

  const restart = useCallback(() => {
    firedSet.current.clear();
    setFired([]);
    seek(0);
    videoRef.current?.play();
  }, [seek]);

  const isBeaconHost =
    typeof window !== "undefined" &&
    (window.location.hostname.toLowerCase() === "beacon.host" ||
      window.location.hostname.toLowerCase().endsWith(".beacon.host"));

  return (
    <div className="min-h-screen">
      <StatusBar
        currentTime={currentTime}
        occupancy={occupancy}
        playing={playing}
        activeSeverity={activeSeverity}
      />

      <main className="container space-y-2.5 py-3.5">
        {/* Sub-header intro + Upload & Job Switcher */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-border bg-card/50 px-4 py-2.5">
          <div className="flex items-center gap-2">
            <Radio className="h-4 w-4 text-primary" />
            <h1 className="font-mono text-sm font-700 tracking-wide text-foreground">
              {data.feedId}
            </h1>
            <span className="font-mono text-[11px] text-muted-foreground">
              · {data.sceneType}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {backendOnline && jobs.length > 0 && (
              <select
                value={activeJobId ?? ""}
                onChange={(e) => e.target.value && selectJob(e.target.value)}
                className="rounded border border-border bg-secondary px-2.5 py-1 font-mono text-xs text-secondary-foreground"
              >
                {jobs
                  .filter((j) => j.status === "COMPLETED")
                  .map((j) => (
                    <option key={j.id} value={j.id}>
                      {j.feed_id} — {j.filename} (#{j.id.slice(0, 6)})
                    </option>
                  ))}
              </select>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept="video/mp4,video/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) uploadVideo(f, f.name.replace(/\.[^.]+$/, "").slice(0, 12).toUpperCase());
                e.currentTarget.value = "";
              }}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={analyzing || isBeaconHost}
              title={
                isBeaconHost
                  ? "Video upload analysis requires the local GPU backend"
                  : "Upload and analyze a CCTV video"
              }
              className="flex items-center gap-1.5 rounded bg-primary px-3 py-1 font-mono text-xs font-700 text-primary-foreground transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {analyzing ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  {progress}% · {stageLabel}
                </>
              ) : (
                <>
                  <Upload className="h-3.5 w-3.5" />
                  Analyze Video
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => {
                refreshJobs();
                setLibraryOpen(true);
              }}
              className="flex items-center gap-1.5 rounded border border-border bg-secondary px-2.5 py-1 font-mono text-xs font-600 text-secondary-foreground transition-colors hover:bg-accent"
            >
              <Film className="h-3.5 w-3.5 text-primary" />
              Video Library
              {backendOnline && (
                <span className="rounded bg-background/70 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-muted-foreground">
                  {jobs.filter((j) => j.status === "COMPLETED").length}
                </span>
              )}
            </button>

            {backendOnline && activeJobId && (
              <button
                onClick={() => reanalyzeCurrent(true)}
                disabled={analyzing}
                title="Re-run full AI analysis on this video"
                className="flex items-center gap-1.5 rounded border border-border bg-secondary px-2.5 py-1 font-mono text-xs font-600 text-secondary-foreground transition-colors hover:bg-accent disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${analyzing ? "animate-spin" : ""}`} />
                Reanalyze
              </button>
            )}

            <VideoLibraryDialog
              open={libraryOpen}
              onOpenChange={setLibraryOpen}
              jobs={jobs}
              activeJobId={activeJobId}
              backendOnline={backendOnline}
              onSelectJob={async (jobId) => {
                await selectJob(jobId);
                const chosen = jobs.find((j) => j.id === jobId);
                toast.success(
                  chosen ? `Loaded ${chosen.filename}` : "Loaded analyzed video",
                );
              }}
              onDeleteJob={async (jobId) => {
                const target = jobs.find((j) => j.id === jobId);
                try {
                  await deleteJob(jobId);
                  toast.success(
                    target ? `Deleted ${target.filename} (#${jobId.slice(0, 6)})` : "Deleted analyzed result",
                  );
                } catch (err) {
                  toast.error(err instanceof Error ? err.message : "Delete failed");
                }
              }}
            />

            <div className="hidden items-center gap-1.5 font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground xl:flex">
              <Cpu className="h-3.5 w-3.5" />
              VideoMAE-S · YOLOv8 · ByteTrack
            </div>
          </div>
        </div>

        {/* Video + alert rail */}
        <div className="grid gap-2.5 lg:grid-cols-[1fr_360px]">
          <VideoFeed
            ref={videoRef}
            currentTime={currentTime}
            duration={duration}
            playing={playing}
            muted={muted}
            activeSeverity={activeSeverity}
            activeLabel={activeLabel}
            occupancy={occupancy}
            onTogglePlay={togglePlay}
            onToggleMute={toggleMute}
            onSeek={seek}
            onRestart={restart}
          />
          <AlertRail fired={fired} onSeek={seek} />
        </div>

        {/* KPI telemetry */}
        <KpiGrid />

        {/* Chart + incident log */}
        <div className="grid gap-2.5 lg:grid-cols-[1fr_420px]">
          <OccupancyChart currentTime={currentTime} onSeek={seek} />
          <IncidentLog currentTime={currentTime} onSeek={seek} />
        </div>

        {/* Heatmap */}
        <HeatmapPanel />

        {/* AI debrief */}
        <SessionDebrief />

        {/* Footer ticker */}
        <footer className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-border pt-4 pb-8 font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground/70">
          <span>
            DEZZEX · Operational safety analytics · No identity or emotion
            inference
          </span>
          <span>
            All detections AI-assisted · Pending human verification ·{" "}
            {data.feedId}
          </span>
        </footer>
      </main>

      {/* hidden video event bindings via effect */}
      <VideoBindings
        videoRef={videoRef}
        onTimeUpdate={handleTimeUpdate}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onLoaded={() => {
          const v = videoRef.current;
          if (v) {
            setDuration(v.duration || data.duration);
            v.muted = true;
          }
        }}
      />
      <SafetyChatbot onSeek={seek} />
    </div>
  );
}

function VideoBindings({
  videoRef,
  onTimeUpdate,
  onPlay,
  onPause,
  onLoaded,
}: {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  onTimeUpdate: () => void;
  onPlay: () => void;
  onPause: () => void;
  onLoaded: () => void;
}) {
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    v.addEventListener("timeupdate", onTimeUpdate);
    v.addEventListener("play", onPlay);
    v.addEventListener("pause", onPause);
    v.addEventListener("loadedmetadata", onLoaded);
    const isBeaconHost =
    typeof window !== "undefined" &&
    (window.location.hostname.toLowerCase() === "beacon.host" ||
      window.location.hostname.toLowerCase().endsWith(".beacon.host"));

  return () => {
      v.removeEventListener("timeupdate", onTimeUpdate);
      v.removeEventListener("play", onPlay);
      v.removeEventListener("pause", onPause);
      v.removeEventListener("loadedmetadata", onLoaded);
    };
  }, [videoRef, onTimeUpdate, onPlay, onPause, onLoaded]);
  return null;
}
