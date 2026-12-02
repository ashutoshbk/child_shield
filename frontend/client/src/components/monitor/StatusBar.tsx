// Full-width SOC status bar: brand, feed id, live clock, occupancy, system status.
import { useMonitor } from "@/contexts/MonitorContext";
import { fmtWall } from "@/lib/monitor";

export function StatusBar({
  currentTime,
  occupancy,
  playing,
  activeSeverity,
}: {
  currentTime: number;
  occupancy: number;
  playing: boolean;
  activeSeverity: string | null;
}) {
  const { data } = useMonitor();
  const armed = activeSeverity !== null;
  return (
    <header className="sticky top-0 z-30 border-b border-border bg-[oklch(0.14_0.01_250/85%)] backdrop-blur-md">
      <div className="container flex h-14 items-center gap-4">
        <div className="flex items-center gap-3">
          <img
            src="/manus-storage/sentrycorr_logo_a6711b79.png"
            alt="SentryCorr"
            className="h-8 w-8"
          />
          <div className="leading-none">
            <div className="font-mono text-sm font-700 tracking-[0.12em] text-foreground">
              SENTRY<span className="text-primary">CORR</span>
            </div>
            <div className="mt-1 hidden font-mono text-[10px] uppercase tracking-[0.22em] text-muted-foreground sm:block">
              Corridor Safety Monitor
            </div>
          </div>
        </div>

        <div className="mx-2 hidden h-7 w-px bg-border md:block" />

        {/* Feed identity */}
        <div className="hidden items-center gap-2 md:flex">
          <span className="flex items-center gap-1.5 font-mono text-xs">
            <span
              className={`inline-block h-2 w-2 rounded-full bg-[oklch(0.63_0.24_25)] ${playing ? "animate-breathe" : "opacity-40"}`}
            />
            <span className="font-700 tracking-wider text-[oklch(0.72_0.2_25)]">
              {playing ? "REC" : "PAUSED"}
            </span>
          </span>
          <span className="rounded border border-border bg-secondary px-2 py-0.5 font-mono text-xs tracking-wider text-secondary-foreground">
            {data.feedId}
          </span>
        </div>

        <div className="flex-1" />

        {/* Live telemetry */}
        <div className="flex items-center gap-4 font-mono">
          <div className="hidden text-right sm:block">
            <div className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              Occupancy
            </div>
            <div className="text-sm font-700 text-primary tabular-nums">
              {occupancy}
              <span className="text-muted-foreground">/{data.kpi.peakOccupancy}</span>
            </div>
          </div>
          <div className="text-right">
            <div className="text-[10px] uppercase tracking-[0.18em] text-muted-foreground">
              Feed Time
            </div>
            <div className="text-sm font-700 tabular-nums text-foreground">
              {fmtWall(currentTime)}
            </div>
          </div>
          <div
            className={`flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs font-700 tracking-wider ${
              armed
                ? "border-[oklch(0.63_0.24_25/55%)] bg-[oklch(0.63_0.24_25/12%)] text-[oklch(0.72_0.2_25)]"
                : "border-[oklch(0.8_0.17_150/45%)] bg-[oklch(0.8_0.17_150/10%)] text-[oklch(0.8_0.17_150)]"
            }`}
          >
            <span
              className={`inline-block h-2 w-2 rounded-full ${armed ? "bg-[oklch(0.63_0.24_25)] animate-breathe" : "bg-[oklch(0.8_0.17_150)]"}`}
            />
            {armed ? "ALERT" : "NOMINAL"}
          </div>
        </div>
      </div>
    </header>
  );
}
