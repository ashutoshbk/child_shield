// Incident log: detected incident windows + non-overlapping spatial events with Time / Severity toggle.
import { useState } from "react";
import { useMonitor } from "@/contexts/MonitorContext";
import { fmtClock, SEV_ORDER, sevStyle } from "@/lib/monitor";
import { Panel } from "./Panel";
import { ChevronRight } from "lucide-react";

export function IncidentLog({
  currentTime,
  onSeek,
}: {
  currentTime: number;
  onSeek: (t: number) => void;
}) {
  const { data } = useMonitor();
  const [sortBy, setSortBy] = useState<"time" | "severity">("time");

  // Pair each incident window with its VLM alert (by index)
  const windowRows = data.incidentWindows.map((w, i) => ({
    start: w.start,
    end: w.end,
    severity: w.severity,
    label: w.label,
    alert: data.alerts[i] ?? {
      t: w.start,
      zone: "Primary view",
      headline: w.label,
      description: "",
      category: undefined,
    },
  }));

  // Also include non-overlapping spatial surge/cluster events so operational logs stay complete
  const spatialRows = (data.events ?? [])
    .filter(
      (ev) =>
        (ev.type === "CROWD_SURGE" || ev.type === "CLUSTER_PROXIMITY") &&
        !windowRows.some((w) => ev.t >= w.start - 1.5 && ev.t <= w.end + 1.5),
    )
    .map((ev) => {
      const dur = ev.dwell ?? 2.0;
      const isSurge = ev.type === "CROWD_SURGE";
      const desc = isSurge
        ? `Occupancy surged to ${ev.count ?? "elevated"} people in ${ev.zone}.`
        : `Tight person-proximity cluster lasted ${dur.toFixed(1)}s in ${ev.zone}.`;
      return {
        start: ev.t,
        end: ev.t + dur,
        severity: isSurge ? "MEDIUM" : "LOW",
        label: isSurge ? "CROWD SURGE" : "PROXIMITY CLUSTER",
        alert: {
          t: ev.t,
          zone: ev.zone,
          headline: isSurge ? "Crowd Surge" : "Proximity Cluster",
          description: desc,
          category: ev.type,
        },
      };
    });

  const rows = [...windowRows, ...spatialRows].sort((a, b) =>
    sortBy === "severity"
      ? (SEV_ORDER[a.severity] ?? 0) - (SEV_ORDER[b.severity] ?? 0) || a.start - b.start
      : a.start - b.start,
  );

  return (
    <Panel
      title="Incident Log"
      right={
        <div className="flex items-center gap-2">
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            {rows.length} alerts
          </span>
          <div className="flex rounded border border-border bg-background/60 p-0.5 font-mono text-[9px] uppercase tracking-wider">
            <button
              type="button"
              onClick={() => setSortBy("time")}
              className={`rounded-xs px-1.5 py-0.5 transition-colors ${
                sortBy === "time"
                  ? "bg-primary text-primary-foreground font-700"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              Time
            </button>
            <button
              type="button"
              onClick={() => setSortBy("severity")}
              className={`rounded-xs px-1.5 py-0.5 transition-colors ${
                sortBy === "severity"
                  ? "bg-primary text-primary-foreground font-700"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              Severity
            </button>
          </div>
        </div>
      }
      bodyClassName="p-0"
    >
      <ul className="divide-y divide-border/70">
        {rows.map((r, i) => {
          const s = sevStyle(r.severity);
          const active = currentTime >= r.start && currentTime <= r.end;
          return (
            <li key={i}>
              <button
                onClick={() => onSeek(r.alert.t)}
                className={`group flex w-full items-start gap-3 px-4 py-3 text-left transition-colors duration-150 hover:bg-accent/50 ${active ? "bg-accent/40" : ""}`}
              >
                <div className="flex w-16 shrink-0 flex-col items-start pt-0.5">
                  <span className="font-mono text-sm font-700 tabular-nums text-foreground">
                    {fmtClock(r.start)}
                  </span>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    +{Math.round(r.end - r.start)}s
                  </span>
                </div>
                <span className={`mt-1 inline-block h-2.5 w-2.5 shrink-0 rounded-full ${s.dot} ${active ? "animate-breathe" : ""}`} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className={`font-mono text-[10px] font-700 tracking-wider ${s.text}`}>
                      {s.label}
                    </span>
                    {r.alert.category && (
                      <span className="rounded bg-secondary px-1.5 py-0.5 font-mono text-[9px] font-700 tracking-wider text-secondary-foreground">
                        {r.alert.category.replace("_", " ")}
                      </span>
                    )}
                    <span className="font-mono text-[13px] font-600 text-foreground">
                      {r.label}
                    </span>
                  </div>
                  <p className="mt-1 line-clamp-2 text-xs leading-snug text-muted-foreground">
                    {r.alert.description}
                  </p>
                </div>
                <ChevronRight className="mt-1 h-4 w-4 shrink-0 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100" />
              </button>
            </li>
          );
        })}
      </ul>
    </Panel>
  );
}
