// Incident log: the 4 detected incident windows as an operational review list.
import { useMonitor } from "@/contexts/MonitorContext";
import { fmtClock, sevStyle } from "@/lib/monitor";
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
  // pair each window with its alert (by index)
  const rows = data.incidentWindows.map((w, i) => ({
    ...w,
    alert: data.alerts[i] ?? { t: w.start, zone: "Primary view", headline: w.label, description: "", category: undefined },
  }));

  return (
    <Panel title="Incident Log" bodyClassName="p-0">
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
