// Live incident alert rail: cards appear as the playhead crosses each alert timestamp.
import type { AlertT } from "@/data";
import { fmtClock, sevStyle } from "@/lib/monitor";
import { Panel } from "./Panel";
import { ShieldAlert, ShieldCheck } from "lucide-react";

export interface FiredAlert extends AlertT {
  firedAtIndex: number;
  category?: string;
}

export function AlertRail({
  fired,
  onSeek,
}: {
  fired: FiredAlert[];
  onSeek: (t: number) => void;
}) {
  const count = fired.length;
  return (
    <Panel
      title="Live Incident Feed"
      right={
        <span className="flex items-center gap-1.5 font-mono text-[11px] text-muted-foreground">
          <ShieldAlert className="h-3.5 w-3.5" />
          {count} logged
        </span>
      }
      bodyClassName="p-3"
      className="flex h-full flex-col"
    >
      <div className="flex max-h-[520px] min-h-[220px] flex-col gap-2.5 overflow-y-auto pr-0.5">
        {count === 0 && (
          <div className="flex flex-1 flex-col items-center justify-center gap-2 py-10 text-center">
            <ShieldCheck className="h-8 w-8 text-[oklch(0.8_0.17_150)]" />
            <p className="font-mono text-xs uppercase tracking-[0.18em] text-muted-foreground">
              No incidents yet
            </p>
            <p className="max-w-[220px] text-xs text-muted-foreground/80">
              Alerts appear here in real time as the feed plays. Press play to
              begin the review.
            </p>
          </div>
        )}

        {fired
          .slice()
          .reverse()
          .map((a) => {
            const s = sevStyle(a.severity);
            const isCrit = a.severity === "CRITICAL";
            return (
              <button
                key={a.firedAtIndex}
                onClick={() => onSeek(a.t)}
                className={`animate-alertin ${isCrit ? "animate-critpulse" : ""} group w-full rounded-md border ${s.border} ${s.bg} p-2.5 text-left transition-transform duration-150 hover:-translate-y-px`}
              >
                <div className="flex items-start gap-2.5">
                  <div className="relative h-14 w-24 shrink-0 overflow-hidden rounded border border-border/60">
                    <img
                      src={a.thumb}
                      alt={a.headline}
                      loading="lazy"
                      className="h-full w-full object-cover"
                    />
                    <span className="absolute bottom-0 right-0 rounded-tl bg-black/70 px-1 font-mono text-[9px] tabular-nums text-white/80">
                      {fmtClock(a.t)}
                    </span>
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className={`inline-block h-2 w-2 rounded-full ${s.dot}`} />
                      <span className={`font-mono text-[10px] font-700 tracking-wider ${s.text}`}>
                        {s.label}
                      </span>
                      {a.category && (
                        <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[9px] font-700 tracking-wider text-foreground">
                          {a.category.replace("_", " ")}
                        </span>
                      )}
                      <span className="ml-auto font-mono text-[10px] text-muted-foreground">
                        {a.zone}
                      </span>
                    </div>
                    <p className="mt-1 line-clamp-1 text-[13px] font-600 leading-snug text-foreground">
                      {a.headline}
                    </p>
                    {a.description && (
                      <p className="mt-0.5 line-clamp-2 text-[11.5px] leading-snug text-muted-foreground">
                        {a.description}
                      </p>
                    )}
                    <p className="mt-1 font-mono text-[10px] uppercase tracking-wider text-muted-foreground/70">
                      AI-flagged · pending human review
                    </p>
                  </div>
                </div>
              </button>
            );
          })}
      </div>
    </Panel>
  );
}
