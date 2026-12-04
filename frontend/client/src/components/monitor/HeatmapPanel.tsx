// Density heatmap panel — cumulative person-seconds hotspots over the session.
import { useMonitor } from "@/contexts/MonitorContext";
import { Panel } from "./Panel";

export function HeatmapPanel() {
  const { data } = useMonitor();
  return (
    <Panel
      title="Density Heatmap · Cumulative Dwell"
      right={
        <span className="font-mono text-[11px] text-muted-foreground">
          {data.kpi.uniquePeople} tracks
        </span>
      }
    >
      <div className="scanlines relative overflow-hidden rounded border border-border/60">
        <img
          key={data.heatmap}
          src={data.heatmap}
          alt="Density heatmap"
          className="w-full"
          loading="lazy"
        />
        <div className="pointer-events-none absolute left-2 top-2 rounded bg-black/55 px-2 py-1 font-mono text-[10px] tracking-wider text-white/80 backdrop-blur-sm">
          {data.feedId} · HEAT
        </div>
      </div>
      <p className="mt-2.5 text-xs leading-relaxed text-muted-foreground">
        Warmer regions mark where people accumulated longest across{" "}
        <span className="font-mono text-foreground">{data.sceneType}</span>.
      </p>
    </Panel>
  );
}
