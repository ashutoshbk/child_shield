// Telemetry KPI tiles. Numbers count up on mount, staggered.
import { useMonitor } from "@/contexts/MonitorContext";
import { useEffect, useRef, useState } from "react";
import {
  ActivitySquare,
  ArrowDownUp,
  Layers,
  ShieldAlert,
  Timer,
  Users,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";

function useCountUp(target: number, run: boolean, ms = 700) {
  const [v, setV] = useState(0);
  const raf = useRef<number | null>(null);
  useEffect(() => {
    if (!run) return;
    const start = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / ms);
      const eased = 1 - Math.pow(1 - p, 3);
      setV(Math.round(target * eased));
      if (p < 1) raf.current = requestAnimationFrame(tick);
    };
    raf.current = requestAnimationFrame(tick);
    return () => {
      if (raf.current) cancelAnimationFrame(raf.current);
    };
  }, [target, run, ms]);
  return v;
}

interface Tile {
  key: string;
  label: string;
  value: number;
  suffix?: string;
  sub: string;
  icon: LucideIcon;
  accent: string;
}

export function KpiGrid() {
  const { data } = useMonitor();
  const k = data.kpi;
  const critCount = data.alerts.filter((a) => a.severity === "CRITICAL").length;
  const highCount = data.alerts.filter((a) => a.severity === "HIGH").length;
  const medCount = data.alerts.filter((a) => a.severity === "MEDIUM").length;
  const hasFlow = k.flowIn !== undefined && k.flowOut !== undefined;
  const tiles: Tile[] = [
    {
      key: "peak",
      label: "Peak Occupancy",
      value: k.peakOccupancy,
      sub: `at ${k.peakWindow.start.toFixed(0)}–${k.peakWindow.end.toFixed(0)}s`,
      icon: Users,
      accent: "text-[oklch(0.78_0.17_65)]",
    },
    {
      key: "avg",
      label: "Avg Occupancy",
      value: k.avgOccupancy,
      sub: `min ${k.minOccupancy} · scene load`,
      icon: ActivitySquare,
      accent: "text-primary",
    },
    {
      key: "flow",
      label: hasFlow ? "Line Crossings" : "Unique Tracks",
      value: hasFlow ? (k.flowIn! + k.flowOut!) : k.uniquePeople,
      sub: hasFlow
        ? `${k.flowIn} in · ${k.flowOut} out (${k.dominantDirection ?? ""})`
        : `${k.transitTracks} transit · ${k.lingeringTracks} lingering`,
      icon: ArrowDownUp,
      accent: "text-primary",
    },
    {
      key: "cong",
      label: k.congestionEvents !== undefined ? "Congestion Events" : "Cluster Events",
      value: k.congestionEvents ?? k.clusterEvents ?? 0,
      sub: k.zoneName ? `zone ${k.zoneName}` : "proximity clusters",
      icon: Layers,
      accent: "text-[oklch(0.85_0.16_95)]",
    },
    {
      key: "loiter",
      label: k.loiterEvents !== undefined ? "Loitering Flags" : "Occupancy Surges",
      value: k.loiterEvents ?? k.surgeEvents ?? 0,
      sub: `${k.lingeringTracks} lingering tracks`,
      icon: Timer,
      accent: "text-[oklch(0.85_0.16_95)]",
    },
    {
      key: "inc",
      label: "Incident Alerts",
      value: k.incidentCount,
      sub: `${critCount} critical · ${highCount} high · ${medCount} medium`,
      icon: ShieldAlert,
      accent: "text-[oklch(0.72_0.2_25)]",
    },
  ];

  return (
    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
      {tiles.map((t, i) => (
        <KpiTile key={t.key} tile={t} delay={i * 40} />
      ))}
    </div>
  );
}

function KpiTile({ tile, delay }: { tile: Tile; delay: number }) {
  const [run, setRun] = useState(false);
  useEffect(() => {
    const id = setTimeout(() => setRun(true), delay);
    return () => clearTimeout(id);
  }, [delay]);
  const v = useCountUp(tile.value, run);
  const Icon = tile.icon;
  return (
    <div className="rounded-md border border-border bg-card/70 p-3 shadow-[0_8px_24px_-18px_oklch(0_0_0/80%)]">
      <div className="flex items-center justify-between">
        <span className="font-mono text-[9.5px] uppercase leading-tight tracking-[0.14em] text-muted-foreground">
          {tile.label}
        </span>
        <Icon className={`h-3.5 w-3.5 ${tile.accent}`} />
      </div>
      <div className={`mt-2 font-mono text-3xl font-800 tabular-nums ${tile.accent}`}>
        {v}
        {tile.suffix}
      </div>
      <div className="mt-1 font-mono text-[10px] leading-tight text-muted-foreground/80">
        {tile.sub}
      </div>
    </div>
  );
}
