// Occupancy-over-time area chart with incident markers + live playhead reference line.
import { useMonitor } from "@/contexts/MonitorContext";
import { fmtClock, sevStyle } from "@/lib/monitor";
import { Panel } from "./Panel";
import {
  Area,
  AreaChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export function OccupancyChart({
  currentTime,
  onSeek,
}: {
  currentTime: number;
  onSeek: (t: number) => void;
}) {
  const { data: monitor } = useMonitor();
  const dur = monitor.duration;
  const tl = monitor.actionTimeline;
  const hasAction = Boolean(tl?.t?.length && tl?.p?.length);

  const chartData = monitor.occupancy.map((pt) => {
    if (!hasAction || !tl) return pt;
    let bestP = 0;
    for (let i = 0; i < tl.t.length; i++) {
      if (Math.abs(tl.t[i] - pt.t) <= 0.75) {
        bestP = Math.max(bestP, tl.p[i] ?? 0);
      }
    }
    return { ...pt, actionPct: Math.round(bestP * 100) };
  });

  const occMax = Math.max(8, Math.ceil((monitor.kpi.peakOccupancy || 1) * 1.25));

  return (
    <Panel
      title="Occupancy · Action Intensity"
      right={
        <span className="font-mono text-[11px] text-muted-foreground">
          peak {monitor.kpi.peakOccupancy} · avg {monitor.kpi.avgOccupancy}
        </span>
      }
    >
      <div className="h-[240px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart
            data={chartData}
            margin={{ top: 8, right: hasAction ? 2 : 8, bottom: 4, left: -18 }}
            onClick={(e: any) => {
              if (e && typeof e.activeLabel === "number") onSeek(e.activeLabel);
            }}
          >
            <defs>
              <linearGradient id="occFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#35d6e0" stopOpacity={0.45} />
                <stop offset="100%" stopColor="#35d6e0" stopOpacity={0.03} />
              </linearGradient>
              <linearGradient id="actFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#ff6b4a" stopOpacity={0.32} />
                <stop offset="100%" stopColor="#ff6b4a" stopOpacity={0.02} />
              </linearGradient>
            </defs>

            {/* incident bands */}
            {monitor.incidentWindows.map((w, i) => (
              <ReferenceArea
                key={i}
                yAxisId="occ"
                x1={w.start}
                x2={w.end}
                fill={sevStyle(w.severity).hex}
                fillOpacity={0.12}
                stroke={sevStyle(w.severity).hex}
                strokeOpacity={0.35}
                strokeDasharray="2 2"
              />
            ))}

            <XAxis
              dataKey="t"
              type="number"
              domain={[0, dur]}
              tickFormatter={(v) => fmtClock(v)}
              tick={{ fontSize: 10, fontFamily: "JetBrains Mono", fill: "#8a94a6" }}
              stroke="#3a4152"
              tickCount={8}
            />
            <YAxis
              yAxisId="occ"
              domain={[0, occMax]}
              tick={{ fontSize: 10, fontFamily: "JetBrains Mono", fill: "#8a94a6" }}
              stroke="#3a4152"
              width={40}
            />
            {hasAction && (
              <YAxis
                yAxisId="action"
                orientation="right"
                domain={[0, 100]}
                tickFormatter={(v) => `${v}%`}
                tick={{ fontSize: 10, fontFamily: "JetBrains Mono", fill: "#ff8c6b" }}
                stroke="#3a4152"
                width={38}
              />
            )}
            <Tooltip
              contentStyle={{
                background: "oklch(0.18 0.011 250)",
                border: "1px solid oklch(0.34 0.012 250)",
                borderRadius: 6,
                fontFamily: "JetBrains Mono",
                fontSize: 11,
                color: "#e6ebf2",
              }}
              labelFormatter={(v) => `T ${fmtClock(v as number)}`}
              formatter={(v, name) =>
                name === "actionPct" ? [`${v}%`, "action risk"] : [`${v} people`, "occupancy"]
              }
            />
            <Area
              yAxisId="occ"
              type="monotone"
              dataKey="count"
              stroke="#35d6e0"
              strokeWidth={1.75}
              fill="url(#occFill)"
              isAnimationActive={false}
            />
            {hasAction && (
              <Area
                yAxisId="action"
                type="monotone"
                dataKey="actionPct"
                stroke="#ff6b4a"
                strokeWidth={1.5}
                strokeDasharray="4 2"
                fill="url(#actFill)"
                isAnimationActive={false}
              />
            )}
            <ReferenceLine
              yAxisId="occ"
              x={currentTime}
              stroke="#e6ebf2"
              strokeWidth={1.25}
              strokeDasharray="3 2"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[10px] text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-2 w-2 rounded-sm bg-[#35d6e0]" />
          OCCUPANCY
        </span>
        {hasAction && (
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-sm bg-[#ff6b4a]" />
            ACTION RISK %
          </span>
        )}
        {["CRITICAL", "HIGH", "MEDIUM"].map((s) => (
          <span key={s} className="flex items-center gap-1.5">
            <span
              className="inline-block h-2 w-2 rounded-sm"
              style={{ background: sevStyle(s).hex }}
            />
            {s}
          </span>
        ))}
        <span className="ml-auto opacity-70">click chart to seek feed</span>
      </div>
    </Panel>
  );
}
