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
  const data = monitor.occupancy;
  const dur = monitor.duration;

  return (
    <Panel
      title="Occupancy · People in Frame"
      right={
        <span className="font-mono text-[11px] text-muted-foreground">
          peak {monitor.kpi.peakOccupancy} · avg {monitor.kpi.avgOccupancy}
        </span>
      }
    >
      <div className="h-[240px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart
            data={data}
            margin={{ top: 8, right: 8, bottom: 4, left: -18 }}
            onClick={(e: any) => {
              if (e && typeof e.activeLabel === "number") onSeek(e.activeLabel);
            }}
          >
            <defs>
              <linearGradient id="occFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#35d6e0" stopOpacity={0.45} />
                <stop offset="100%" stopColor="#35d6e0" stopOpacity={0.03} />
              </linearGradient>
            </defs>

            {/* incident bands */}
            {monitor.incidentWindows.map((w, i) => (
              <ReferenceArea
                key={i}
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
              domain={[0, 48]}
              tick={{ fontSize: 10, fontFamily: "JetBrains Mono", fill: "#8a94a6" }}
              stroke="#3a4152"
              width={40}
            />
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
              formatter={(v) => [`${v} people`, "occupancy"]}
            />
            <Area
              type="monotone"
              dataKey="count"
              stroke="#35d6e0"
              strokeWidth={1.75}
              fill="url(#occFill)"
              isAnimationActive={false}
            />
            <ReferenceLine
              x={currentTime}
              stroke="#e6ebf2"
              strokeWidth={1.25}
              strokeDasharray="3 2"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[10px] text-muted-foreground">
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
