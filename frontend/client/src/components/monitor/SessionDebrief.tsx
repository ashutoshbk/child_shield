// Dynamic session-level narrative: what happened, key findings, ops insights, safety flags, caveats.
import { useMonitor, type MonitorData } from "@/contexts/MonitorContext";
import { fmtClock } from "@/lib/monitor";
import { Panel } from "./Panel";
import {
  AlertTriangle,
  CircleCheck,
  FileText,
  Lightbulb,
} from "lucide-react";

const FIGHT_FINDING_RE =
  /\b(fight|brawl|scuffle|grappl\w*|punch\w*|hit\w*|kick\w*|shov\w*|push\w*|grab\w*|collar|headlock|strike|bully\w*|corner\w*|surround\w*|pin\w*|standoff|confront\w*|altercation|physical contact|person down|knocked|fallen|violence|no physical fight|no violent)\b/i;

const WALK_OCC_NOISE_RE =
  /\b(occupancy|averaged|average|peak window|transit|lingering|loiter\w*|congestion|flow across|person-seconds|surge|walking|walked|calmly)\b/i;

function selectFightFindings(data: MonitorData): string[] {
  const raw = data.insights?.key_findings ?? [];
  const kept = raw.filter((item) => {
    const text = item.trim();
    if (!text) return false;
    if (/^(overall |peak )?occupancy|^the peak was/i.test(text)) return false;
    const hasFight = FIGHT_FINDING_RE.test(text);
    const hasNoise = WALK_OCC_NOISE_RE.test(text);
    return hasFight && !hasNoise;
  });

  if (kept.length > 0) return kept;

  const fightAlerts = (data.alerts ?? []).filter(
    (a) => (a.category ?? "").toUpperCase() !== "CROWD_SURGE",
  );
  if (fightAlerts.length === 0) {
    return ["No physical fights or violent altercations were detected in this video."];
  }

  return fightAlerts.slice(0, 5).map((a) => {
    const desc = (a.description || "")
      .replace(/requires (?:immediate )?human verification\.?/gi, "")
      .trim()
      .replace(/[.;]+$/, "");
    const prefix = `${fmtClock(a.t)} (${a.severity}, ${a.zone}) — ${a.headline}`;
    return desc && desc.length <= 150 ? `${prefix}: ${desc}.` : `${prefix}.`;
  });
}

export function SessionDebrief() {
  const { data } = useMonitor();
  const ins = data.insights;
  const fightFindings = selectFightFindings(data);
  const engineLabel =
    data.vlmUsed === false
      ? "Local CV Engine · session telemetry"
      : `GPT-6 Luna · ${data.sceneType || "session reasoning"}`;
  const operationalInsights =
    ins.operational_insights && ins.operational_insights.length > 0
      ? ins.operational_insights
      : [
          `Focus supervision around ${fmtClock(data.kpi.peakWindow.start)}–${fmtClock(data.kpi.peakWindow.end)} (peak ${data.kpi.peakOccupancy} people).`,
        ];
  const safetyFlags =
    ins.safety_flags && ins.safety_flags.length > 0
      ? ins.safety_flags
      : ["No safety flags recorded for this video."];
  return (
    <div className="grid gap-2.5 lg:grid-cols-2">
      {/* Narrative */}
      <Panel
        title="AI Session Debrief"
        className="lg:col-span-2"
        right={
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            {engineLabel}
          </span>
        }
      >
        <div className="flex items-start gap-2.5">
          <FileText className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
          <div>
            <p className="text-[15px] font-600 leading-snug text-foreground">
              {ins.headline}
            </p>
            <p className="mt-2.5 text-sm leading-relaxed text-muted-foreground">
              {ins.what_happened}
            </p>
          </div>
        </div>
      </Panel>

      {/* Key findings */}
      <Panel title="Key Findings">
        <ul className="space-y-2.5">
          {fightFindings.map((f, i) => (
            <li key={i} className="flex gap-2.5 text-sm leading-snug text-muted-foreground">
              <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-primary" />
              {f}
            </li>
          ))}
        </ul>
      </Panel>

      {/* Operational insights */}
      <Panel title="Operational Insights">
        <ul className="space-y-2.5">
          {operationalInsights.map((f, i) => (
            <li key={i} className="flex gap-2.5 text-sm leading-snug text-muted-foreground">
              <Lightbulb className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[oklch(0.85_0.16_95)]" />
              {f}
            </li>
          ))}
        </ul>
      </Panel>

      {/* Safety flags */}
      <Panel
        title="Safety Flags"
        className="border-[oklch(0.78_0.17_65/35%)]"
      >
        <ul className="space-y-2.5">
          {safetyFlags.map((f, i) => (
            <li key={i} className="flex gap-2.5 text-sm leading-snug text-foreground/90">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[oklch(0.78_0.17_65)]" />
              {f}
            </li>
          ))}
        </ul>
      </Panel>

      {/* Data caveats */}
      <Panel title="Data Caveats">
        <div className="flex gap-2.5">
          <CircleCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[oklch(0.8_0.17_150)]" />
          <p className="text-sm leading-relaxed text-muted-foreground">
            {ins.data_caveats ||
              `Metrics from this ${data.duration.toFixed(1)}s clip (${data.width}x${data.height}) are computer-vision estimates requiring human verification.`}
          </p>
        </div>
      </Panel>
    </div>
  );
}
