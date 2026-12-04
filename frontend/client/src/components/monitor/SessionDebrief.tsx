// GPT-6 Luna session-level narrative: what happened, key findings, ops insights, safety flags.
import { useMonitor } from "@/contexts/MonitorContext";
import { Panel } from "./Panel";
import {
  AlertTriangle,
  CircleCheck,
  FileText,
  Lightbulb,
} from "lucide-react";

export function SessionDebrief() {
  const { data } = useMonitor();
  const ins = data.insights;
  return (
    <div className="grid gap-2.5 lg:grid-cols-2">
      {/* Narrative */}
      <Panel
        title="AI Session Debrief"
        className="lg:col-span-2"
        right={
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            GPT-6 Luna · session reasoning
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
          {ins.key_findings.map((f, i) => (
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
          {ins.operational_insights.map((f, i) => (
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
          {ins.safety_flags.map((f, i) => (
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
            {ins.data_caveats}
          </p>
        </div>
      </Panel>
    </div>
  );
}
