// SOC Terminal helpers: severity semantics + time formatting.
import type { Severity } from "@/data";

export const SEV_ORDER: Record<string, number> = {
  CRITICAL: 3,
  HIGH: 2,
  MEDIUM: 1,
  LOW: 0,
};

export interface SevStyle {
  label: string;
  text: string; // tailwind text color
  bg: string; // translucent bg
  border: string;
  ring: string;
  dot: string; // solid bg for dot/marker
  hex: string; // for charts / inline styles
}

export const SEV: Record<string, SevStyle> = {
  CRITICAL: {
    label: "CRITICAL",
    text: "text-[oklch(0.72_0.2_25)]",
    bg: "bg-[oklch(0.63_0.24_25/12%)]",
    border: "border-[oklch(0.63_0.24_25/55%)]",
    ring: "ring-[oklch(0.63_0.24_25)]",
    dot: "bg-[oklch(0.63_0.24_25)]",
    hex: "#e5484d",
  },
  HIGH: {
    label: "HIGH",
    text: "text-[oklch(0.82_0.16_65)]",
    bg: "bg-[oklch(0.78_0.17_65/12%)]",
    border: "border-[oklch(0.78_0.17_65/50%)]",
    ring: "ring-[oklch(0.78_0.17_65)]",
    dot: "bg-[oklch(0.78_0.17_65)]",
    hex: "#f5a524",
  },
  MEDIUM: {
    label: "MEDIUM",
    text: "text-[oklch(0.88_0.16_95)]",
    bg: "bg-[oklch(0.85_0.16_95/12%)]",
    border: "border-[oklch(0.85_0.16_95/50%)]",
    ring: "ring-[oklch(0.85_0.16_95)]",
    dot: "bg-[oklch(0.85_0.16_95)]",
    hex: "#f2d000",
  },
  LOW: {
    label: "LOW",
    text: "text-[oklch(0.8_0.17_150)]",
    bg: "bg-[oklch(0.8_0.17_150/12%)]",
    border: "border-[oklch(0.8_0.17_150/45%)]",
    ring: "ring-[oklch(0.8_0.17_150)]",
    dot: "bg-[oklch(0.8_0.17_150)]",
    hex: "#46d38a",
  },
};

export function sevStyle(s: string): SevStyle {
  return SEV[s] ?? SEV.LOW;
}

export function fmtClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

// Wall-clock style timestamp for the SOC header (fake session start).
const SESSION_START = new Date();
SESSION_START.setHours(10, 42, 6, 0);
export function fmtWall(sec: number): string {
  const d = new Date(SESSION_START.getTime() + sec * 1000);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}
