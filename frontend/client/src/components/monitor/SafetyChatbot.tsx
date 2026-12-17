import { useState, useRef, useEffect } from "react";
import { useMonitor, type MonitorData } from "@/contexts/MonitorContext";
import { fmtClock, sevStyle } from "@/lib/monitor";
import { Bot, Loader2, MessageSquare, Play, Send, X } from "lucide-react";

interface TimestampJump {
  t: number;
  label: string;
  jobId?: string | null;
  feedId?: string;
  severity?: string;
}

interface ChatItem {
  role: "user" | "assistant";
  content: string;
  timestamps?: TimestampJump[];
}

const QUICK_PROMPTS = [
  "When are students fighting?",
  "Any bullying incidents?",
  "When was it most crowded?",
  "Summarize all incidents",
];

function shortTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function cleanSentence(description: string, headline: string): string {
  const raw = (description || headline || "something unusual happened").trim();
  let first = raw.split(";")[0].split(".")[0].trim();
  const low = first.toLowerCase();
  for (const noise of [
    "requires human verification",
    "requires immediate human verification",
    "human verification is required",
    "staff should verify",
    "verify from the full footage",
  ]) {
    const idx = low.indexOf(noise);
    if (idx !== -1) {
      first = first.slice(0, idx).replace(/[\s,;-]+$/, "");
      break;
    }
  }
  if (!first) first = (headline || "something unusual happened").trim().replace(/\.+$/, "");
  return first.length > 1 ? first[0].toLowerCase() + first.slice(1) : first.toLowerCase();
}

const SEV_SCORE: Record<string, number> = { CRITICAL: 3, HIGH: 2, MEDIUM: 1, LOW: 0 };

function matchesQuestion(q: string, a: MonitorData["alerts"][number]): boolean {
  const cat = (a.category ?? "").toLowerCase();
  const hay = `${a.headline} ${a.description} ${cat}`.toLowerCase();
  if (q.includes("fight")) {
    return (
      cat === "fight" ||
      (a.severity === "CRITICAL" && cat !== "person_down") ||
      ["grappl", "shove", "altercation"].some((w) => hay.includes(w))
    );
  }
  if (q.includes("bully")) {
    return (
      cat === "bullying" ||
      ["bully", "crowd", "surround", "corner", "intimid", "push", "shove", "hold", "pin"].some((w) =>
        hay.includes(w),
      )
    );
  }
  if (["down", "fall", "hurt", "injur", "floor"].some((k) => q.includes(k))) {
    return cat === "person_down" || ["down", "floor", "fall", "kneel"].some((w) => hay.includes(w));
  }
  if (["crowd", "surge", "busy", "peak", "occupancy"].some((k) => q.includes(k))) {
    return cat.includes("surge") || cat.includes("crowd");
  }
  return true;
}

function pickRelevant<T extends { a: MonitorData["alerts"][number] }>(items: T[], limit: number, q: string): T[] {
  if (items.length <= limit) return items;
  if (q.includes("fight") || q.includes("bully")) {
    const ranked = [...items]
      .sort((x, y) => {
        const xExact =
          (q.includes("fight") && (x.a.category ?? "").toUpperCase() === "FIGHT") ||
          (q.includes("bully") && (x.a.category ?? "").toUpperCase() === "BULLYING")
            ? 1
            : 0;
        const yExact =
          (q.includes("fight") && (y.a.category ?? "").toUpperCase() === "FIGHT") ||
          (q.includes("bully") && (y.a.category ?? "").toUpperCase() === "BULLYING")
            ? 1
            : 0;
        if (yExact !== xExact) return yExact - xExact;
        const sevDiff =
          (SEV_SCORE[y.a.severity.toUpperCase()] ?? 1) - (SEV_SCORE[x.a.severity.toUpperCase()] ?? 1);
        if (sevDiff !== 0) return sevDiff;
        return y.a.t - x.a.t;
      })
      .slice(0, limit);
    return ranked.sort((x, y) => x.a.t - y.a.t);
  }
  let peakIdx = 1;
  for (let i = 2; i < items.length - 1; i++) {
    if (
      (SEV_SCORE[items[i].a.severity.toUpperCase()] ?? 1) >
      (SEV_SCORE[items[peakIdx].a.severity.toUpperCase()] ?? 1)
    ) {
      peakIdx = i;
    }
  }
  const idxs = Array.from(new Set([0, peakIdx, items.length - 1])).sort((a, b) => a - b);
  return idxs.slice(0, limit).map((i) => items[i]);
}

function directVerdictLead(
  items: Array<{ a: MonitorData["alerts"][number] }>,
  sceneType?: string,
): string {
  const cats = new Set(items.map((x) => (x.a.category ?? "").toUpperCase()));
  const where = sceneType ? ` in this ${sceneType}` : "";
  let what = "Students are having a tense confrontation";
  if (cats.has("FIGHT") && cats.has("BULLYING")) {
    what = "There's bullying that turns into a fight";
  } else if (cats.has("FIGHT") && cats.has("PERSON_DOWN")) {
    what = "There's a fight where a student ends up on the floor";
  } else if (cats.has("FIGHT")) {
    what = "There's a physical fight happening";
  } else if (cats.has("BULLYING") && cats.has("PERSON_DOWN")) {
    what = "There's bullying where a student ends up on the floor";
  } else if (cats.has("BULLYING")) {
    what = "There's bullying happening";
  } else if (cats.has("PERSON_DOWN")) {
    what = "A student drops onto the floor";
  } else if (cats.has("CROWD_SURGE")) {
    what = "There's heavy crowding";
  }
  return `${what}${where}.`;
}

function buildLocalChatAnswer(question: string, data: MonitorData): {
  answer: string;
  timestamps: TimestampJump[];
} {
  const q = question.toLowerCase();
  const askingCrowd = ["crowd", "surge", "busy", "peak", "occupancy"].some((k) => q.includes(k));
  const askingSpecific = ["fight", "bully", "down", "fall", "hurt", "injur"].some((k) => q.includes(k));

  const matched: Array<{ a: MonitorData["alerts"][number]; ts: TimestampJump }> = [];
  for (const a of data.alerts) {
    if (matchesQuestion(q, a)) {
      matched.push({
        a,
        ts: {
          t: a.t,
          label: `${fmtClock(a.t)} · ${a.category ?? a.severity}`,
          jobId: data.jobId ?? null,
          feedId: data.feedId,
          severity: a.severity,
        },
      });
    }
  }

  let peakNote = "";
  let peakTs: TimestampJump | null = null;
  if (askingCrowd && data.kpi.peakWindow?.max > 0) {
    const pw = data.kpi.peakWindow;
    peakTs = {
      t: pw.start,
      label: `${fmtClock(pw.start)} · PEAK (${pw.max})`,
      jobId: data.jobId ?? null,
      feedId: data.feedId,
      severity: "MEDIUM",
    };
    const place = data.sceneType ? `in the ${data.sceneType}` : "here";
    peakNote = `It got busiest ${place} between ${shortTime(pw.start)} and ${shortTime(pw.end)}, with up to ${pw.max} people in view.`;
  }

  if (askingCrowd && !askingSpecific && peakNote && peakTs) {
    return { answer: peakNote, timestamps: [peakTs] };
  }

  if (matched.length === 0 && !peakNote) {
    if (q.includes("fight")) return { answer: "No fighting showed up in this video.", timestamps: [] };
    if (q.includes("bully")) return { answer: "I didn't spot clear bullying in this video.", timestamps: [] };
    return { answer: "Nothing unusual showed up for that in this video.", timestamps: [] };
  }

  const chosen = pickRelevant(matched, askingSpecific ? 2 : 3, q);
  const timestamps = chosen.map((m) => m.ts);
  if (peakTs && askingCrowd) timestamps.push(peakTs);

  const sentences: string[] = [];
  if (!askingSpecific) {
    sentences.push(directVerdictLead(matched, data.sceneType));
  }
  if (chosen.length === 1) {
    const a1 = chosen[0].a;
    sentences.push(
      `${askingSpecific ? "Yes — around" : "Around"} ${shortTime(a1.t)}, ${cleanSentence(a1.description, a1.headline)}.`,
    );
  } else if (chosen.length === 2) {
    const [a1, a2] = [chosen[0].a, chosen[1].a];
    sentences.push(
      `${askingSpecific ? "Yes — around" : "Around"} ${shortTime(a1.t)}, ${cleanSentence(a1.description, a1.headline)}.`,
    );
    sentences.push(`Then around ${shortTime(a2.t)}, ${cleanSentence(a2.description, a2.headline)}.`);
  } else if (chosen.length >= 3) {
    const [a1, a2, a3] = [chosen[0].a, chosen[1].a, chosen[2].a];
    sentences.push(`First around ${shortTime(a1.t)}, ${cleanSentence(a1.description, a1.headline)}.`);
    sentences.push(
      `By ${shortTime(a2.t)}, ${cleanSentence(a2.description, a2.headline)}, and around ${shortTime(a3.t)}, ${cleanSentence(a3.description, a3.headline)}.`,
    );
  }

  if (peakNote && askingCrowd) sentences.push(peakNote);
  return { answer: sentences.join(" "), timestamps: timestamps.slice(0, 5) };
}

export function SafetyChatbot({ onSeek }: { onSeek: (t: number) => void }) {
  const { activeJobId, selectJob, data } = useMonitor();
  const [open, setOpen] = useState(false);
  const [scope, setScope] = useState<"current" | "all">("current");
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState<ChatItem[]>([]);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, open, loading]);

  const sendQuestion = async (text: string) => {
    const q = text.trim();
    if (!q || loading) return;

    const nextHistory = [...messages, { role: "user" as const, content: q }];
    setMessages(nextHistory);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          jobId: activeJobId,
          scope,
          history: nextHistory.slice(-6).map((m) => ({ role: m.role, content: m.content })),
        }),
      });
      const isJson =
        res.ok && (res.headers.get("content-type") || "").includes("application/json");
      if (!isJson) {
        const local = buildLocalChatAnswer(q, data);
        setMessages((prev) => [
          ...prev,
          { role: "assistant", content: local.answer, timestamps: local.timestamps },
        ]);
        return;
      }
      const body = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: body.answer || "No answer returned.",
          timestamps: body.timestamps || [],
        },
      ]);
    } catch {
      const local = buildLocalChatAnswer(q, data);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: local.answer, timestamps: local.timestamps },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleJump = async (ts: TimestampJump) => {
    if (ts.jobId && ts.jobId !== activeJobId) {
      await selectJob(ts.jobId);
      setTimeout(() => onSeek(ts.t), 180);
    } else {
      onSeek(ts.t);
    }
  };

  return (
    <>
      {/* Floating compact chatbox (keeps full dashboard visible) */}
      {open && (
        <div className="fixed bottom-20 right-5 z-50 flex h-[460px] w-[365px] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-lg border border-border bg-[oklch(0.17_0.012_250/96%)] shadow-2xl backdrop-blur-md">
          {/* Header */}
          <div className="flex items-center justify-between border-b border-border bg-card/80 px-3.5 py-2.5">
            <div className="flex items-center gap-2">
              <Bot className="h-4 w-4 text-primary" />
              <div>
                <div className="font-mono text-xs font-700 tracking-wide text-foreground">
                  AI Safety Assistant
                </div>
                <div className="font-mono text-[10px] text-muted-foreground">
                  {scope === "current" ? `Feed: ${data.feedId}` : "All Processed Streams"}
                </div>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              <div className="flex rounded border border-border bg-secondary p-0.5 font-mono text-[10px]">
                <button
                  onClick={() => setScope("current")}
                  className={`rounded px-1.5 py-0.5 transition-colors ${
                    scope === "current"
                      ? "bg-primary text-primary-foreground font-700"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  This Video
                </button>
                <button
                  onClick={() => setScope("all")}
                  className={`rounded px-1.5 py-0.5 transition-colors ${
                    scope === "all"
                      ? "bg-primary text-primary-foreground font-700"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  All
                </button>
              </div>
              <button
                onClick={() => setOpen(false)}
                aria-label="Close chat"
                className="rounded p-1 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          {/* Messages */}
          <div ref={scrollRef} className="flex-1 space-y-3 overflow-y-auto p-3 text-xs">
            {messages.length === 0 && (
              <div className="space-y-3 pt-2">
                <p className="leading-relaxed text-muted-foreground">
                  Ask about fights, bullying, crowd surges, or specific timestamps in your processed CCTV streams.
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {QUICK_PROMPTS.map((qp) => (
                    <button
                      key={qp}
                      onClick={() => sendQuestion(qp)}
                      className="rounded-md border border-border bg-secondary/70 px-2.5 py-1.5 text-left font-mono text-[11px] text-secondary-foreground transition-colors hover:border-primary/50 hover:bg-accent"
                    >
                      {qp}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m, idx) => (
              <div
                key={idx}
                className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}
              >
                <div
                  className={`max-w-[88%] whitespace-pre-wrap rounded-md px-3 py-2 leading-relaxed ${
                    m.role === "user"
                      ? "bg-primary text-primary-foreground"
                      : "border border-border bg-card text-foreground"
                  }`}
                >
                  {m.content}
                </div>

                {m.timestamps && m.timestamps.length > 0 && (
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {m.timestamps.map((ts, ti) => {
                      const s = sevStyle(ts.severity || "HIGH");
                      return (
                        <button
                          key={ti}
                          onClick={() => handleJump(ts)}
                          className={`flex items-center gap-1 rounded border ${s.border} ${s.bg} px-2 py-0.5 font-mono text-[10px] font-700 ${s.text} transition-transform hover:scale-[1.03]`}
                        >
                          <Play className="h-2.5 w-2.5 fill-current" />
                          {ts.label}
                          {scope === "all" && ts.feedId ? ` (${ts.feedId})` : ""}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            ))}

            {loading && (
              <div className="flex items-center gap-2 font-mono text-[11px] text-muted-foreground">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
                Searching processed incidents...
              </div>
            )}
          </div>

          {/* Input */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendQuestion(input);
            }}
            className="flex items-center gap-2 border-t border-border bg-card/80 p-2.5"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask e.g. When are students fighting?"
              className="flex-1 rounded border border-border bg-background px-2.5 py-1.5 text-xs text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none"
            />
            <button
              type="submit"
              disabled={!input.trim() || loading}
              aria-label="Send message"
              className="flex h-8 w-8 items-center justify-center rounded bg-primary text-primary-foreground transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              <Send className="h-3.5 w-3.5" />
            </button>
          </form>
        </div>
      )}

      {/* Floating toggle button */}
      <button
        onClick={() => setOpen((v) => !v)}
        aria-label={open ? "Close AI Safety Assistant" : "Open AI Safety Assistant"}
        className="fixed bottom-5 right-5 z-50 flex h-12 w-12 items-center justify-center rounded-full border border-primary/40 bg-primary text-primary-foreground shadow-lg transition-transform duration-150 hover:scale-105 active:scale-95"
      >
        {open ? <X className="h-5 w-5" /> : <MessageSquare className="h-5 w-5" />}
      </button>
    </>
  );
}

