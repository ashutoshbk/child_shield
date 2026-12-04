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

function buildLocalChatAnswer(question: string, data: MonitorData): {
  answer: string;
  timestamps: TimestampJump[];
} {
  const q = question.toLowerCase();
  const timestamps: TimestampJump[] = [];
  const lines: string[] = [];

  for (const a of data.alerts) {
    const cat = (a.category ?? "").toLowerCase();
    const hay = `${a.headline} ${a.description} ${cat}`.toLowerCase();
    const match =
      (q.includes("fight") && (hay.includes("fight") || hay.includes("grappl") || a.severity === "CRITICAL")) ||
      (q.includes("bully") && (hay.includes("bully") || hay.includes("surround") || hay.includes("corner") || hay.includes("push"))) ||
      ((q.includes("crowd") || q.includes("surge")) && (hay.includes("crowd") || hay.includes("surge"))) ||
      (!["fight", "bully", "crowd", "surge", "peak"].some((k) => q.includes(k)));
    if (match) {
      timestamps.push({
        t: a.t,
        label: `${fmtClock(a.t)} · ${a.category ?? a.severity}`,
        jobId: data.jobId ?? null,
        feedId: data.feedId,
        severity: a.severity,
      });
      lines.push(`• [${fmtClock(a.t)}] (${a.severity}): ${a.headline} — ${a.description}`);
    }
  }

  if (q.includes("crowd") || q.includes("peak") || q.includes("occupancy")) {
    const pw = data.kpi.peakWindow;
    timestamps.push({
      t: pw.start,
      label: `${fmtClock(pw.start)} · PEAK (${pw.max})`,
      jobId: data.jobId ?? null,
      feedId: data.feedId,
      severity: "MEDIUM",
    });
    lines.push(
      `• Peak occupancy reached ${pw.max} people between ${fmtClock(pw.start)} and ${fmtClock(pw.end)} (avg ${pw.avg}).`,
    );
  }

  if (lines.length === 0) {
    return {
      answer: data.insights.headline || "No matching incidents were found in this clip.",
      timestamps: [],
    };
  }
  return {
    answer: `From ${data.feedId} analysis:\n${lines.slice(0, 6).join("\n")}`,
    timestamps: timestamps.slice(0, 6),
  };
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

