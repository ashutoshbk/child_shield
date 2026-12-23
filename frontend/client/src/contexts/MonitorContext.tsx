import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { DATA } from "@/data";
import { toast } from "sonner";

export interface JobSummary {
  id: string;
  filename: string;
  feed_id: string;
  status: "QUEUED" | "RUNNING" | "COMPLETED" | "FAILED";
  progress: number;
  stage_label: string;
  error?: string | null;
  created_at: number;
  duration?: number;
  alertCount?: number;
  criticalCount?: number;
  sceneType?: string;
  previewThumb?: string;
  headline?: string;
}

export type NormBox = [number, number, number, number];

// [trackId, x1, y1, x2, y2, role (0=bystander, 1=involved)]
export type TrackedPersonBox = [number, number, number, number, number, number];

export interface FrameTrackSample {
  t: number;
  boxes: TrackedPersonBox[];
  focus?: NormBox;
}

export interface MonitorData {
  jobId?: string;
  video: string;
  heatmap: string;
  feedId: string;
  fps: number;
  duration: number;
  width: number;
  height: number;
  incidentWindows: {
    start: number;
    end: number;
    severity: string;
    label: string;
    roi?: NormBox;
  }[];
  alerts: {
    t: number;
    severity: string;
    category?: string;
    zone: string;
    headline: string;
    description: string;
    thumb: string;
    roi?: NormBox;
  }[];
  occupancy: { t: number; count: number }[];
  frameTracks?: FrameTrackSample[];
  actionTimeline?: { t: number[]; p: number[] };
  events: { t: number; type: string; zone: string; count: number | null; dwell: number | null }[];
  kpi: {
    avgOccupancy: number;
    peakOccupancy: number;
    minOccupancy: number;
    peakWindow: { start: number; end: number; avg: number; max: number };
    uniquePeople: number;
    transitTracks: number;
    lingeringTracks: number;
    incidentCount: number;
    flowIn?: number;
    flowOut?: number;
    dominantDirection?: string;
    congestionEvents?: number;
    loiterEvents?: number;
    clusterEvents?: number;
    surgeEvents?: number;
    zoneName?: string;
  };
  insights: {
    headline: string;
    what_happened: string;
    key_findings: string[];
    operational_insights: string[];
    safety_flags: string[];
    data_caveats: string;
  };
  sceneType: string;
  vlmUsed?: boolean;
}

interface MonitorContextValue {
  data: MonitorData;
  jobs: JobSummary[];
  activeJobId: string | null;
  backendOnline: boolean;
  analyzing: boolean;
  progress: number;
  stageLabel: string;
  selectJob: (jobId: string) => Promise<void>;
  deleteJob: (jobId: string) => Promise<void>;
  uploadVideo: (file: File, feedId?: string, useOpenAI?: boolean) => Promise<void>;
  reanalyzeCurrent: (useOpenAI?: boolean) => Promise<void>;
  refreshJobs: () => Promise<void>;
}

const MonitorContext = createContext<MonitorContextValue | null>(null);

export function MonitorProvider({ children }: { children: React.ReactNode }) {
  const [data, setData] = useState<MonitorData>(DATA as unknown as MonitorData);
  const [jobs, setJobs] = useState<JobSummary[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stageLabel, setStageLabel] = useState("");

  const selectJob = useCallback(async (jobId: string) => {
    let res = await fetch(`/api/results/${jobId}`);
    const isJson = (r: Response) =>
      r.ok && (r.headers.get("content-type") || "").includes("application/json");
    if (!isJson(res)) {
      res = await fetch(`/beacon-data/results/${jobId}.json`);
    }
    if (!isJson(res)) {
      throw new Error(`Failed to load job ${jobId}`);
    }
    const payload = (await res.json()) as MonitorData;
    if (payload.heatmap?.startsWith("/media/")) {
      const sep = payload.heatmap.includes("?") ? "&" : "?";
      payload.heatmap = `${payload.heatmap}${sep}t=${Date.now()}`;
    }
    setData(payload);
    setActiveJobId(jobId);
  }, []);

  const refreshJobs = useCallback(async () => {
    const isJson = (r: Response) =>
      r.ok && (r.headers.get("content-type") || "").includes("application/json");
    try {
      const res = await fetch("/api/jobs");
      if (isJson(res)) {
        const body = await res.json();
        const list = (body.jobs ?? []) as JobSummary[];
        setJobs(list);
        setBackendOnline(true);
        if (!activeJobId) {
          const firstDone = list.find((j) => j.status === "COMPLETED");
          if (firstDone) {
            await selectJob(firstDone.id);
          }
        }
        return;
      }
    } catch {
      /* fall through to static beacon snapshot */
    }

    setBackendOnline(false);
    try {
      const staticRes = await fetch("/beacon-data/jobs.json");
      if (isJson(staticRes)) {
        const body = await staticRes.json();
        const list = (body.jobs ?? []) as JobSummary[];
        setJobs(list);
        if (!activeJobId) {
          const firstDone = list.find((j) => j.status === "COMPLETED");
          if (firstDone) {
            await selectJob(firstDone.id);
          }
        }
      }
    } catch {
      /* keep default DATA */
    }
  }, [activeJobId, selectJob]);

  useEffect(() => {
    refreshJobs();
  }, [refreshJobs]);

  const _waitForJob = useCallback(
    async (jobId: string) => {
      const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${wsProto}//${window.location.host}/ws/jobs/${jobId}`);

      await new Promise<void>((resolve, reject) => {
        ws.onmessage = async (ev) => {
          const msg = JSON.parse(ev.data);
          setProgress(msg.progress ?? 0);
          setStageLabel(msg.stage_label || msg.stage || "Processing...");
          if (msg.status === "COMPLETED") {
            ws.close();
            await selectJob(jobId);
            await refreshJobs();
            toast.success("Analysis complete");
            resolve();
          } else if (msg.status === "FAILED") {
            ws.close();
            reject(new Error(msg.stage_label || "Analysis failed"));
          }
        };
        ws.onerror = () => {
          ws.close();
          reject(new Error("WebSocket connection error"));
        };
      });
    },
    [refreshJobs, selectJob],
  );

  const uploadVideo = useCallback(
    async (file: File, feedId = "CAM-01", useOpenAI = true) => {
      setAnalyzing(true);
      setProgress(2);
      setStageLabel("Uploading video...");
      try {
        const form = new FormData();
        form.append("file", file);
        form.append("feed_id", feedId);
        form.append("use_openai", String(useOpenAI));

        const res = await fetch("/api/analyze", { method: "POST", body: form });
        if (!res.ok) {
          throw new Error(`Upload failed (${res.status})`);
        }
        const { jobId, cached } = await res.json();
        if (cached) {
          await selectJob(jobId);
          await refreshJobs();
          toast.success("Loaded cached analysis for this video");
          return;
        }
        await _waitForJob(jobId);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Analysis failed";
        toast.error(msg);
      } finally {
        setAnalyzing(false);
      }
    },
    [_waitForJob, refreshJobs, selectJob],
  );

  const reanalyzeCurrent = useCallback(
    async (useOpenAI = true) => {
      if (!activeJobId) return;
      setAnalyzing(true);
      setProgress(2);
      setStageLabel("Starting fresh reanalysis...");
      try {
        const form = new FormData();
        form.append("use_openai", String(useOpenAI));
        const res = await fetch(`/api/jobs/${activeJobId}/reanalyze`, {
          method: "POST",
          body: form,
        });
        if (!res.ok) {
          throw new Error(`Reanalyze failed (${res.status})`);
        }
        const { jobId } = await res.json();
        await _waitForJob(jobId);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Reanalysis failed";
        toast.error(msg);
      } finally {
        setAnalyzing(false);
      }
    },
    [_waitForJob, activeJobId],
  );

  const deleteJob = useCallback(
    async (jobId: string) => {
      const res = await fetch(`/api/jobs/${jobId}`, { method: "DELETE" });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Delete failed (${res.status})`);
      }

      const remaining = jobs.filter((j) => j.id !== jobId);
      setJobs(remaining);

      if (activeJobId === jobId) {
        const nextDone = remaining.find((j) => j.status === "COMPLETED");
        if (nextDone) {
          await selectJob(nextDone.id);
        } else {
          setActiveJobId(null);
          setData(DATA as unknown as MonitorData);
        }
      }
      await refreshJobs();
    },
    [activeJobId, jobs, refreshJobs, selectJob],
  );

  return (
    <MonitorContext.Provider
      value={{
        data,
        jobs,
        activeJobId,
        backendOnline,
        analyzing,
        progress,
        stageLabel,
        selectJob,
        deleteJob,
        uploadVideo,
        reanalyzeCurrent,
        refreshJobs,
      }}
    >
      {children}
    </MonitorContext.Provider>
  );
}

export function useMonitor() {
  const ctx = useContext(MonitorContext);
  if (!ctx) throw new Error("useMonitor must be used inside MonitorProvider");
  return ctx;
}
