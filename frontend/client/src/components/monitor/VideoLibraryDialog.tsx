import { useMemo, useState } from "react";
import type { JobSummary } from "@/contexts/MonitorContext";
import { fmtClock } from "@/lib/monitor";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { CheckCircle2, Film, Search, ShieldAlert, Trash2 } from "lucide-react";

interface VideoLibraryDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  jobs: JobSummary[];
  activeJobId: string | null;
  backendOnline: boolean;
  onSelectJob: (jobId: string) => Promise<void>;
  onDeleteJob: (jobId: string) => Promise<void>;
}

function isBeaconDeleteDisabled(): boolean {
  if (import.meta.env.VITE_DISABLE_DELETE === "true") return true;
  if (typeof window === "undefined") return false;
  const host = window.location.hostname.toLowerCase();
  return host === "beacon.host" || host.endsWith(".beacon.host");
}

export function VideoLibraryDialog({
  open,
  onOpenChange,
  jobs,
  activeJobId,
  backendOnline,
  onSelectJob,
  onDeleteJob,
}: VideoLibraryDialogProps) {
  const [query, setQuery] = useState("");
  const [loadingId, setLoadingId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const deleteDisabled = isBeaconDeleteDisabled();

  const completedJobs = useMemo(
    () => jobs.filter((j) => j.status === "COMPLETED"),
    [jobs],
  );

  const filteredJobs = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return completedJobs;
    return completedJobs.filter((j) =>
      [j.filename, j.feed_id, j.id, j.sceneType ?? "", j.headline ?? ""]
        .join(" ")
        .toLowerCase()
        .includes(q),
    );
  }, [completedJobs, query]);

  const handlePick = async (jobId: string) => {
    if (loadingId !== null || deletingId !== null) return;
    setLoadingId(jobId);
    try {
      await onSelectJob(jobId);
      setConfirmDeleteId(null);
      onOpenChange(false);
    } finally {
      setLoadingId(null);
    }
  };

  const handleDelete = async (jobId: string) => {
    if (deleteDisabled || deletingId !== null) return;
    setDeletingId(jobId);
    try {
      await onDeleteJob(jobId);
      setConfirmDeleteId(null);
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) setConfirmDeleteId(null);
        onOpenChange(next);
      }}
    >
      <DialogContent className="border-border bg-card text-foreground sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 font-mono text-base font-700 tracking-wide">
            <Film className="h-4 w-4 text-primary" />
            Analyzed Video Library
            <span className="ml-1 rounded bg-secondary px-2 py-0.5 font-mono text-[11px] font-600 text-secondary-foreground">
              {completedJobs.length}
            </span>
          </DialogTitle>
          <DialogDescription className="text-xs text-muted-foreground">
            Select any previously analyzed CCTV clip to load its video feed, alerts, KPIs, heatmap, and AI debrief.
            {deleteDisabled && " Deletion is disabled on Beacon deployment."}
          </DialogDescription>
        </DialogHeader>

        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by filename, feed ID, scene type, or job ID..."
            className="w-full rounded-md border border-border bg-background/70 py-1.5 pl-8 pr-3 font-mono text-xs text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none"
          />
        </div>

        <div className="max-h-[60vh] overflow-y-auto pr-1">
          {!backendOnline && completedJobs.length === 0 ? (
            <div className="rounded-md border border-border bg-background/40 p-8 text-center font-mono text-xs text-muted-foreground">
              Backend API is offline. Start the FastAPI server on port 8000 to browse analyzed videos.
            </div>
          ) : filteredJobs.length === 0 ? (
            <div className="rounded-md border border-border bg-background/40 p-8 text-center font-mono text-xs text-muted-foreground">
              {completedJobs.length === 0
                ? 'No analyzed videos found yet. Click "Analyze Video" to process a clip.'
                : "No analyzed videos match your search."}
            </div>
          ) : (
            <div className="grid gap-3 sm:grid-cols-2">
              {filteredJobs.map((job) => {
                const isActive = job.id === activeJobId;
                const isLoading = job.id === loadingId;
                const isDeleting = job.id === deletingId;
                const isConfirming = confirmDeleteId === job.id;
                const dateLabel = new Date(job.created_at * 1000).toLocaleString(
                  undefined,
                  {
                    month: "short",
                    day: "numeric",
                    hour: "2-digit",
                    minute: "2-digit",
                  },
                );
                return (
                  <div
                    key={job.id}
                    className={`group flex flex-col overflow-hidden rounded-md border text-left transition-colors ${
                      isActive
                        ? "border-primary bg-primary/10"
                        : "border-border bg-background/50 hover:border-primary/60 hover:bg-accent/40"
                    }`}
                  >
                    <button
                      type="button"
                      disabled={loadingId !== null || deletingId !== null}
                      onClick={() => handlePick(job.id)}
                      className="flex flex-1 flex-col text-left disabled:opacity-60"
                    >
                      <div className="relative aspect-video w-full overflow-hidden bg-black">
                        {job.previewThumb ? (
                          <img
                            src={job.previewThumb}
                            alt={job.filename}
                            loading="lazy"
                            className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                          />
                        ) : (
                          <div className="flex h-full w-full items-center justify-center text-muted-foreground">
                            <Film className="h-8 w-8 opacity-40" />
                          </div>
                        )}
                        {typeof job.duration === "number" && (
                          <span className="absolute bottom-1.5 right-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-white">
                            {fmtClock(job.duration)}
                          </span>
                        )}
                        {isActive && (
                          <span className="absolute left-1.5 top-1.5 flex items-center gap-1 rounded bg-primary px-1.5 py-0.5 font-mono text-[10px] font-700 text-primary-foreground">
                            <CheckCircle2 className="h-3 w-3" />
                            ACTIVE
                          </span>
                        )}
                      </div>

                      <div className="flex flex-1 flex-col gap-1.5 p-3 pb-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate font-mono text-xs font-700 text-foreground">
                            {job.feed_id}
                          </span>
                          <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
                            {dateLabel}
                          </span>
                        </div>
                        <p className="truncate font-mono text-[11px] text-muted-foreground">
                          {job.filename} · #{job.id.slice(0, 6)}
                        </p>
                        {job.sceneType && (
                          <p className="line-clamp-1 text-xs text-foreground/80">
                            {job.sceneType}
                          </p>
                        )}
                      </div>
                    </button>

                    <div className="flex items-center justify-between gap-2 border-t border-border/60 px-3 py-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {typeof job.alertCount === "number" && (
                          <span className="inline-flex items-center gap-1 rounded bg-secondary px-1.5 py-0.5 font-mono text-[10px] font-600 text-secondary-foreground">
                            <ShieldAlert className="h-3 w-3" />
                            {job.alertCount} alert{job.alertCount === 1 ? "" : "s"}
                          </span>
                        )}
                        {typeof job.criticalCount === "number" &&
                          job.criticalCount > 0 && (
                            <span className="rounded bg-[oklch(0.63_0.24_25/20%)] px-1.5 py-0.5 font-mono text-[10px] font-700 text-[oklch(0.72_0.2_25)]">
                              {job.criticalCount} CRITICAL
                            </span>
                          )}
                        {isLoading && (
                          <span className="font-mono text-[10px] text-primary">
                            Loading...
                          </span>
                        )}
                      </div>

                      {isConfirming && !deleteDisabled ? (
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={isDeleting}
                            onClick={() => handleDelete(job.id)}
                            className="rounded bg-destructive px-2 py-0.5 font-mono text-[10px] font-700 text-destructive-foreground hover:opacity-90 disabled:opacity-50"
                          >
                            {isDeleting ? "Deleting..." : "Confirm"}
                          </button>
                          <button
                            type="button"
                            disabled={isDeleting}
                            onClick={() => setConfirmDeleteId(null)}
                            className="rounded border border-border bg-secondary px-2 py-0.5 font-mono text-[10px] text-secondary-foreground hover:bg-accent"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          disabled={deleteDisabled || deletingId !== null}
                          title={
                            deleteDisabled
                              ? "Delete is disabled on Beacon deployment"
                              : "Delete analyzed result"
                          }
                          onClick={() => setConfirmDeleteId(job.id)}
                          className="inline-flex items-center gap-1 rounded border border-border/80 bg-secondary/70 px-2 py-0.5 font-mono text-[10px] text-muted-foreground transition-colors hover:border-destructive/60 hover:bg-destructive/15 hover:text-destructive disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          <Trash2 className="h-3 w-3" />
                          Delete
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
