// SOC panel primitives — consistent framed containers with mono uppercase headers.
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

export function Panel({
  title,
  right,
  children,
  className,
  bodyClassName,
}: {
  title?: string;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section
      className={cn(
        "rounded-md border border-border bg-card/70 backdrop-blur-sm shadow-[0_1px_0_0_oklch(1_0_0/4%)_inset,0_8px_24px_-16px_oklch(0_0_0/80%)]",
        className,
      )}
    >
      {title && (
        <header className="flex items-center justify-between gap-3 border-b border-border/70 px-4 py-2.5">
          <h2 className="font-mono text-[11px] font-600 uppercase tracking-[0.18em] text-muted-foreground">
            {title}
          </h2>
          {right}
        </header>
      )}
      <div className={cn("p-4", bodyClassName)}>{children}</div>
    </section>
  );
}

export function StatDot({ className }: { className?: string }) {
  return (
    <span
      className={cn(
        "inline-block h-2 w-2 rounded-full ring-2 ring-offset-0",
        className,
      )}
    />
  );
}
