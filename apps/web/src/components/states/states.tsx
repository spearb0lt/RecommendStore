import type { ReactNode } from "react";
import { CircleAlert } from "lucide-react";
import { ApiError } from "@/lib/api/client";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";

/** Shown when a list or page legitimately has nothing in it. */
export function EmptyState({
  icon,
  title,
  description,
  action,
  className,
}: {
  icon?: ReactNode;
  title: string;
  description?: string;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("flex flex-col items-center px-4 py-14 text-center", className)}>
      {icon ? (
        <div className="mb-5 flex size-14 items-center justify-center rounded-full bg-surface text-ink-3 [&_svg]:size-6">
          {icon}
        </div>
      ) : null}
      <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
      {description ? <p className="mt-2 max-w-md text-ink-2">{description}</p> : null}
      {action ? <div className="mt-6 flex flex-wrap items-center justify-center gap-3">{action}</div> : null}
    </div>
  );
}

function describe(error: unknown): { title: string; description: string } {
  if (error instanceof ApiError) {
    if (error.isNetwork || error.status >= 500) {
      return {
        title: "The store API is not responding",
        description: "The page loaded, but its data could not be fetched. Check that the API is running, then try again.",
      };
    }
    return { title: "This could not be loaded", description: error.detail };
  }
  return { title: "This could not be loaded", description: "An unexpected error occurred." };
}

/** Shown when a request failed. Always offers a retry when one is possible. */
export function ErrorState({
  error,
  onRetry,
  compact,
  className,
}: {
  error: unknown;
  onRetry?: () => void;
  compact?: boolean;
  className?: string;
}) {
  const { title, description } = describe(error);
  if (compact) {
    return (
      <div
        role="alert"
        className={cn("flex flex-wrap items-center gap-x-3 gap-y-2 rounded-2xl bg-surface px-4 py-3 text-sm", className)}
      >
        <CircleAlert className="size-4 shrink-0 text-sale" aria-hidden="true" />
        <span className="min-w-0 flex-1 text-ink-2">
          <span className="font-medium text-ink">{title}.</span> {description}
        </span>
        {onRetry ? (
          <Button variant="secondary" size="sm" onClick={onRetry}>
            Try again
          </Button>
        ) : null}
      </div>
    );
  }
  return (
    <div role="alert" className={cn("flex flex-col items-center px-4 py-14 text-center", className)}>
      <div className="mb-5 flex size-14 items-center justify-center rounded-full bg-surface text-sale">
        <CircleAlert className="size-6" aria-hidden="true" />
      </div>
      <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
      <p className="mt-2 max-w-md text-ink-2">{description}</p>
      {onRetry ? (
        <Button variant="secondary" className="mt-6" onClick={onRetry}>
          Try again
        </Button>
      ) : null}
    </div>
  );
}

/** Announces loading to assistive tech while skeletons are on screen. */
export function LoadingStatus({ label = "Loading" }: { label?: string }) {
  return (
    <span role="status" className="sr-only">
      {label}
    </span>
  );
}
