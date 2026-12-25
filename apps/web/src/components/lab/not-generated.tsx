import { FileClock } from "lucide-react";
import { EmptyState } from "@/components/states/states";

/** The API answers 404 for Lab output that the offline pipeline has not written yet. */
export function NotGenerated({ what }: { what: string }) {
  return (
    <EmptyState
      icon={<FileClock aria-hidden="true" />}
      title="Not generated yet"
      description={`${what} is written by the offline pipeline. It has not been generated on this deployment, so there is nothing to show yet.`}
      className="rounded-tile bg-surface"
    />
  );
}
