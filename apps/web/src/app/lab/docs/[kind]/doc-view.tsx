"use client";

import { use } from "react";
import Link from "next/link";
import { ApiError } from "@/lib/api/client";
import { useLabDoc } from "@/lib/api/hooks";
import type { LabDocKind } from "@/lib/api/types";
import { LAB_DOC_TITLES, isLabDocKind } from "@/lib/lab";
import { DocumentView } from "@/components/lab/doc-renderer";
import { NotGenerated } from "@/components/lab/not-generated";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

export function LabDocFallback() {
  return (
    <div>
      <LoadingStatus label="Loading the document" />
      <Skeleton className="h-10 w-2/3 max-w-md" />
      <Skeleton className="mt-4 h-5 w-full max-w-2xl" />
      <Skeleton className="mt-2 h-5 w-3/4 max-w-xl" />
      <div className="mt-12 grid gap-3 sm:grid-cols-3">
        {Array.from({ length: 3 }, (_, index) => (
          <Skeleton key={index} className="h-28 rounded-2xl" />
        ))}
      </div>
      <Skeleton className="mt-6 h-80 rounded-2xl" />
    </div>
  );
}

function KnownDoc({ kind }: { kind: LabDocKind }) {
  const doc = useLabDoc(kind);
  const title = LAB_DOC_TITLES[kind];

  if (doc.isPending) return <LabDocFallback />;
  if (doc.isError) {
    const missing = doc.error instanceof ApiError && doc.error.isNotFound;
    return (
      <div>
        <p className="text-sm font-medium text-ink-3">The Lab</p>
        <h1 className="mt-3 text-3xl md:text-4xl">{title}</h1>
        <div className="mt-8">
          {missing ? (
            <NotGenerated what={`The ${title.toLowerCase()} document`} />
          ) : (
            <ErrorState error={doc.error} onRetry={() => void doc.refetch()} />
          )}
        </div>
      </div>
    );
  }

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <p className="text-sm font-medium text-ink-3">The Lab</p>
        {kind === "simulator" ? <Badge tone="warning">Simulated shoppers, not real traffic</Badge> : null}
      </div>
      <DocumentView data={doc.data.data} generatedAt={doc.data.generated_at} fallbackTitle={title} />
    </div>
  );
}

/** Generic Lab document page: one renderer for every kind in `docs/lab-documents.md`. */
export function LabDocView({ params }: { params: Promise<{ kind: string }> }) {
  const { kind } = use(params);
  if (!isLabDocKind(kind)) {
    return (
      <EmptyState
        title="There is no Lab document with this name"
        description="Pick one of the documents listed in the Lab navigation."
        action={
          <Button asChild variant="secondary">
            <Link href="/lab">Back to the Lab</Link>
          </Button>
        }
      />
    );
  }
  // Keyed so one document's state never shows under another's title.
  return <KnownDoc key={kind} kind={kind} />;
}
