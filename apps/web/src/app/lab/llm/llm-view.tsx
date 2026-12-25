"use client";

import Link from "next/link";
import { useLabState, useLlmStatus } from "@/lib/api/hooks";
import type { LlmMode, LlmStatus } from "@/lib/api/types";
import { cn, titleCase } from "@/lib/utils";
import { DEFAULT_CHOICE, useLabUpdate } from "@/components/lab/lab-bar";
import { PageHeader } from "@/components/layout/page-header";
import { ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { RadioCard, RadioGroup } from "@/components/ui/controls";
import { Skeleton } from "@/components/ui/skeleton";

const MODE_TEXT: Record<LlmMode, string> = {
  off: "No LLM calls anywhere. The inspector shows the structured trace only.",
  light:
    "Adds “why was this recommended?” explanations grounded in the trace, and names and one-line descriptions for generated bundles.",
  full: "Everything in light, plus the shopping assistant and an LLM re-ranker over the top of a list. Falls back to light, then off, if no provider answers.",
};

function Providers({ status }: { status: LlmStatus }) {
  if (status.providers.length === 0) {
    return <p className="mt-4 text-ink-3">The API reported no providers.</p>;
  }
  const configured = status.providers.filter((provider) => provider.configured).length;
  return (
    <>
      <p className="mt-2 text-sm text-ink-3">
        {configured} of {status.providers.length} configured on the server. A provider without a key is reported as
        not configured; it never fails a request.
      </p>
      <div className="mt-5 overflow-x-auto rounded-2xl ring-1 ring-hairline">
        <table className="w-full min-w-[36rem] text-sm">
          <thead>
            <tr className="border-b border-hairline text-left text-xs text-ink-3">
              <th scope="col" className="px-4 py-3 font-medium">
                Provider
              </th>
              <th scope="col" className="px-4 py-3 font-medium">
                Status
              </th>
              <th scope="col" className="px-4 py-3 font-medium">
                Default model
              </th>
              <th scope="col" className="px-4 py-3 font-medium">
                Tool calls
              </th>
              <th scope="col" className="px-4 py-3 font-medium">
                Runs
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline">
            {status.providers.map((provider) => {
              const active = provider.id === status.active_provider;
              return (
                <tr key={provider.id} className={cn(active && "bg-surface")}>
                  <th scope="row" className="px-4 py-3 text-left font-normal">
                    <span className="flex flex-wrap items-center gap-2">
                      <span className="font-medium text-ink">{provider.name}</span>
                      {active ? <Badge tone="info">In use</Badge> : null}
                    </span>
                    <span className="block font-mono text-xs text-ink-3">{provider.id}</span>
                  </th>
                  <td className="px-4 py-3">
                    {provider.configured ? <Badge tone="success">Configured</Badge> : <Badge>Not configured</Badge>}
                  </td>
                  <td className="px-4 py-3 font-mono text-xs break-all text-ink-2">
                    {provider.default_model ?? <span className="font-sans text-sm text-ink-3">None</span>}
                  </td>
                  <td className="px-4 py-3 text-ink-2">{provider.supports_tools ? "Supported" : "Not supported"}</td>
                  <td className="px-4 py-3 text-ink-2">{provider.local ? "Locally" : "Hosted"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </>
  );
}

export function LlmView() {
  const status = useLlmStatus();
  const lab = useLabState();
  const { apply, isPending } = useLabUpdate();

  const choice = lab.llm_mode ?? DEFAULT_CHOICE;
  const serverDefault = status.data?.server_default;

  return (
    <div>
      <PageHeader
        eyebrow="The Lab"
        title="LLM mode"
        description="The recommenders never depend on a language model. The LLM layer is an optional extra on top, and this switch sets how much of it runs for your session."
      />

      <section aria-labelledby="llm-mode" className="mt-10">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <h2 id="llm-mode" className="text-2xl">
            Mode for this session
          </h2>
          {status.data ? (
            <p className="text-sm text-ink-3" aria-live="polite">
              In effect now: <span className="font-medium text-ink">{titleCase(status.data.mode)}</span>
            </p>
          ) : null}
        </div>
        <RadioGroup
          aria-labelledby="llm-mode"
          value={choice}
          disabled={isPending}
          onValueChange={(value) => apply({ llm_mode: value === DEFAULT_CHOICE ? null : (value as LlmMode) })}
          className="mt-5 grid gap-3 md:grid-cols-2"
        >
          <RadioCard
            id="llm-default"
            value={DEFAULT_CHOICE}
            title="Server default"
            description={
              serverDefault
                ? `Follow the deployment's setting, currently ${serverDefault}.`
                : "Follow the deployment's setting."
            }
          />
          <RadioCard id="llm-off" value="off" title="Off" description={MODE_TEXT.off} />
          <RadioCard id="llm-light" value="light" title="Light" description={MODE_TEXT.light} />
          <RadioCard id="llm-full" value="full" title="Full" description={MODE_TEXT.full} />
        </RadioGroup>
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <Button asChild variant="secondary">
            <Link href="/lab/assistant">Open the shopping assistant</Link>
          </Button>
          <p className="text-sm text-ink-3">The assistant only answers in full mode.</p>
        </div>
      </section>

      <section aria-labelledby="llm-providers" className="mt-14">
        <h2 id="llm-providers" className="text-2xl">
          Providers
        </h2>
        {status.isPending ? (
          <>
            <LoadingStatus label="Loading providers" />
            <Skeleton className="mt-5 h-80 rounded-2xl" />
          </>
        ) : status.isError ? (
          <ErrorState error={status.error} onRetry={() => void status.refetch()} compact className="mt-5" />
        ) : (
          <Providers status={status.data} />
        )}
      </section>
    </div>
  );
}
