"use client";

import Link from "next/link";
import { errorMessage, useLabState, useLlmStatus, useLlmTest } from "@/lib/api/hooks";
import type { LlmBudgets, LlmCacheStats, LlmHealth, LlmMode, LlmStatus } from "@/lib/api/types";
import { formatDateTime, formatInt } from "@/lib/format";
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

/** The last call's outcome. The API sends a status code and an error class, never provider text. */
function LastCall({ health }: { health: LlmHealth | null }) {
  if (!health) return <span className="text-ink-3">Not called yet</span>;
  return (
    <span className="flex flex-col gap-1">
      <span className="flex flex-wrap items-center gap-2">
        {health.ok ? <Badge tone="success">Answered</Badge> : <Badge tone="danger">Failed</Badge>}
        {health.ok && health.latency_ms !== null ? (
          <span className="text-ink-2">{formatInt(Math.round(health.latency_ms))} ms</span>
        ) : null}
      </span>
      {!health.ok ? (
        <span className="font-mono text-xs break-all text-ink-3">
          {health.error ?? "Error"}
          {health.status !== null ? ` (HTTP ${health.status})` : ""}
        </span>
      ) : null}
      <span className="text-xs text-ink-3">{formatDateTime(health.checked_at)}</span>
    </span>
  );
}

function Meter({ label, used, limit }: { label: string; used: number; limit: number }) {
  const share = limit > 0 ? Math.min(1, used / limit) : 0;
  return (
    <div className="rounded-2xl p-4 ring-1 ring-hairline">
      <dt className="text-sm text-ink-3">{label}</dt>
      <dd className="mt-1 text-lg font-semibold tracking-tight text-ink">
        {formatInt(used)} <span className="text-sm font-normal text-ink-3">of {formatInt(limit)}</span>
      </dd>
      <div
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={limit}
        aria-valuenow={Math.min(used, limit)}
        className="mt-3 h-1.5 overflow-hidden rounded-full bg-surface-2"
      >
        <div className="h-full rounded-full bg-accent" style={{ width: `${share * 100}%` }} />
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl p-4 ring-1 ring-hairline">
      <dt className="text-sm text-ink-3">{label}</dt>
      <dd className="mt-1 text-lg font-semibold tracking-tight text-ink">{value}</dd>
    </div>
  );
}

function Usage({ budgets, cache }: { budgets: LlmBudgets | null; cache: LlmCacheStats | null }) {
  if (!budgets || !cache) {
    return (
      <p className="mt-4 text-ink-3">
        The LLM layer is not loaded on this deployment, so there are no budgets or cache to report.
      </p>
    );
  }
  const lookups = cache.hits + cache.misses;
  const perRequest = budgets.per_request;
  return (
    <>
      <p className="mt-2 text-sm text-ink-3">
        Shared by every visitor and counted per UTC day ({budgets.day}). When a limit is reached the store keeps
        working: explanations fall back to templates and the assistant asks you to come back tomorrow.
      </p>
      <dl className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Meter label="Model calls today" used={budgets.requests_used} limit={budgets.requests_limit} />
        <Meter label="Tokens today" used={budgets.tokens_used} limit={budgets.tokens_limit} />
        <Stat
          label="Cache hits"
          value={lookups > 0 ? `${formatInt(cache.hits)} of ${formatInt(lookups)} lookups` : "No lookups yet"}
        />
        <Stat
          label="Cached answers"
          value={`${formatInt(cache.entries)} of ${formatInt(cache.max_entries)}${cache.persistent ? ", kept on disk" : ""}`}
        />
      </dl>
      <p className="mt-3 text-sm text-ink-3">
        One assistant turn may use at most {formatInt(perRequest.max_llm_calls ?? 0)} model calls,{" "}
        {formatInt(perRequest.max_tool_calls ?? 0)} tool calls and {formatInt(perRequest.max_total_tokens ?? 0)}{" "}
        tokens.
        {cache.pending_fills > 0 ? ` ${formatInt(cache.pending_fills)} explanation batches are being written.` : ""}
      </p>
    </>
  );
}

function Providers({ status }: { status: LlmStatus }) {
  const test = useLlmTest();
  if (status.providers.length === 0) {
    return <p className="mt-4 text-ink-3">The API reported no providers.</p>;
  }
  const configured = status.providers.filter((provider) => provider.configured).length;
  const canTest = status.mode !== "off" && status.budgets !== null;
  const testing = (id: string | null) => test.isPending && (test.variables?.provider ?? null) === id;
  return (
    <>
      <p className="mt-2 text-sm text-ink-3">
        {configured} of {status.providers.length} configured on the server. A provider without a key is reported as
        not configured; it never fails a request.
      </p>
      <div className="mt-4 flex flex-wrap items-center gap-3">
        <Button
          variant="secondary"
          size="sm"
          disabled={!canTest || configured === 0 || test.isPending}
          onClick={() => test.mutate({ provider: null })}
        >
          {testing(null) ? "Testing" : "Test configured providers"}
        </Button>
        <p className="text-sm text-ink-3" aria-live="polite">
          {!canTest
            ? status.mode === "off"
              ? "Tests are unavailable while the mode is off: no provider is called."
              : "Tests are unavailable: the LLM layer is not loaded on this deployment."
            : test.isError
              ? errorMessage(test.error, "The test could not be run.")
              : "A test sends one tiny prompt and counts against today's budget."}
        </p>
      </div>
      <div className="relative mt-5 overflow-x-auto rounded-2xl ring-1 ring-hairline">
        <table className="w-full min-w-[52rem] text-sm">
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
              <th scope="col" className="px-4 py-3 font-medium">
                Last call
              </th>
              <th scope="col" className="px-4 py-3 font-medium">
                <span className="sr-only">Test</span>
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
                  <td className="px-4 py-3">
                    <LastCall health={provider.health} />
                  </td>
                  <td className="px-4 py-3 text-right">
                    {provider.configured ? (
                      <Button
                        variant="outline"
                        size="sm"
                        disabled={!canTest || test.isPending}
                        aria-label={`Test ${provider.name}`}
                        onClick={() => test.mutate({ provider: provider.id })}
                      >
                        {testing(provider.id) ? "Testing" : "Test"}
                      </Button>
                    ) : null}
                  </td>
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

      {status.data ? (
        <section aria-labelledby="llm-usage" className="mt-14">
          <h2 id="llm-usage" className="text-2xl">
            Budgets and cache
          </h2>
          <Usage budgets={status.data.budgets} cache={status.data.cache} />
        </section>
      ) : null}
    </div>
  );
}
