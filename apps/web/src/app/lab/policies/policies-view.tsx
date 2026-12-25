"use client";

import { Fragment, useId, useState } from "react";
import { ChevronRight, X } from "lucide-react";
import { useLabState, usePolicies } from "@/lib/api/hooks";
import type { PolicyInfo, Surface } from "@/lib/api/types";
import { formatMetric } from "@/lib/format";
import { trainedOnLabel } from "@/lib/lab";
import { surfaceLabel } from "@/lib/rec";
import { toast } from "@/lib/store/ui";
import { titleCase } from "@/lib/utils";
import { DEFAULT_CHOICE, useLabUpdate } from "@/components/lab/lab-bar";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";

/** The order families are listed in; anything the API adds later is appended after these. */
const FAMILY_ORDER = [
  "baseline",
  "item-item",
  "latent",
  "sequential",
  "content",
  "pipeline",
  "bandit",
  "rl",
  "generative",
  "llm",
];

const FAMILY_LABEL: Record<string, string> = {
  baseline: "Baselines",
  "item-item": "Item-to-item",
  latent: "Latent factor",
  sequential: "Sequential",
  content: "Content-based",
  pipeline: "Multi-stage pipelines",
  bandit: "Bandits",
  rl: "Reinforcement learning",
  generative: "Generative",
  llm: "LLM",
};

function familyLabel(family: string): string {
  return FAMILY_LABEL[family] ?? titleCase(family);
}

function Stage({ label, values, empty }: { label: string; values: string[]; empty: string }) {
  return (
    <li className="flex min-w-0 flex-col gap-1.5 rounded-2xl bg-bg p-3 sm:flex-1">
      <span className="text-xs font-medium text-ink-3">{label}</span>
      {values.length === 0 ? (
        <span className="text-sm text-ink-3">{empty}</span>
      ) : (
        <span className="flex flex-wrap gap-1.5">
          {values.map((value) => (
            <span key={value} className="rounded-md bg-surface-2 px-2 py-0.5 font-mono text-xs break-all text-ink">
              {value}
            </span>
          ))}
        </span>
      )}
    </li>
  );
}

/** Retrievers, merge, ranker, re-rankers, exploration: the stages a request passes through. */
function PipelineFlow({ policy }: { policy: PolicyInfo }) {
  const stages: Array<{ label: string; values: string[]; empty: string }> = [
    { label: "Retrieval", values: policy.retrievers, empty: "None" },
    ...(policy.retrievers.length > 1
      ? [{ label: "Merge", values: [`${policy.retrievers.length} candidate lists`], empty: "" }]
      : []),
    { label: "Ranker", values: policy.ranker ? [policy.ranker] : [], empty: "None: retrieval order" },
    { label: "Re-rank", values: policy.rerankers, empty: "None" },
    { label: "Exploration", values: policy.exploration ? [policy.exploration] : [], empty: "None reported" },
  ];
  return (
    <ol aria-label={`Pipeline of ${policy.name}`} className="flex flex-col gap-1 sm:flex-row sm:items-stretch">
      {stages.map((stage, index) => (
        <Fragment key={stage.label}>
          {index > 0 ? (
            <li aria-hidden="true" className="flex items-center justify-center text-ink-3">
              <ChevronRight className="size-4 rotate-90 sm:rotate-0" />
            </li>
          ) : null}
          <Stage {...stage} />
        </Fragment>
      ))}
    </ol>
  );
}

function PolicyCard({
  policy,
  defaults,
}: {
  policy: PolicyInfo;
  defaults: Record<string, string>;
}) {
  const lab = useLabState();
  const { apply, isPending } = useLabUpdate();
  const surfaceId = useId();
  const [surface, setSurface] = useState<Surface | undefined>(policy.surfaces[0]);

  const overriding = Object.entries(lab.overrides)
    .filter(([, id]) => id === policy.id)
    .map(([key]) => key);
  const offline = Object.entries(policy.offline);

  const setOverride = () => {
    if (!surface) return;
    // Setting an override also turns Lab mode on, so the control bar shows what is in effect.
    apply({ enabled: true, overrides: { ...lab.overrides, [surface]: policy.id } });
    toast({ title: `${policy.name} now serves ${surfaceLabel(surface)}`, description: "For this session only." });
  };
  const removeOverride = (key: string) => {
    const next = { ...lab.overrides };
    delete next[key];
    apply({ overrides: next });
  };

  return (
    <li className="flex flex-col gap-5 rounded-tile bg-surface p-5 sm:p-7">
      <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-3">
        <div className="min-w-0">
          <h3 className="text-xl font-semibold tracking-tight">{policy.name}</h3>
          <p className="mt-1 font-mono text-xs break-all text-ink-3">
            {policy.id} · v{policy.version}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {policy.trained_on === "simulated" ? (
            <Badge tone="warning">{trainedOnLabel(policy.trained_on)}</Badge>
          ) : (
            <Badge>{trainedOnLabel(policy.trained_on)}</Badge>
          )}
          {policy.available ? <Badge tone="success">Loaded</Badge> : <Badge>Not loaded on this deployment</Badge>}
        </div>
      </div>

      {policy.description ? <p className="max-w-3xl text-ink-2">{policy.description}</p> : null}

      <PipelineFlow policy={policy} />

      {offline.length > 0 ? (
        <div>
          <p className="text-xs font-medium text-ink-3">Offline metrics</p>
          <dl className="mt-2 flex flex-wrap gap-x-8 gap-y-3">
            {offline.map(([metric, value]) => (
              <div key={metric}>
                <dt className="font-mono text-xs text-ink-3">{metric}</dt>
                <dd className="text-lg font-semibold tracking-tight tabular-nums">{formatMetric(value)}</dd>
              </div>
            ))}
          </dl>
        </div>
      ) : (
        <p className="text-sm text-ink-3">No offline metrics have been recorded for this policy.</p>
      )}

      <div className="flex flex-col gap-4 border-t border-hairline pt-5 lg:flex-row lg:items-end lg:justify-between">
        <div className="min-w-0">
          <p className="text-xs font-medium text-ink-3">Surfaces</p>
          {policy.surfaces.length === 0 ? (
            <p className="mt-1.5 text-sm text-ink-3">Not registered for any surface.</p>
          ) : (
            <ul className="mt-2 flex flex-wrap gap-1.5">
              {policy.surfaces.map((entry) => (
                <li key={entry}>
                  {overriding.includes(entry) ? (
                    <span className="inline-flex h-7 items-center gap-1 rounded-full bg-accent-wash pr-1 pl-2.5 text-xs font-medium text-accent pointer-coarse:h-11">
                      {surfaceLabel(entry)}: serving now
                      <button
                        type="button"
                        aria-label={`Stop serving ${policy.name} on ${surfaceLabel(entry)}`}
                        className="inline-flex size-5 items-center justify-center rounded-full hover:bg-accent/15 pointer-coarse:size-9"
                        onClick={() => removeOverride(entry)}
                      >
                        <X className="size-3.5" aria-hidden="true" />
                      </button>
                    </span>
                  ) : (
                    <Badge>
                      {surfaceLabel(entry)}
                      {defaults[entry] === policy.id ? " (default)" : ""}
                    </Badge>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>

        {policy.surfaces.length > 0 ? (
          <div className="flex flex-wrap items-end gap-2">
            <div className="flex min-w-0 flex-col gap-1.5">
              <span id={surfaceId} className="text-xs font-medium text-ink-2">
                Serve on
              </span>
              <Select
                size="sm"
                aria-labelledby={surfaceId}
                value={surface}
                onValueChange={(value) => setSurface(value as Surface)}
                options={policy.surfaces.map((entry) => ({ value: entry, label: surfaceLabel(entry) }))}
                className="w-56"
                disabled={!policy.available}
              />
            </div>
            <Button
              size="sm"
              disabled={!policy.available || !surface || isPending || (surface ? lab.overrides[surface] === policy.id : false)}
              onClick={setOverride}
            >
              Set as override
            </Button>
          </div>
        ) : null}
      </div>
      {!policy.available ? (
        <p className="text-sm text-ink-3">
          This policy&apos;s artifacts are not loaded here, so it cannot be served. It is listed so the registry is
          complete.
        </p>
      ) : null}
    </li>
  );
}

export function PoliciesView() {
  const policies = usePolicies();
  const filterId = useId();
  const [surfaceFilter, setSurfaceFilter] = useState<string>(DEFAULT_CHOICE);

  const header = (
    <PageHeader
      eyebrow="The Lab"
      title="Policies"
      description="A policy is a full recipe for one recommendation list: where candidates come from, how they are ranked, how the list is adjusted, and how it explores. Serve any of them on a surface for this session."
    />
  );

  if (policies.isPending) {
    return (
      <div>
        {header}
        <LoadingStatus label="Loading policies" />
        <div className="mt-10 flex flex-col gap-4">
          {Array.from({ length: 3 }, (_, index) => (
            <Skeleton key={index} className="h-72 rounded-tile" />
          ))}
        </div>
      </div>
    );
  }
  if (policies.isError) {
    return (
      <div>
        {header}
        <ErrorState error={policies.error} onRetry={() => void policies.refetch()} className="mt-6" />
      </div>
    );
  }

  const all = policies.data.policies;
  const surfaces = Array.from(new Set(all.flatMap((policy) => policy.surfaces)));
  const visible =
    surfaceFilter === DEFAULT_CHOICE ? all : all.filter((policy) => policy.surfaces.includes(surfaceFilter as Surface));
  const families = Array.from(new Set(visible.map((policy) => policy.family))).sort((a, b) => {
    const ia = FAMILY_ORDER.indexOf(a);
    const ib = FAMILY_ORDER.indexOf(b);
    return (ia === -1 ? FAMILY_ORDER.length : ia) - (ib === -1 ? FAMILY_ORDER.length : ib) || a.localeCompare(b);
  });

  return (
    <div>
      {header}

      {all.length === 0 ? (
        <EmptyState
          title="No policies are registered"
          description="The API returned an empty registry. Policies appear here once their configuration is loaded."
          className="mt-6"
        />
      ) : (
        <>
          <div className="mt-8 flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm text-ink-3" aria-live="polite">
              {visible.length} of {all.length} policies · {all.filter((policy) => policy.available).length} loaded
            </p>
            <div className="flex items-center gap-2">
              <span id={filterId} className="sr-only">
                Filter by surface
              </span>
              <Select
                size="sm"
                aria-labelledby={filterId}
                prefix="Surface"
                value={surfaceFilter}
                onValueChange={setSurfaceFilter}
                options={[
                  { value: DEFAULT_CHOICE, label: "All" },
                  ...surfaces.map((entry) => ({ value: entry, label: surfaceLabel(entry) })),
                ]}
              />
            </div>
          </div>

          {families.map((family) => (
            <section key={family} aria-labelledby={`family-${family}`} className="mt-12 first:mt-8">
              <h2 id={`family-${family}`} className="text-2xl">
                {familyLabel(family)}
              </h2>
              <ul className="mt-5 flex flex-col gap-4">
                {visible
                  .filter((policy) => policy.family === family)
                  .map((policy) => (
                    <PolicyCard key={policy.id} policy={policy} defaults={policies.data.defaults} />
                  ))}
              </ul>
            </section>
          ))}
        </>
      )}
    </div>
  );
}
