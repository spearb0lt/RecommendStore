"use client";

import { useId, useState } from "react";
import { Play } from "lucide-react";
import { useSimulatorOptions, useSimulatorRun } from "@/lib/api/hooks";
import type { SimulatorOptions } from "@/lib/api/types";
import { formatInt } from "@/lib/format";
import { DocumentView } from "@/components/lab/doc-renderer";
import { NotGenerated } from "@/components/lab/not-generated";
import { PageHeader } from "@/components/layout/page-header";
import { ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox, Segmented } from "@/components/ui/controls";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";

const REQUEST_CHOICES = [1000, 3000, 10000] as const;

function Controls({ options }: { options: SimulatorOptions }) {
  const run = useSimulatorRun();
  const variantId = useId();
  const seedId = useId();
  const known = new Set(options.policies.map((policy) => policy.id));
  const [chosen, setChosen] = useState<string[]>(options.defaults.policies.filter((id) => known.has(id)));
  const [variant, setVariant] = useState(options.defaults.variant);
  const [requests, setRequests] = useState<number>(options.defaults.requests);
  const [seed, setSeed] = useState("0");

  const max = options.limits.max_policies;
  const full = chosen.length >= max;
  const variantText = options.variants.find((entry) => entry.id === variant)?.what;
  const seedNumber = Number.parseInt(seed, 10);
  const seedValid = Number.isInteger(seedNumber) && seedNumber >= 0 && seedNumber <= 2_147_483_647;
  const canRun = chosen.length > 0 && seedValid && !run.isPending;

  function toggle(id: string, on: boolean) {
    setChosen((current) => (on ? [...current.filter((entry) => entry !== id), id] : current.filter((entry) => entry !== id)));
  }

  return (
    <div>
      <form
        className="mt-10 grid gap-8 rounded-tile bg-surface p-6 md:p-8 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]"
        onSubmit={(event) => {
          event.preventDefault();
          if (!canRun) return;
          run.mutate({
            policies: chosen,
            variant,
            requests,
            slate: options.defaults.slate,
            pool: options.defaults.pool,
            seed: seedNumber,
          });
        }}
      >
        <fieldset>
          <legend className="text-sm font-semibold tracking-tight text-ink">
            Policies <span className="font-normal text-ink-3">(up to {max})</span>
          </legend>
          <ul className="mt-4 grid gap-x-6 gap-y-3 sm:grid-cols-2">
            {options.policies.map((policy) => {
              const checked = chosen.includes(policy.id);
              const boxId = `sim-policy-${policy.id}`;
              return (
                <li key={policy.id} className="flex items-start gap-3">
                  <Checkbox
                    id={boxId}
                    checked={checked}
                    disabled={!checked && full}
                    onCheckedChange={(state) => toggle(policy.id, state === true)}
                    className="mt-0.5"
                  />
                  <label htmlFor={boxId} className="min-w-0 text-sm">
                    <span className="font-medium text-ink">{policy.label}</span>
                    <span className="block text-ink-3">{policy.note ?? `${policy.family} model, as served`}</span>
                  </label>
                </li>
              );
            })}
          </ul>
        </fieldset>

        <div className="flex flex-col gap-6">
          <div className="flex flex-col gap-1.5">
            <span id={variantId} className="text-sm font-semibold tracking-tight text-ink">
              How the simulated shoppers behave
            </span>
            <Select
              aria-labelledby={variantId}
              value={variant}
              onValueChange={setVariant}
              options={options.variants.map((entry) => ({ value: entry.id, label: entry.label }))}
              className="w-full"
            />
            {variantText ? <p className="text-sm text-ink-3">{variantText}</p> : null}
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-sm font-semibold tracking-tight text-ink">Requests</span>
            <Segmented
              label="Number of simulated requests"
              value={String(requests)}
              onValueChange={(value) => setRequests(Number(value))}
              options={REQUEST_CHOICES.filter((count) => count <= options.limits.max_requests).map((count) => ({
                value: String(count),
                label: formatInt(count),
              }))}
              className="self-start"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor={seedId} className="text-sm font-semibold tracking-tight text-ink">
              Seed
            </label>
            <Input
              id={seedId}
              inputMode="numeric"
              value={seed}
              onChange={(event) => setSeed(event.target.value)}
              aria-invalid={!seedValid}
              className="max-w-40"
            />
            <p className="text-sm text-ink-3">The same seed gives the same shoppers and the same result.</p>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <Button type="submit" disabled={!canRun}>
              <Play aria-hidden="true" className="size-4" />
              {run.isPending ? "Running" : "Run simulation"}
            </Button>
            {chosen.length === 0 ? <p className="text-sm text-ink-3">Choose at least one policy.</p> : null}
          </div>
        </div>
      </form>

      <div className="mt-12" aria-live="polite">
        {run.isPending ? (
          <div>
            <LoadingStatus label="Running the simulation" />
            <Skeleton className="h-8 w-2/3 max-w-md" />
            <Skeleton className="mt-6 h-80 rounded-2xl" />
          </div>
        ) : run.isError ? (
          <ErrorState error={run.error} />
        ) : run.data ? (
          <DocumentView data={run.data.data} generatedAt={run.data.generated_at} fallbackTitle="Simulator run" />
        ) : (
          <p className="text-ink-3">Nothing has been run yet. Choose policies and press Run simulation.</p>
        )}
      </div>
    </div>
  );
}

export function SimulatorView() {
  const options = useSimulatorOptions();

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <p className="text-sm font-medium text-ink-3">The Lab</p>
        <Badge tone="warning">Simulated shoppers, not real traffic</Badge>
      </div>
      <PageHeader
        title="Simulator playground"
        description="Run recommendation policies against simulated shoppers and watch reward and regret build up. The shoppers are a model fitted to the catalog with assumed behaviour: a test bench, not evidence about real people."
      />
      {options.isPending ? (
        <div className="mt-10">
          <LoadingStatus label="Loading the simulator" />
          <Skeleton className="h-72 rounded-tile" />
        </div>
      ) : options.isError ? (
        <div className="mt-10">
          <ErrorState error={options.error} onRetry={() => void options.refetch()} />
        </div>
      ) : !options.data.ready ? (
        <div className="mt-10">
          <NotGenerated what="The simulated world" />
        </div>
      ) : (
        <Controls options={options.data} />
      )}
    </div>
  );
}
