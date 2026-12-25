"use client";

import { useId, useState, type FormEvent } from "react";
import Link from "next/link";
import { GitCompareArrows } from "lucide-react";
import { ApiError } from "@/lib/api/client";
import { useCompareLists, useItem, usePolicies } from "@/lib/api/hooks";
import { SURFACES, type Bundle, type CompareParams, type CompareResponse, type RecResponse, type Surface } from "@/lib/api/types";
import { formatMetric, formatMoney, pluralize } from "@/lib/format";
import { productHref, surfaceLabel } from "@/lib/rec";
import { parseId } from "@/lib/utils";
import { PageHeader } from "@/components/layout/page-header";
import { ProductImage } from "@/components/product/product-image";
import { WhyChip } from "@/components/rec/inspector";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Field, Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";

/** Surfaces whose context is a product: the comparison needs an anchor item for these. */
const ANCHORED: ReadonlySet<Surface> = new Set<Surface>(["pdp_similar", "pdp_bundle", "atc_goes_with"]);
const K_OPTIONS = ["5", "10", "20"].map((value) => ({ value, label: `${value} items` }));

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-2xl bg-surface p-5">
      <dt className="text-sm text-ink-3">{label}</dt>
      <dd className="mt-1 text-3xl font-semibold tracking-tight tabular-nums">{value}</dd>
      {hint ? <dd className="mt-1 text-xs text-ink-3">{hint}</dd> : null}
    </div>
  );
}

function BundleRow({ bundle }: { bundle: Bundle }) {
  const items = [bundle.anchor, ...bundle.items];
  return (
    <li className="rounded-2xl bg-bg p-3">
      <p className="text-sm font-medium text-ink">{bundle.title}</p>
      <ul className="mt-2 flex gap-2">
        {items.map((item) => (
          <li key={item.id} className="w-14 shrink-0">
            <Link href={productHref(item.id)} title={item.title} className="block transition-opacity duration-150 hover:opacity-80">
              <ProductImage src={item.image} alt={item.title} className="rounded-xl" />
            </Link>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-sm text-ink-2 tabular-nums">
        {formatMoney(bundle.bundle_total)}{" "}
        {bundle.savings > 0 ? <s className="text-ink-3">{formatMoney(bundle.list_total)}</s> : null}
      </p>
      {bundle.demo_pricing_note ? <p className="mt-1 text-xs text-ink-3">{bundle.demo_pricing_note}</p> : null}
    </li>
  );
}

function ListColumn({
  side,
  rec,
  otherRanks,
  otherSide,
}: {
  side: "A" | "B";
  rec: RecResponse;
  /** item id -> 1-based rank in the other list */
  otherRanks: Map<number, number>;
  otherSide: "A" | "B";
}) {
  const headingId = useId();
  return (
    <section aria-labelledby={headingId} className="min-w-0 rounded-tile bg-surface p-4 sm:p-6">
      <div className="flex items-start gap-3">
        <span
          aria-hidden="true"
          className="flex size-9 shrink-0 items-center justify-center rounded-full bg-ink text-sm font-semibold text-bg"
        >
          {side}
        </span>
        <div className="min-w-0">
          <h2 id={headingId} className="text-xl font-semibold tracking-tight">
            <span className="sr-only">List {side}: </span>
            {rec.policy.name}
          </h2>
          <p className="font-mono text-xs break-all text-ink-3">
            {rec.policy.id} · v{rec.policy.version}
            {rec.latency_ms !== null ? ` · ${formatMetric(rec.latency_ms, 0)} ms` : ""}
          </p>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-1.5">
        <span className="text-sm text-ink-2">&ldquo;{rec.title}&rdquo;</span>
        {rec.reward_preset ? <Badge>Reward: {rec.reward_preset}</Badge> : null}
        {rec.simulated_training_data ? <Badge tone="warning">Trained on simulated data</Badge> : null}
      </div>

      {rec.items.length === 0 && rec.bundles.length === 0 ? (
        <p className="mt-6 text-sm text-ink-3">This policy returned nothing for this context.</p>
      ) : null}

      {rec.items.length > 0 ? (
        <ol className="mt-5 flex flex-col gap-1.5">
          {rec.items.map((entry, index) => {
            const other = otherRanks.get(entry.item.id);
            return (
              <li key={entry.item.id} className="relative flex items-center gap-3 rounded-2xl bg-bg p-2.5">
                <span className="w-6 shrink-0 text-center font-mono text-xs text-ink-3 tabular-nums">{index + 1}</span>
                <div className="w-14 shrink-0">
                  <ProductImage src={entry.item.image} alt="" className="rounded-xl" />
                </div>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs text-ink-3">{entry.item.brand}</p>
                  <p className="line-clamp-2 text-sm font-medium text-ink">
                    <Link href={productHref(entry.item.id)} className="underline-offset-4 hover:underline">
                      {entry.item.title}
                    </Link>
                  </p>
                  <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className="text-sm text-ink-2 tabular-nums">{formatMoney(entry.item.price)}</span>
                    {other !== undefined ? (
                      <Badge tone="info">
                        Also #{other} in {otherSide}
                      </Badge>
                    ) : null}
                    {entry.item.is_new ? <Badge>New</Badge> : null}
                  </div>
                </div>
                {entry.trace ? <WhyChip trace={entry.trace} title={entry.item.title} className="shrink-0" /> : null}
              </li>
            );
          })}
        </ol>
      ) : null}

      {rec.bundles.length > 0 ? (
        <div className="mt-5">
          <p className="text-xs font-medium text-ink-3">{pluralize(rec.bundles.length, "bundle")}</p>
          <ul className="mt-2 flex flex-col gap-1.5">
            {rec.bundles.map((bundle) => (
              <BundleRow key={bundle.bundle_id} bundle={bundle} />
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}

function ranks(rec: RecResponse): Map<number, number> {
  return new Map(rec.items.map((entry, index) => [entry.item.id, index + 1]));
}

function Results({ data, k }: { data: CompareResponse; k: number }) {
  const ranksA = ranks(data.a);
  const ranksB = ranks(data.b);
  const shared = [...ranksA.keys()].filter((id) => ranksB.has(id)).length;
  const metricNames = Array.from(new Set([...Object.keys(data.metrics_a), ...Object.keys(data.metrics_b)]));
  const hasTrace = [...data.a.items, ...data.b.items].some((entry) => entry.trace);

  return (
    <div className="mt-10">
      <dl className="grid gap-3 sm:grid-cols-3">
        <Stat
          label="Items in both lists"
          value={`${shared}`}
          hint={`Counted here from the two lists (${data.a.items.length} and ${data.b.items.length} items)`}
        />
        <Stat label={`Overlap at ${k}`} value={formatMetric(data.overlap_at_k)} hint="As reported by the API" />
        <Stat label="Jaccard similarity" value={formatMetric(data.jaccard)} hint="Shared items over all distinct items" />
      </dl>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <ListColumn side="A" rec={data.a} otherRanks={ranksB} otherSide="B" />
        <ListColumn side="B" rec={data.b} otherRanks={ranksA} otherSide="A" />
      </div>

      {hasTrace ? null : (
        <p className="mt-3 text-sm text-ink-3">
          Turn the inspector on in the Lab bar to get a &ldquo;why?&rdquo; trace for every item in both lists.
        </p>
      )}

      <section aria-labelledby="list-metrics" className="mt-12">
        <h2 id="list-metrics" className="text-2xl">
          Per-list metrics
        </h2>
        {metricNames.length === 0 ? (
          <p className="mt-3 text-ink-3">The API returned no per-list metrics for this comparison.</p>
        ) : (
          <div className="relative mt-5 overflow-x-auto rounded-2xl ring-1 ring-hairline">
            <table className="w-full min-w-96 text-sm">
              <thead>
                <tr className="border-b border-hairline text-left text-xs text-ink-3">
                  <th scope="col" className="px-4 py-3 font-medium">
                    Metric
                  </th>
                  <th scope="col" className="px-4 py-3 text-right font-medium">
                    A · {data.a.policy.name}
                  </th>
                  <th scope="col" className="px-4 py-3 text-right font-medium">
                    B · {data.b.policy.name}
                  </th>
                  <th scope="col" className="px-4 py-3 text-right font-medium">
                    B minus A
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {metricNames.map((name) => {
                  const a = data.metrics_a[name];
                  const b = data.metrics_b[name];
                  const delta = a !== undefined && b !== undefined ? b - a : null;
                  return (
                    <tr key={name}>
                      <th scope="row" className="px-4 py-3 text-left font-mono text-xs font-normal text-ink-2">
                        {name}
                      </th>
                      <td className="px-4 py-3 text-right tabular-nums">{a !== undefined ? formatMetric(a) : "n/a"}</td>
                      <td className="px-4 py-3 text-right tabular-nums">{b !== undefined ? formatMetric(b) : "n/a"}</td>
                      <td className="px-4 py-3 text-right text-ink-2 tabular-nums">
                        {delta === null ? "n/a" : `${delta > 0 ? "+" : ""}${formatMetric(delta)}`}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export function CompareListsView() {
  const policies = usePolicies();
  const surfaceId = useId();
  const aId = useId();
  const bId = useId();
  const kId = useId();
  const itemFieldId = useId();

  const [surface, setSurface] = useState<Surface>("home_for_you");
  const [policyA, setPolicyA] = useState<string | undefined>(undefined);
  const [policyB, setPolicyB] = useState<string | undefined>(undefined);
  const [itemText, setItemText] = useState("");
  const [k, setK] = useState("10");
  const [submitted, setSubmitted] = useState<CompareParams | null>(null);

  // Any policy can serve any surface (a surface only fixes the seed and what is eligible), so every
  // policy is offered. The ones registered for this surface are listed first.
  const candidates = [...(policies.data?.policies ?? [])].sort(
    (a, b) => Number(b.surfaces.includes(surface)) - Number(a.surfaces.includes(surface)),
  );
  const usable = candidates.filter((policy) => policy.available);
  const defaultId = policies.data?.defaults[surface];
  const has = (id: string | undefined) => (id ? usable.some((policy) => policy.id === id) : false);
  // Until a choice is made: A is the surface default, B is the first other policy.
  const chosenA = has(policyA) ? policyA : has(defaultId) ? defaultId : usable[0]?.id;
  const chosenB = has(policyB) ? policyB : usable.find((policy) => policy.id !== chosenA)?.id;

  const itemId = parseId(itemText.trim());
  const needsItem = ANCHORED.has(surface);
  const itemInvalid = itemText.trim() !== "" && itemId === null;
  const anchor = useItem(itemId);
  const anchorMissing = anchor.error instanceof ApiError && anchor.error.isNotFound;

  const canCompare = Boolean(chosenA && chosenB) && !itemInvalid && (!needsItem || itemId !== null);
  const result = useCompareLists(submitted);

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!canCompare || !chosenA || !chosenB) return;
    setSubmitted({
      surface,
      policy_a: chosenA,
      policy_b: chosenB,
      k: Number(k),
      ...(itemId !== null ? { item_id: itemId } : {}),
    });
  };

  const policyOptions = candidates.map((policy) => ({
    value: policy.id,
    label: policy.name,
    hint: !policy.available
      ? "Not loaded on this deployment"
      : policy.id === defaultId
        ? "Default for this surface"
        : policy.family,
    disabled: !policy.available,
  }));

  return (
    <div>
      <PageHeader
        eyebrow="The Lab"
        title="Side by side"
        description="The same visitor and the same context, answered by two policies. Use it to see what a model change actually does to a list before trusting a metric."
      />

      {policies.isPending ? (
        <>
          <LoadingStatus label="Loading policies" />
          <Skeleton className="mt-8 h-56 rounded-tile" />
        </>
      ) : policies.isError ? (
        <ErrorState error={policies.error} onRetry={() => void policies.refetch()} className="mt-6" />
      ) : (
        <form onSubmit={onSubmit} className="mt-8 rounded-tile bg-surface p-5 sm:p-7">
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <div className="flex min-w-0 flex-col gap-1.5">
              <span id={surfaceId} className="text-sm font-medium text-ink">
                Surface
              </span>
              <Select
                aria-labelledby={surfaceId}
                value={surface}
                onValueChange={(value) => setSurface(value as Surface)}
                options={SURFACES.map((entry) => ({ value: entry, label: surfaceLabel(entry) }))}
                className="w-full"
              />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5">
              <span id={aId} className="text-sm font-medium text-ink">
                Policy A
              </span>
              <Select
                aria-labelledby={aId}
                value={chosenA}
                onValueChange={setPolicyA}
                placeholder="Choose a policy"
                options={policyOptions}
                className="w-full"
                disabled={usable.length === 0}
              />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5">
              <span id={bId} className="text-sm font-medium text-ink">
                Policy B
              </span>
              <Select
                aria-labelledby={bId}
                value={chosenB}
                onValueChange={setPolicyB}
                placeholder="Choose a policy"
                options={policyOptions}
                className="w-full"
                disabled={usable.length === 0}
              />
            </div>
            <div className="flex min-w-0 flex-col gap-1.5">
              <span id={kId} className="text-sm font-medium text-ink">
                List length
              </span>
              <Select aria-labelledby={kId} value={k} onValueChange={setK} options={K_OPTIONS} className="w-full" />
            </div>
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Field
              id={itemFieldId}
              label={needsItem ? "Anchor item ID (required)" : "Anchor item ID (optional)"}
              hint="The number at the end of a product page address, for example /p/1234."
              error={
                itemInvalid
                  ? "Enter a whole number."
                  : anchorMissing
                    ? "No product has this ID."
                    : null
              }
              className="sm:col-span-2 xl:col-span-2"
            >
              <Input
                id={itemFieldId}
                inputMode="numeric"
                autoComplete="off"
                value={itemText}
                onChange={(event) => setItemText(event.target.value)}
                aria-invalid={itemInvalid || anchorMissing || undefined}
                aria-describedby={itemInvalid || anchorMissing ? `${itemFieldId}-error` : `${itemFieldId}-hint`}
                required={needsItem}
              />
            </Field>
            {anchor.data ? (
              <div className="flex min-w-0 items-center gap-3 self-end rounded-2xl bg-bg p-2.5 sm:col-span-2">
                <div className="w-12 shrink-0">
                  <ProductImage src={anchor.data.image} alt="" className="rounded-xl" />
                </div>
                <p className="line-clamp-2 min-w-0 text-sm text-ink">{anchor.data.title}</p>
              </div>
            ) : null}
          </div>

          <div className="mt-6 flex flex-wrap items-center gap-x-4 gap-y-2">
            <Button type="submit" disabled={!canCompare}>
              Compare
            </Button>
            {usable.length < 2 ? (
              <p className="text-sm text-ink-3">
                {usable.length === 0
                  ? "No policy is loaded on this deployment."
                  : "Only one policy is loaded on this deployment, so there is nothing to compare it with."}
              </p>
            ) : chosenA === chosenB ? (
              <p className="text-sm text-ink-3">
                A and B are the same policy. The lists can still differ, because exploration is never switched off.
              </p>
            ) : needsItem && itemId === null ? (
              <p className="text-sm text-ink-3">This surface recommends around a product, so it needs an anchor item.</p>
            ) : null}
          </div>
        </form>
      )}

      <div aria-live="polite">
        {submitted === null ? (
          policies.isSuccess ? (
            <EmptyState
              icon={<GitCompareArrows aria-hidden="true" />}
              title="Pick two policies and compare"
              description="Both lists are requested for your current identity, including a persona if you are shopping as one."
              className="mt-6"
            />
          ) : null
        ) : result.isPending ? (
          <div className="mt-10">
            <LoadingStatus label="Loading both lists" />
            <div className="grid gap-3 sm:grid-cols-3">
              {Array.from({ length: 3 }, (_, index) => (
                <Skeleton key={index} className="h-28 rounded-2xl" />
              ))}
            </div>
            <div className="mt-4 grid gap-4 lg:grid-cols-2">
              <Skeleton className="h-[32rem] rounded-tile" />
              <Skeleton className="h-[32rem] rounded-tile" />
            </div>
          </div>
        ) : result.isError ? (
          <ErrorState error={result.error} onRetry={() => void result.refetch()} className="mt-6" />
        ) : (
          <Results data={result.data} k={submitted.k ?? Number(k)} />
        )}
      </div>
    </div>
  );
}
