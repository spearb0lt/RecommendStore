"use client";

import { useState } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react";
import { ApiError } from "@/lib/api/client";
import { useLeaderboard } from "@/lib/api/hooks";
import type { Leaderboard, LeaderboardRow, MetricValue, Split } from "@/lib/api/types";
import { formatDateTime, formatInt, formatMetric } from "@/lib/format";
import { trainedOnLabel } from "@/lib/lab";
import { cn, titleCase } from "@/lib/utils";
import { DEFAULT_CHOICE } from "@/components/lab/lab-bar";
import { NotGenerated } from "@/components/lab/not-generated";
import { PageHeader } from "@/components/layout/page-header";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Segmented } from "@/components/ui/controls";
import { Select } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";

const SPLITS: ReadonlyArray<{ value: Split; label: string }> = [
  { value: "val", label: "Validation" },
  { value: "test", label: "Test" },
];

interface Sort {
  key: string;
  dir: "asc" | "desc";
}

const metricKey = (name: string) => `metric:${name}`;

function metricsOf(row: LeaderboardRow, slice: string): Record<string, MetricValue> {
  return slice === DEFAULT_CHOICE ? row.metrics : (row.slices[slice] ?? {});
}

function sortValue(row: LeaderboardRow, key: string, slice: string): number | string | null {
  if (key === "model") return row.model.toLowerCase();
  if (key === "family") return row.family.toLowerCase();
  if (key === "n_users") return row.n_users;
  if (key === "fit_seconds") return row.fit_seconds;
  if (key.startsWith("metric:")) return metricsOf(row, slice)[key.slice(7)]?.value ?? null;
  return null;
}

function formatSeconds(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  if (seconds < 3600) return `${(seconds / 60).toFixed(1)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

function HeaderCell({
  label,
  sortKey,
  sort,
  onSort,
  align = "right",
  mono,
  className,
}: {
  label: string;
  sortKey: string;
  sort: Sort;
  onSort: (key: string) => void;
  align?: "left" | "right";
  mono?: boolean;
  className?: string;
}) {
  const active = sort.key === sortKey;
  const Icon = !active ? ArrowUpDown : sort.dir === "asc" ? ArrowUp : ArrowDown;
  return (
    <th
      scope="col"
      aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}
      className={cn("p-0 font-medium", align === "right" ? "text-right" : "text-left", className)}
    >
      <button
        type="button"
        onClick={() => onSort(sortKey)}
        className={cn(
          "inline-flex h-11 w-full items-center gap-1.5 px-4 text-xs whitespace-nowrap hover:text-ink",
          align === "right" ? "justify-end" : "justify-start",
          active ? "text-ink" : "text-ink-3",
          mono && "font-mono",
        )}
      >
        {label}
        <Icon className={cn("size-3.5 shrink-0", active ? "opacity-100" : "opacity-50")} aria-hidden="true" />
      </button>
    </th>
  );
}

function Table({ board, slice, family }: { board: Leaderboard; slice: string; family: string }) {
  const rows = board.rows.filter((row) => family === DEFAULT_CHOICE || row.family === family);
  const metricNames = Array.from(new Set(rows.flatMap((row) => Object.keys(metricsOf(row, slice)))));
  const [sort, setSort] = useState<Sort | null>(null);
  // Default: the first metric, best (largest) first. Falls back to the model name.
  const fallback: Sort = metricNames[0] ? { key: metricKey(metricNames[0]), dir: "desc" } : { key: "model", dir: "asc" };
  const effective =
    sort && (!sort.key.startsWith("metric:") || metricNames.includes(sort.key.slice(7))) ? sort : fallback;

  const onSort = (key: string) =>
    setSort(
      effective.key === key
        ? { key, dir: effective.dir === "asc" ? "desc" : "asc" }
        : { key, dir: key === "model" || key === "family" ? "asc" : "desc" },
    );

  const sorted = [...rows].sort((a, b) => {
    const va = sortValue(a, effective.key, slice);
    const vb = sortValue(b, effective.key, slice);
    // Rows without a value always sink to the bottom, whatever the direction.
    if (va === null && vb === null) return a.model.localeCompare(b.model);
    if (va === null) return 1;
    if (vb === null) return -1;
    const order = typeof va === "string" || typeof vb === "string" ? String(va).localeCompare(String(vb)) : va - vb;
    return (effective.dir === "asc" ? order : -order) || a.model.localeCompare(b.model);
  });

  if (rows.length === 0) {
    return <EmptyState title="No models match" description="No row matches the chosen family." className="mt-6" />;
  }

  return (
    <div className="relative mt-6 overflow-x-auto rounded-2xl ring-1 ring-hairline">
      <table className="w-full text-sm">
        <caption className="sr-only">
          Offline metrics per model. Each metric is shown as its value followed by a confidence interval in square
          brackets. Column headers sort the table.
        </caption>
        <thead>
          <tr className="border-b border-hairline">
            <HeaderCell
              label="Model"
              sortKey="model"
              sort={effective}
              onSort={onSort}
              align="left"
              className="sticky left-0 z-10 bg-bg"
            />
            <HeaderCell label="Family" sortKey="family" sort={effective} onSort={onSort} align="left" />
            {metricNames.map((name) => (
              <HeaderCell key={name} label={name} sortKey={metricKey(name)} sort={effective} onSort={onSort} mono />
            ))}
            <HeaderCell label="Users" sortKey="n_users" sort={effective} onSort={onSort} />
            <HeaderCell label="Fit time" sortKey="fit_seconds" sort={effective} onSort={onSort} />
          </tr>
        </thead>
        <tbody className="divide-y divide-hairline">
          {sorted.map((row) => {
            const metrics = metricsOf(row, slice);
            return (
              <tr key={`${row.model}-${row.split}`} className="align-top">
                <th scope="row" className="sticky left-0 z-10 max-w-64 min-w-44 bg-bg px-4 py-3 text-left font-normal">
                  <span className="block font-medium break-words text-ink">{row.model}</span>
                  {row.trained_on === "simulated" ? (
                    <Badge tone="warning" className="mt-1">
                      {trainedOnLabel(row.trained_on)}
                    </Badge>
                  ) : (
                    <span className="block text-xs text-ink-3">{trainedOnLabel(row.trained_on)}</span>
                  )}
                  {row.notes ? <span className="mt-1 block text-xs text-ink-3">{row.notes}</span> : null}
                </th>
                <td className="px-4 py-3 whitespace-nowrap text-ink-2">{titleCase(row.family)}</td>
                {metricNames.map((name) => {
                  const metric = metrics[name];
                  return (
                    <td key={name} className="px-4 py-3 text-right font-mono text-xs whitespace-nowrap tabular-nums">
                      {metric ? (
                        <>
                          <span className="text-sm text-ink">{formatMetric(metric.value)}</span>
                          {metric.ci_low !== null && metric.ci_high !== null ? (
                            <span className="text-ink-3">
                              {" "}
                              [{formatMetric(metric.ci_low)}, {formatMetric(metric.ci_high)}]
                            </span>
                          ) : null}
                        </>
                      ) : (
                        <span className="text-ink-3">n/a</span>
                      )}
                    </td>
                  );
                })}
                <td className="px-4 py-3 text-right whitespace-nowrap text-ink-2 tabular-nums">{formatInt(row.n_users)}</td>
                <td className="px-4 py-3 text-right whitespace-nowrap text-ink-2 tabular-nums">
                  {row.fit_seconds !== null ? formatSeconds(row.fit_seconds) : "n/a"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function LeaderboardView() {
  const [split, setSplit] = useState<Split>("val");
  const [slice, setSlice] = useState<string>(DEFAULT_CHOICE);
  const [family, setFamily] = useState<string>(DEFAULT_CHOICE);
  const board = useLeaderboard(split);

  const rows = board.data?.rows ?? [];
  const slices = Array.from(new Set(rows.flatMap((row) => Object.keys(row.slices))));
  const families = Array.from(new Set(rows.map((row) => row.family)));
  const activeSlice = slices.includes(slice) ? slice : DEFAULT_CHOICE;
  const activeFamily = families.includes(family) ? family : DEFAULT_CHOICE;
  const notGenerated = board.error instanceof ApiError && board.error.isNotFound;

  return (
    <div>
      <PageHeader
        eyebrow="The Lab"
        title="Leaderboard"
        description="Offline metrics for every model, computed by the same scoring code that serves the store. One global temporal split; the test period is read once per model per release."
      />

      <div className="mt-8 flex flex-wrap items-center gap-3">
        <Segmented value={split} onValueChange={setSplit} options={SPLITS} label="Evaluation split" />
        <Select
          size="sm"
          aria-label="Slice"
          prefix="Slice"
          value={activeSlice}
          onValueChange={setSlice}
          options={[
            { value: DEFAULT_CHOICE, label: "All users" },
            ...slices.map((name) => ({ value: name, label: titleCase(name) })),
          ]}
          disabled={slices.length === 0}
        />
        <Select
          size="sm"
          aria-label="Family"
          prefix="Family"
          value={activeFamily}
          onValueChange={setFamily}
          options={[
            { value: DEFAULT_CHOICE, label: "All" },
            ...families.map((name) => ({ value: name, label: titleCase(name) })),
          ]}
          disabled={families.length === 0}
        />
      </div>

      {board.isPending ? (
        <>
          <LoadingStatus label="Loading the leaderboard" />
          <Skeleton className="mt-6 h-96 rounded-2xl" />
        </>
      ) : notGenerated ? (
        <div className="mt-6">
          <NotGenerated what={`The ${split === "val" ? "validation" : "test"} leaderboard`} />
        </div>
      ) : board.isError ? (
        <ErrorState error={board.error} onRetry={() => void board.refetch()} className="mt-6" />
      ) : board.data.rows.length === 0 ? (
        <EmptyState
          title="No models have been evaluated on this split"
          description={board.data.split_note || "Rows appear here once the offline evaluation has run."}
          className="mt-6"
        />
      ) : (
        <div className={cn("transition-opacity duration-150", board.isPlaceholderData && "opacity-60")}>
          <Table key={split} board={board.data} slice={activeSlice} family={activeFamily} />
          <dl className="mt-4 flex flex-col gap-1 text-sm text-ink-3">
            {board.data.split_note ? (
              <div>
                <dt className="sr-only">Split</dt>
                <dd>{board.data.split_note}</dd>
              </div>
            ) : null}
            <div className="flex flex-wrap gap-x-4">
              <dt className="sr-only">Dataset</dt>
              <dd>Dataset version {board.data.dataset_version}</dd>
              {board.data.generated_at ? <dd>Generated {formatDateTime(board.data.generated_at)}</dd> : null}
            </div>
            <div>
              <dt className="sr-only">How to read it</dt>
              <dd>
                Each cell is the metric followed by its confidence interval, for example{" "}
                <span className="font-mono text-xs">0.123 [0.118, 0.129]</span>. Rows are sorted largest first by
                default; whether larger is better depends on the metric.
              </dd>
            </div>
          </dl>
        </div>
      )}
    </div>
  );
}
