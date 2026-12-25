"use client";

/**
 * Charts for the Lab documents, drawn with Recharts.
 *
 * House rules (see README "Charts"):
 *  - Series take the validated categorical palette in fixed order (`--viz-1` .. `--viz-8`);
 *    a ninth series folds into a neutral "other" colour instead of inventing a hue.
 *  - Marks stay thin: 2px lines, bars capped at 24px with a rounded data end, a faint band.
 *  - Text never wears a series colour; a legend names every series when there are two or more.
 *  - Every chart has a tooltip and a "Show data" table, so no value depends on colour or hover.
 */
import { useId, useState, type ReactNode } from "react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  ErrorBar,
  LabelList,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { formatCompact, formatMetric } from "@/lib/format";
import { cn } from "@/lib/utils";

const PALETTE = [
  "var(--viz-1)",
  "var(--viz-2)",
  "var(--viz-3)",
  "var(--viz-4)",
  "var(--viz-5)",
  "var(--viz-6)",
  "var(--viz-7)",
  "var(--viz-8)",
];
const OTHER = "var(--viz-other)";
const seriesColor = (index: number) => PALETTE[index] ?? OTHER;

/** Scatter plots compare every pair of groups, so only the first three hues are safe together. */
const SCATTER_GROUP_LIMIT = 3;

const AXIS_TICK = { fontSize: 12 };
const AXIS_LINE = { stroke: "var(--viz-axis)" };

function formatTick(value: unknown): string {
  if (typeof value !== "number") return String(value ?? "");
  const magnitude = Math.abs(value);
  if (magnitude >= 10_000) return formatCompact(value);
  if (Number.isInteger(value)) return String(value);
  if (magnitude >= 100) return value.toFixed(0);
  if (magnitude >= 1) return String(Number(value.toFixed(2)));
  return String(Number(value.toPrecision(3)));
}

function formatValue(value: unknown): string {
  if (typeof value === "number") return formatMetric(value);
  if (Array.isArray(value)) return value.map((entry) => formatValue(entry)).join(" – ");
  return value === null || value === undefined ? "n/a" : String(value);
}

// ----------------------------------------------------------------------------------------------
// shared frame: title, legend, plot, data table
// ----------------------------------------------------------------------------------------------

interface LegendEntry {
  name: string;
  color: string;
  mark: "line" | "bar" | "dot";
}

function Legend({ entries }: { entries: LegendEntry[] }) {
  if (entries.length < 2) return null;
  return (
    <ul className="mb-3 flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-ink-2">
      {entries.map((entry) => (
        <li key={entry.name} className="flex items-center gap-1.5">
          <span
            aria-hidden="true"
            className={cn(
              "inline-block shrink-0",
              entry.mark === "line" ? "h-0.5 w-4 rounded-full" : entry.mark === "bar" ? "size-2.5 rounded-[3px]" : "size-2.5 rounded-full",
            )}
            style={{ background: entry.color }}
          />
          {entry.name}
        </li>
      ))}
    </ul>
  );
}

export interface DataTable {
  columns: string[];
  rows: Array<Array<string>>;
}

function ChartFrame({
  title,
  description,
  legend,
  table,
  height,
  children,
}: {
  title?: string;
  /** One sentence for screen readers describing what the chart plots. */
  description: string;
  legend: LegendEntry[];
  table: DataTable;
  height: number;
  children: ReactNode;
}) {
  const [showTable, setShowTable] = useState(false);
  const tableId = useId();
  return (
    <figure className="min-w-0 rounded-tile bg-surface p-5 sm:p-6">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
        <figcaption className="min-w-0 text-base font-semibold tracking-tight text-ink">
          {title ?? <span className="sr-only">{description}</span>}
        </figcaption>
        <button
          type="button"
          aria-expanded={showTable}
          aria-controls={tableId}
          onClick={() => setShowTable((value) => !value)}
          className="shrink-0 rounded-sm text-xs font-medium text-ink-2 underline underline-offset-4 hover:text-ink"
        >
          {showTable ? "Hide data" : "Show data"}
        </button>
      </div>
      <Legend entries={legend} />
      <div className="viz-root w-full" style={{ height }} role="img" aria-label={description}>
        {children}
      </div>
      <div id={tableId} hidden={!showTable} className="relative mt-4 max-h-80 overflow-auto rounded-control bg-bg ring-1 ring-hairline">
        {showTable ? (
          <table className="w-full text-left text-xs">
            <caption className="sr-only">{description}</caption>
            <thead className="sticky top-0 bg-bg">
              <tr>
                {table.columns.map((column, index) => (
                  <th key={`${column}-${index}`} scope="col" className="px-3 py-2 font-medium whitespace-nowrap text-ink-2">
                    {column}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline font-mono tabular-nums">
              {table.rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex} className="px-3 py-1.5 whitespace-nowrap text-ink">
                      {cell}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
      </div>
    </figure>
  );
}

// ----------------------------------------------------------------------------------------------
// tooltip
// ----------------------------------------------------------------------------------------------

interface TooltipEntry {
  name?: unknown;
  value?: unknown;
  color?: string;
  dataKey?: unknown;
  payload?: unknown;
}

function TooltipCard({ heading, rows }: { heading?: string; rows: Array<{ key: string; color?: string; name: string; value: string }> }) {
  if (rows.length === 0) return null;
  return (
    <div className="rounded-control bg-bg px-3 py-2 text-xs shadow-pop ring-1 ring-hairline">
      {heading ? <p className="mb-1 text-ink-3">{heading}</p> : null}
      <ul className="flex flex-col gap-1">
        {rows.map((row) => (
          <li key={row.key} className="flex items-center gap-2">
            {row.color ? (
              <span aria-hidden="true" className="h-0.5 w-3 shrink-0 rounded-full" style={{ background: row.color }} />
            ) : null}
            <span className="font-mono font-medium text-ink tabular-nums">{row.value}</span>
            <span className="text-ink-3">{row.name}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** One readout for every series at the hovered position: value first, name second. */
function seriesTooltip(xLabel: string | undefined, bandFor: (dataKey: string, row: unknown) => string | null) {
  return function renderSeriesTooltip({
    active,
    payload,
    label,
  }: {
    active?: boolean;
    payload?: ReadonlyArray<TooltipEntry>;
    label?: unknown;
  }) {
    if (!active || !payload) return null;
    const rows = payload
      .filter((entry) => typeof entry.dataKey === "string" && entry.dataKey.startsWith("s") && entry.value !== undefined)
      .map((entry) => {
        const dataKey = entry.dataKey as string;
        const band = bandFor(dataKey, entry.payload);
        return {
          key: dataKey,
          color: entry.color,
          name: String(entry.name ?? ""),
          value: band ? `${formatValue(entry.value)} [${band}]` : formatValue(entry.value),
        };
      });
    const heading = `${xLabel ? `${xLabel}: ` : ""}${typeof label === "number" ? formatTick(label) : String(label ?? "")}`;
    return <TooltipCard heading={heading} rows={rows} />;
  };
}

// ----------------------------------------------------------------------------------------------
// line chart with optional confidence band
// ----------------------------------------------------------------------------------------------

export interface LineSeries {
  name: string;
  points: Array<[number | string, number]>;
  band?: Array<[number | string, number, number]>;
}

export function LineChartBlock({
  title,
  xLabel,
  yLabel,
  series,
  logX,
  reference,
}: {
  title?: string;
  xLabel?: string;
  yLabel?: string;
  series: LineSeries[];
  logX?: boolean;
  reference?: { y: number; label?: string } | null;
}) {
  const numericX = series.every((entry) => entry.points.every(([x]) => typeof x === "number"));
  const useLog = !!logX && numericX;

  // One row per x value, with a column per series (`s0`, `s1`, ...) and per band (`b0`, ...).
  const byX = new Map<number | string, Record<string, unknown>>();
  const rowFor = (x: number | string) => {
    let row = byX.get(x);
    if (!row) {
      row = { x };
      byX.set(x, row);
    }
    return row;
  };
  series.forEach((entry, index) => {
    for (const [x, y] of entry.points) {
      if (useLog && (typeof x !== "number" || x <= 0)) continue;
      rowFor(x)[`s${index}`] = y;
    }
    for (const [x, low, high] of entry.band ?? []) {
      if (useLog && (typeof x !== "number" || x <= 0)) continue;
      rowFor(x)[`b${index}`] = [low, high];
    }
  });
  const rows = [...byX.values()];
  if (numericX) rows.sort((a, b) => (a.x as number) - (b.x as number));

  const sparse = rows.length <= 30;
  const renderTooltip = seriesTooltip(xLabel, (dataKey, row) => {
    const band = (row as Record<string, unknown> | undefined)?.[`b${dataKey.slice(1)}`];
    return Array.isArray(band) ? `${formatValue(band[0])}, ${formatValue(band[1])}` : null;
  });

  const table: DataTable = {
    columns: [xLabel ?? "x", ...series.flatMap((entry) => (entry.band ? [entry.name, `${entry.name} interval`] : [entry.name]))],
    rows: rows.map((row) => [
      formatTick(row.x),
      ...series.flatMap((entry, index) => {
        const value = row[`s${index}`];
        const band = row[`b${index}`];
        const cells = [value === undefined ? "" : formatValue(value)];
        if (entry.band) cells.push(Array.isArray(band) ? `[${formatValue(band[0])}, ${formatValue(band[1])}]` : "");
        return cells;
      }),
    ]),
  };

  const description = `Line chart${title ? `: ${title}` : ""}. ${yLabel ?? "Value"} by ${xLabel ?? "x"} for ${series
    .map((entry) => entry.name)
    .join(", ")}.`;

  return (
    <ChartFrame
      title={title}
      description={description}
      legend={series.map((entry, index) => ({ name: entry.name, color: seriesColor(index), mark: "line" }))}
      table={table}
      height={320}
    >
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: xLabel ? 22 : 4, left: 4 }}>
          <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
          <XAxis
            dataKey="x"
            type={numericX ? "number" : "category"}
            scale={useLog ? "log" : "auto"}
            domain={numericX ? ["dataMin", "dataMax"] : undefined}
            allowDataOverflow={useLog}
            tick={AXIS_TICK}
            tickFormatter={formatTick}
            tickLine={false}
            axisLine={AXIS_LINE}
            minTickGap={24}
            label={xLabel ? { value: xLabel, position: "insideBottom", offset: -14, fontSize: 12 } : undefined}
          />
          <YAxis
            type="number"
            domain={["auto", "auto"]}
            tick={AXIS_TICK}
            tickFormatter={formatTick}
            tickLine={false}
            axisLine={false}
            width={yLabel ? 62 : 48}
            label={
              yLabel
                ? { value: yLabel, angle: -90, position: "insideLeft", offset: 10, fontSize: 12, style: { textAnchor: "middle" } }
                : undefined
            }
          />
          <Tooltip content={renderTooltip} cursor={{ stroke: "var(--viz-axis)", strokeWidth: 1 }} isAnimationActive={false} />
          {series.map((entry, index) =>
            entry.band ? (
              <Area
                key={`band-${index}`}
                dataKey={`b${index}`}
                type="linear"
                stroke="none"
                fill={seriesColor(index)}
                fillOpacity={0.12}
                connectNulls
                activeDot={false}
                isAnimationActive={false}
                legendType="none"
                tooltipType="none"
              />
            ) : null,
          )}
          {reference ? (
            <ReferenceLine
              y={reference.y}
              stroke="var(--ink-3)"
              strokeWidth={1.5}
              strokeDasharray="6 4"
              label={{
                value: `${reference.label ?? "Reference"} ${formatValue(reference.y)}`,
                position: "insideTopRight",
                fontSize: 12,
              }}
            />
          ) : null}
          {series.map((entry, index) => (
            <Line
              key={`line-${index}`}
              dataKey={`s${index}`}
              name={entry.name}
              type="linear"
              stroke={seriesColor(index)}
              strokeWidth={2}
              strokeLinecap="round"
              strokeLinejoin="round"
              dot={sparse ? { r: 3, fill: seriesColor(index), stroke: "var(--surface)", strokeWidth: 1.5 } : false}
              activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2 }}
              connectNulls
              isAnimationActive={false}
            />
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ----------------------------------------------------------------------------------------------
// grouped bar chart with optional error bars
// ----------------------------------------------------------------------------------------------

export interface BarSeries {
  name: string;
  /** One value per category; null where a series has no value. */
  values: Array<number | null>;
  /** Absolute lower and upper bounds per category. */
  errors?: Array<[number, number] | null>;
}

export function BarChartBlock({
  title,
  xLabel,
  yLabel,
  categories,
  series,
  horizontal,
}: {
  title?: string;
  xLabel?: string;
  yLabel?: string;
  categories: string[];
  series: BarSeries[];
  horizontal?: boolean;
}) {
  const rows = categories.map((category, categoryIndex) => {
    const row: Record<string, unknown> = { category };
    series.forEach((entry, index) => {
      const value = entry.values[categoryIndex];
      if (typeof value !== "number") return;
      row[`s${index}`] = value;
      const bounds = entry.errors?.[categoryIndex];
      if (bounds) {
        row[`r${index}`] = bounds;
        // Recharts wants the distance below and above the value, not the bounds themselves.
        row[`e${index}`] = [Math.max(0, value - bounds[0]), Math.max(0, bounds[1] - value)];
      }
    });
    return row;
  });

  const renderTooltip = seriesTooltip(undefined, (dataKey, row) => {
    const bounds = (row as Record<string, unknown> | undefined)?.[`r${dataKey.slice(1)}`];
    return Array.isArray(bounds) ? `${formatValue(bounds[0])}, ${formatValue(bounds[1])}` : null;
  });

  const table: DataTable = {
    columns: [xLabel ?? "Category", ...series.flatMap((entry) => (entry.errors ? [entry.name, `${entry.name} interval`] : [entry.name]))],
    rows: rows.map((row) => [
      String(row.category),
      ...series.flatMap((entry, index) => {
        const value = row[`s${index}`];
        const bounds = row[`r${index}`];
        const cells = [value === undefined ? "" : formatValue(value)];
        if (entry.errors) cells.push(Array.isArray(bounds) ? `[${formatValue(bounds[0])}, ${formatValue(bounds[1])}]` : "");
        return cells;
      }),
    ]),
  };

  const height = horizontal ? Math.max(220, categories.length * (series.length * 26 + 18) + 64) : 320;
  const longestCategory = Math.max(0, ...categories.map((category) => category.length));
  const description = `Bar chart${title ? `: ${title}` : ""}. ${yLabel ?? "Value"} by category for ${series
    .map((entry) => entry.name)
    .join(", ")}.`;
  const valueAxisLabel = yLabel;

  return (
    <ChartFrame
      title={title}
      description={description}
      legend={series.map((entry, index) => ({ name: entry.name, color: seriesColor(index), mark: "bar" }))}
      table={table}
      height={height}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={rows}
          layout={horizontal ? "vertical" : "horizontal"}
          barGap={2}
          barCategoryGap="22%"
          margin={{ top: 8, right: 16, bottom: (horizontal ? valueAxisLabel : xLabel) ? 22 : 4, left: 4 }}
        >
          <CartesianGrid vertical={!!horizontal} horizontal={!horizontal} stroke="var(--viz-grid)" />
          {horizontal ? (
            <>
              <XAxis
                type="number"
                tick={AXIS_TICK}
                tickFormatter={formatTick}
                tickLine={false}
                axisLine={false}
                label={valueAxisLabel ? { value: valueAxisLabel, position: "insideBottom", offset: -14, fontSize: 12 } : undefined}
              />
              <YAxis
                type="category"
                dataKey="category"
                tick={AXIS_TICK}
                tickLine={false}
                axisLine={AXIS_LINE}
                width={Math.min(180, Math.max(64, longestCategory * 7))}
              />
            </>
          ) : (
            <>
              <XAxis
                type="category"
                dataKey="category"
                tick={AXIS_TICK}
                tickLine={false}
                axisLine={AXIS_LINE}
                interval="preserveStartEnd"
                minTickGap={8}
                label={xLabel ? { value: xLabel, position: "insideBottom", offset: -14, fontSize: 12 } : undefined}
              />
              <YAxis
                type="number"
                tick={AXIS_TICK}
                tickFormatter={formatTick}
                tickLine={false}
                axisLine={false}
                width={valueAxisLabel ? 62 : 48}
                label={
                  valueAxisLabel
                    ? {
                        value: valueAxisLabel,
                        angle: -90,
                        position: "insideLeft",
                        offset: 10,
                        fontSize: 12,
                        style: { textAnchor: "middle" },
                      }
                    : undefined
                }
              />
            </>
          )}
          <Tooltip content={renderTooltip} cursor={{ fill: "var(--surface-2)" }} isAnimationActive={false} />
          {series.map((entry, index) => (
            <Bar
              key={index}
              dataKey={`s${index}`}
              name={entry.name}
              fill={seriesColor(index)}
              maxBarSize={24}
              radius={horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0]}
              isAnimationActive={false}
            >
              {entry.errors ? (
                <ErrorBar
                  dataKey={`e${index}`}
                  direction={horizontal ? "x" : "y"}
                  width={5}
                  stroke="var(--ink-2)"
                  strokeWidth={1.5}
                  isAnimationActive={false}
                />
              ) : null}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}

// ----------------------------------------------------------------------------------------------
// scatter plot
// ----------------------------------------------------------------------------------------------

export interface ScatterPoint {
  x: number;
  y: number;
  label?: string;
  group?: string;
}

export function ScatterChartBlock({
  title,
  xLabel,
  yLabel,
  points,
}: {
  title?: string;
  xLabel?: string;
  yLabel?: string;
  points: ScatterPoint[];
}) {
  // Groups keep their colour in order of first appearance; past the limit they share "Other".
  const order: string[] = [];
  for (const point of points) {
    const group = point.group ?? "";
    if (!order.includes(group)) order.push(group);
  }
  const named = order.filter((group) => group !== "");
  const coloured = named.slice(0, SCATTER_GROUP_LIMIT);
  const groups: Array<{ name: string; color: string; points: ScatterPoint[] }> = coloured.map((group, index) => ({
    name: group,
    color: seriesColor(index),
    points: points.filter((point) => point.group === group),
  }));
  const rest = points.filter((point) => !point.group || !coloured.includes(point.group));
  if (rest.length > 0) {
    groups.push({
      name: named.length === 0 ? (title ?? "Points") : "Other",
      color: named.length === 0 ? seriesColor(0) : OTHER,
      points: rest,
    });
  }
  const labelPoints = points.length <= 12 && points.some((point) => point.label);

  const renderPointTooltip = ({ active, payload }: { active?: boolean; payload?: ReadonlyArray<TooltipEntry> }) => {
    const point = active ? (payload?.[0]?.payload as ScatterPoint | undefined) : undefined;
    if (!point) return null;
    return (
      <TooltipCard
        heading={[point.label, point.group].filter(Boolean).join(" · ") || undefined}
        rows={[
          { key: "x", name: xLabel ?? "x", value: formatValue(point.x) },
          { key: "y", name: yLabel ?? "y", value: formatValue(point.y) },
        ]}
      />
    );
  };

  const table: DataTable = {
    columns: ["Label", "Group", xLabel ?? "x", yLabel ?? "y"],
    rows: points.map((point) => [point.label ?? "", point.group ?? "", formatValue(point.x), formatValue(point.y)]),
  };
  const description = `Scatter plot${title ? `: ${title}` : ""}. ${yLabel ?? "y"} against ${xLabel ?? "x"}, ${points.length} points.`;

  return (
    <ChartFrame
      title={title}
      description={description}
      legend={named.length > 0 ? groups.map((group) => ({ name: group.name, color: group.color, mark: "dot" })) : []}
      table={table}
      height={340}
    >
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 16, right: 20, bottom: xLabel ? 22 : 4, left: 4 }}>
          <CartesianGrid stroke="var(--viz-grid)" />
          <XAxis
            type="number"
            dataKey="x"
            name={xLabel}
            domain={["auto", "auto"]}
            tick={AXIS_TICK}
            tickFormatter={formatTick}
            tickLine={false}
            axisLine={AXIS_LINE}
            label={xLabel ? { value: xLabel, position: "insideBottom", offset: -14, fontSize: 12 } : undefined}
          />
          <YAxis
            type="number"
            dataKey="y"
            name={yLabel}
            domain={["auto", "auto"]}
            tick={AXIS_TICK}
            tickFormatter={formatTick}
            tickLine={false}
            axisLine={false}
            width={yLabel ? 62 : 48}
            label={
              yLabel
                ? { value: yLabel, angle: -90, position: "insideLeft", offset: 10, fontSize: 12, style: { textAnchor: "middle" } }
                : undefined
            }
          />
          {/* A fixed mark area of 80 gives a radius of about 5px, above the 8px minimum diameter. */}
          <ZAxis range={[80, 80]} />
          <Tooltip content={renderPointTooltip} cursor={{ stroke: "var(--viz-axis)", strokeDasharray: "3 3" }} isAnimationActive={false} />
          {groups.map((group) => (
            <Scatter
              key={group.name}
              name={group.name}
              data={group.points}
              fill={group.color}
              stroke="var(--surface)"
              strokeWidth={2}
              isAnimationActive={false}
            >
              {labelPoints ? <LabelList dataKey="label" position="top" offset={8} fontSize={11} fill="var(--ink-2)" /> : null}
            </Scatter>
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
