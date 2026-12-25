"use client";

/**
 * Renders the generic Lab document format described in `docs/lab-documents.md`.
 *
 * The payload is free-form JSON written by the Python side, so nothing is trusted: every field
 * is checked before use, a malformed block is skipped, and an unknown block type is skipped
 * silently so the format can grow without breaking this build.
 */
import type { ReactNode } from "react";
import { CircleAlert, CircleCheck, Info, TriangleAlert } from "lucide-react";
import { useItemsById } from "@/lib/api/hooks";
import type { ItemDetail } from "@/lib/api/types";
import { formatCi, formatDateTime, formatInt, formatMetric, formatMoney, formatPercent } from "@/lib/format";
import { cn } from "@/lib/utils";
import { ItemRail } from "@/components/product/item-rail";
import { Badge, isTone, type Tone } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import {
  BarChartBlock,
  LineChartBlock,
  ScatterChartBlock,
  type BarSeries,
  type LineSeries,
  type ScatterPoint,
} from "./charts";

type Json = Record<string, unknown>;

const isRecord = (value: unknown): value is Json => typeof value === "object" && value !== null && !Array.isArray(value);
const asString = (value: unknown): string | undefined =>
  typeof value === "string" ? value : typeof value === "number" ? String(value) : undefined;
const asNumber = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;
const asArray = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);
const asTone = (value: unknown): Tone => (isTone(value) ? value : "neutral");

/** Plain prose: paragraphs are separated by blank lines; no markdown. */
function Paragraphs({ text, className }: { text: string; className?: string }) {
  const paragraphs = text
    .split(/\n\s*\n/)
    .map((paragraph) => paragraph.trim())
    .filter(Boolean);
  return (
    <div className={cn("flex max-w-prose flex-col gap-3", className)}>
      {paragraphs.map((paragraph, index) => (
        <p key={index} className="whitespace-pre-line">
          {paragraph}
        </p>
      ))}
    </div>
  );
}

// ----------------------------------------------------------------------------------------------
// cell formatting (shared by tables, cards and key-value lists)
// ----------------------------------------------------------------------------------------------

export type CellFormat = "number" | "percent" | "currency" | "integer" | "text" | "ci";

/** `{value, ci_low, ci_high}` is shown as `0.123 [0.118, 0.129]`. */
function formatCiCell(value: unknown): string {
  if (isRecord(value)) {
    const point = asNumber(value.value);
    if (point === undefined) return "";
    return formatCi(point, asNumber(value.ci_low) ?? null, asNumber(value.ci_high) ?? null);
  }
  const point = asNumber(value);
  return point === undefined ? (asString(value) ?? "") : formatMetric(point);
}

export function formatCell(value: unknown, format?: string): string {
  if (value === null || value === undefined) return "";
  if (format === "ci" || (isRecord(value) && "value" in value)) return formatCiCell(value);
  const number = asNumber(value);
  if (number !== undefined) {
    switch (format) {
      case "percent":
        return formatPercent(number);
      case "currency":
        return formatMoney(number);
      case "integer":
        return formatInt(Math.round(number));
      case "text":
        return String(number);
      default:
        return formatMetric(number);
    }
  }
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

const NUMERIC_FORMATS = new Set(["number", "percent", "currency", "integer", "ci"]);

// ----------------------------------------------------------------------------------------------
// blocks
// ----------------------------------------------------------------------------------------------

const TONE_ICON: Record<Tone, typeof Info> = {
  neutral: Info,
  info: Info,
  warning: TriangleAlert,
  success: CircleCheck,
  danger: CircleAlert,
};

const TONE_TEXT: Record<Tone, string> = {
  neutral: "text-ink-3",
  info: "text-accent",
  warning: "text-warning",
  success: "text-success",
  danger: "text-sale",
};

function CardsBlock({ block }: { block: Json }) {
  const items = asArray(block.items).filter(isRecord);
  if (items.length === 0) return null;
  return (
    <dl className="grid grid-cols-2 gap-3 md:grid-cols-3 md:gap-4 xl:grid-cols-4">
      {items.map((item, index) => {
        const tone = asTone(item.tone);
        const Icon = TONE_ICON[tone];
        return (
          <div key={index} className="flex flex-col rounded-tile bg-surface p-5">
            <dt className="text-sm text-ink-2">{asString(item.label) ?? ""}</dt>
            <dd className="mt-2 text-2xl font-semibold tracking-tight break-words text-ink">{formatCell(item.value)}</dd>
            {asString(item.hint) ? (
              <dd className="mt-1.5 flex items-start gap-1.5 text-xs text-ink-3">
                {tone !== "neutral" ? <Icon className={cn("mt-px size-3.5 shrink-0", TONE_TEXT[tone])} aria-hidden="true" /> : null}
                <span>{asString(item.hint)}</span>
              </dd>
            ) : null}
          </div>
        );
      })}
    </dl>
  );
}

function TableBlock({ block }: { block: Json }) {
  const columns = asArray(block.columns)
    .filter(isRecord)
    .map((column) => ({
      key: asString(column.key) ?? "",
      label: asString(column.label) ?? asString(column.key) ?? "",
      align: asString(column.align),
      format: asString(column.format),
    }))
    .filter((column) => column.key);
  const rows = asArray(block.rows).filter(isRecord);
  if (columns.length === 0) return null;
  const title = asString(block.title);
  const caption = asString(block.caption);

  const alignClass = (column: (typeof columns)[number]) => {
    const align = column.align ?? (column.format && NUMERIC_FORMATS.has(column.format) ? "right" : "left");
    return align === "right" ? "text-right" : align === "center" ? "text-center" : "text-left";
  };

  return (
    <figure className="min-w-0">
      {title ? <figcaption className="mb-3 text-base font-semibold tracking-tight text-ink">{title}</figcaption> : null}
      <div className="relative overflow-x-auto rounded-tile bg-surface px-5 py-2 sm:px-6" tabIndex={0} role="region" aria-label={title ?? "Table"}>
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-hairline">
              {columns.map((column) => (
                <th key={column.key} scope="col" className={cn("px-2 py-3 font-medium whitespace-nowrap text-ink-2 first:pl-0 last:pr-0", alignClass(column))}>
                  {column.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline">
            {rows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="py-4 text-ink-3">
                  No rows.
                </td>
              </tr>
            ) : (
              rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {columns.map((column) => {
                    const numeric = column.format ? NUMERIC_FORMATS.has(column.format) : typeof row[column.key] === "number";
                    return (
                      <td
                        key={column.key}
                        className={cn(
                          "px-2 py-3 text-ink first:pl-0 last:pr-0",
                          alignClass(column),
                          numeric && "font-mono text-[13px] whitespace-nowrap tabular-nums",
                        )}
                      >
                        {formatCell(row[column.key], column.format)}
                      </td>
                    );
                  })}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
      {caption ? <p className="mt-2 text-xs text-ink-3">{caption}</p> : null}
    </figure>
  );
}

function parsePoint(value: unknown): [number | string, number] | null {
  if (!Array.isArray(value) || value.length < 2) return null;
  const x = typeof value[0] === "number" || typeof value[0] === "string" ? value[0] : null;
  const y = asNumber(value[1]);
  return x === null || y === undefined ? null : [x, y];
}

function LineBlock({ block }: { block: Json }) {
  const series: LineSeries[] = asArray(block.series)
    .filter(isRecord)
    .map((entry, index) => {
      const points = asArray(entry.points)
        .map(parsePoint)
        .filter((point): point is [number | string, number] => point !== null);
      const band = asArray(entry.band)
        .map((value): [number | string, number, number] | null => {
          if (!Array.isArray(value) || value.length < 3) return null;
          const x = typeof value[0] === "number" || typeof value[0] === "string" ? value[0] : null;
          const low = asNumber(value[1]);
          const high = asNumber(value[2]);
          return x === null || low === undefined || high === undefined ? null : [x, low, high];
        })
        .filter((value): value is [number | string, number, number] => value !== null);
      return { name: asString(entry.name) ?? `Series ${index + 1}`, points, band: band.length > 0 ? band : undefined };
    })
    .filter((entry) => entry.points.length > 0);
  if (series.length === 0) return null;
  const reference = isRecord(block.reference) ? asNumber(block.reference.y) : undefined;
  return (
    <LineChartBlock
      title={asString(block.title)}
      xLabel={asString(block.x_label)}
      yLabel={asString(block.y_label)}
      series={series}
      logX={block.log_x === true}
      reference={
        reference !== undefined && isRecord(block.reference)
          ? { y: reference, label: asString(block.reference.label) }
          : null
      }
    />
  );
}

function BarBlock({ block }: { block: Json }) {
  const categories = asArray(block.categories).map((category) => asString(category) ?? "");
  const series: BarSeries[] = asArray(block.series)
    .filter(isRecord)
    .map((entry, index) => {
      const values = asArray(entry.values).map((value) => asNumber(value) ?? null);
      const rawErrors = asArray(entry.errors);
      const errors =
        rawErrors.length > 0
          ? rawErrors.map((value): [number, number] | null => {
              if (!Array.isArray(value)) return null;
              const low = asNumber(value[0]);
              const high = asNumber(value[1]);
              return low === undefined || high === undefined ? null : [low, high];
            })
          : undefined;
      return { name: asString(entry.name) ?? `Series ${index + 1}`, values, errors };
    })
    .filter((entry) => entry.values.some((value) => value !== null));
  if (categories.length === 0 || series.length === 0) return null;
  return (
    <BarChartBlock
      title={asString(block.title)}
      xLabel={asString(block.x_label)}
      yLabel={asString(block.y_label)}
      categories={categories}
      series={series}
      horizontal={block.horizontal === true}
    />
  );
}

function ScatterBlock({ block }: { block: Json }) {
  const points: ScatterPoint[] = asArray(block.points)
    .filter(isRecord)
    .map((point): ScatterPoint | null => {
      const x = asNumber(point.x);
      const y = asNumber(point.y);
      if (x === undefined || y === undefined) return null;
      return { x, y, label: asString(point.label), group: asString(point.group) };
    })
    .filter((point): point is ScatterPoint => point !== null);
  if (points.length === 0) return null;
  return (
    <ScatterChartBlock
      title={asString(block.title)}
      xLabel={asString(block.x_label)}
      yLabel={asString(block.y_label)}
      points={points}
    />
  );
}

const MAX_ITEMS_PER_GROUP = 24;

function ItemsGroup({ label, hint, ids }: { label: string; hint?: string; ids: number[] }) {
  const results = useItemsById(ids);
  const loaded = results.map((result) => result.data).filter((item): item is ItemDetail => !!item);
  const pending = results.some((result) => result.isPending);
  const missing = results.filter((result) => result.isError).length;

  if (pending && loaded.length === 0) {
    return (
      <div>
        <p className="text-base font-semibold tracking-tight text-ink">{label}</p>
        <div className="mt-3 flex gap-3 overflow-hidden" aria-hidden="true">
          {Array.from({ length: Math.min(ids.length, 5) }, (_, index) => (
            <Skeleton key={index} className="h-56 w-40 shrink-0 rounded-tile" />
          ))}
        </div>
      </div>
    );
  }
  if (loaded.length === 0) {
    return (
      <div>
        <p className="text-base font-semibold tracking-tight text-ink">{label}</p>
        <p className="mt-1 text-sm text-ink-3">None of these products could be loaded from the catalog.</p>
      </div>
    );
  }
  const note = missing > 0 ? `${missing} of ${ids.length} products could not be loaded.` : undefined;
  return (
    <ItemRail
      title={label}
      subtitle={[hint, note].filter(Boolean).join(" ") || undefined}
      items={loaded}
      size="compact"
      headingLevel="h3"
    />
  );
}

function ItemsBlock({ block }: { block: Json }) {
  const groups = asArray(block.groups)
    .filter(isRecord)
    .map((group, index) => ({
      label: asString(group.label) ?? `List ${index + 1}`,
      hint: asString(group.hint),
      ids: asArray(group.item_ids)
        .map(asNumber)
        .filter((id): id is number => id !== undefined && Number.isInteger(id))
        .slice(0, MAX_ITEMS_PER_GROUP),
    }))
    .filter((group) => group.ids.length > 0);
  if (groups.length === 0) return null;
  const title = asString(block.title);
  return (
    <div className="min-w-0">
      {title ? <p className="mb-4 text-base font-semibold tracking-tight text-ink">{title}</p> : null}
      <div className="flex flex-col gap-8">
        {groups.map((group, index) => (
          <ItemsGroup key={`${group.label}-${index}`} label={group.label} hint={group.hint} ids={group.ids} />
        ))}
      </div>
    </div>
  );
}

function NoteBlock({ block }: { block: Json }) {
  const text = asString(block.text);
  if (!text) return null;
  const tone = asTone(block.tone);
  const Icon = TONE_ICON[tone];
  return (
    <div role="note" className="flex items-start gap-3 rounded-2xl bg-surface p-4 text-sm text-ink-2 sm:p-5">
      <Icon className={cn("mt-0.5 size-4 shrink-0", TONE_TEXT[tone])} aria-hidden="true" />
      <Paragraphs text={text} />
    </div>
  );
}

function KvBlock({ block }: { block: Json }) {
  const rows = asArray(block.rows).filter((row): row is unknown[] => Array.isArray(row) && row.length >= 2);
  if (rows.length === 0) return null;
  const title = asString(block.title);
  return (
    <div className="min-w-0">
      {title ? <p className="mb-3 text-base font-semibold tracking-tight text-ink">{title}</p> : null}
      <dl className="divide-y divide-hairline rounded-tile bg-surface px-5 sm:px-6">
        {rows.map((row, index) => (
          <div key={index} className="grid gap-1 py-3.5 text-sm sm:grid-cols-[minmax(0,14rem)_minmax(0,1fr)] sm:gap-6">
            <dt className="font-medium text-ink-2">{formatCell(row[0], "text")}</dt>
            <dd className="break-words text-ink">{formatCell(row[1])}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function CodeBlock({ block }: { block: Json }) {
  const text = asString(block.text);
  if (!text) return null;
  const language = asString(block.language);
  return (
    <div className="min-w-0 overflow-hidden rounded-2xl bg-surface">
      {language ? <p className="border-b border-hairline px-4 py-2 font-mono text-xs text-ink-3">{language}</p> : null}
      <pre className="overflow-x-auto p-4 font-mono text-[13px] leading-6 text-ink" tabIndex={0}>
        <code>{text}</code>
      </pre>
    </div>
  );
}

function Block({ block }: { block: Json }): ReactNode {
  switch (block.type) {
    case "cards":
      return <CardsBlock block={block} />;
    case "table":
      return <TableBlock block={block} />;
    case "line":
      return <LineBlock block={block} />;
    case "bar":
      return <BarBlock block={block} />;
    case "scatter":
      return <ScatterBlock block={block} />;
    case "items":
      return <ItemsBlock block={block} />;
    case "note":
      return <NoteBlock block={block} />;
    case "kv":
      return <KvBlock block={block} />;
    case "code":
      return <CodeBlock block={block} />;
    default:
      // Unknown block types are skipped silently.
      return null;
  }
}

// ----------------------------------------------------------------------------------------------
// document
// ----------------------------------------------------------------------------------------------

export function DocumentView({
  data,
  generatedAt,
  fallbackTitle,
}: {
  data: Record<string, unknown>;
  generatedAt: string | null;
  fallbackTitle: string;
}) {
  const title = asString(data.title) ?? fallbackTitle;
  const summary = asString(data.summary);
  const badges = asArray(data.badges).filter(isRecord);
  const sections = asArray(data.sections).filter(isRecord);

  return (
    <article className="min-w-0">
      <header>
        <h1 className="text-3xl md:text-4xl">{title}</h1>
        {summary ? <Paragraphs text={summary} className="mt-4 text-lg text-ink-2" /> : null}
        <div className="mt-4 flex flex-wrap items-center gap-2">
          {badges.map((badge, index) =>
            asString(badge.label) ? (
              <Badge key={index} tone={asTone(badge.tone)}>
                {asString(badge.label)}
              </Badge>
            ) : null,
          )}
          {generatedAt ? <span className="text-xs text-ink-3">Generated {formatDateTime(generatedAt)}</span> : null}
        </div>
      </header>

      {sections.length === 0 ? (
        <p className="mt-10 text-ink-3">This document has no sections yet.</p>
      ) : (
        <div className="mt-12 flex flex-col gap-14 md:gap-16">
          {sections.map((section, index) => {
            const sectionTitle = asString(section.title);
            const text = asString(section.text);
            const blocks = asArray(section.blocks).filter(isRecord);
            const id = asString(section.id) ?? `section-${index + 1}`;
            return (
              <section key={`${id}-${index}`} id={id} aria-labelledby={sectionTitle ? `${id}-heading` : undefined} className="scroll-mt-40">
                {sectionTitle ? (
                  <h2 id={`${id}-heading`} className="text-2xl">
                    {sectionTitle}
                  </h2>
                ) : null}
                {text ? <Paragraphs text={text} className="mt-3 text-ink-2" /> : null}
                {blocks.length > 0 ? (
                  <div className="mt-6 flex flex-col gap-6">
                    {blocks.map((block, blockIndex) => (
                      <Block key={blockIndex} block={block} />
                    ))}
                  </div>
                ) : null}
              </section>
            );
          })}
        </div>
      )}
    </article>
  );
}
