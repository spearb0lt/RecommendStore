"use client";

import type { ItemTrace, TraceStageKind } from "@/lib/api/types";
import { formatMetric, formatPercent } from "@/lib/format";
import { cn } from "@/lib/utils";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

const STAGE_LABEL: Record<TraceStageKind, string> = {
  retrieval: "Retrieval",
  ranking: "Ranking",
  rerank: "Re-rank",
  explore: "Explore",
};
const STAGE_ORDER: TraceStageKind[] = ["retrieval", "ranking", "rerank", "explore"];

const MAX_CONTRIBUTIONS = 6;

/**
 * The Lab inspector: a small "why?" chip on a recommended tile that opens the item's trace.
 * The API only sends a trace when the session's inspector is on, so the chip appears exactly then.
 */
export function WhyChip({ trace, title, className }: { trace: ItemTrace; title: string; className?: string }) {
  return (
    <Popover>
      <PopoverTrigger
        aria-label={`Why was ${title} recommended?`}
        className={cn(
          "inline-flex h-7 items-center rounded-full bg-ink px-2.5 font-mono text-xs font-medium text-bg",
          "transition-opacity duration-150 hover:opacity-85 pointer-coarse:h-9 pointer-coarse:px-3",
          className,
        )}
      >
        why?
      </PopoverTrigger>
      <PopoverContent className="w-80" side="top" align="start">
        <TraceView trace={trace} title={title} />
      </PopoverContent>
    </Popover>
  );
}

export function TraceView({ trace, title }: { trace: ItemTrace; title?: string }) {
  const stages = [...trace.stages].sort((a, b) => STAGE_ORDER.indexOf(a.stage) - STAGE_ORDER.indexOf(b.stage));
  const contributions = [...trace.contributions]
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, MAX_CONTRIBUTIONS);
  const scale = Math.max(...contributions.map((entry) => Math.abs(entry.contribution)), 0);

  return (
    <div className="flex flex-col gap-4">
      <div>
        <p className="text-xs font-medium text-ink-3">Why this item</p>
        {title ? <p className="mt-0.5 line-clamp-2 text-sm font-medium text-ink">{title}</p> : null}
      </div>

      {trace.explanation ? (
        <div className="rounded-control bg-surface p-3">
          <p className="text-xs font-medium text-ink-3">LLM explanation</p>
          <p className="mt-1 text-sm text-ink-2">{trace.explanation}</p>
        </div>
      ) : null}

      <div>
        <p className="mb-1.5 text-xs font-medium text-ink-3">Pipeline</p>
        {stages.length === 0 ? (
          <p className="text-sm text-ink-3">No stages were recorded for this item.</p>
        ) : (
          <ol className="flex flex-col divide-y divide-hairline">
            {stages.map((stage, index) => (
              <li key={`${stage.stage}-${stage.name}-${index}`} className="py-2 first:pt-0 last:pb-0">
                <div className="flex items-baseline justify-between gap-3">
                  <p className="min-w-0 text-sm">
                    <span className="text-ink-3">{STAGE_LABEL[stage.stage] ?? stage.stage}</span>{" "}
                    <span className="font-medium break-words text-ink">{stage.name}</span>
                  </p>
                  <p className="shrink-0 font-mono text-xs text-ink-2 tabular-nums">
                    {stage.score !== null ? formatMetric(stage.score) : null}
                    {stage.score !== null && stage.rank !== null ? " · " : null}
                    {stage.rank !== null ? `#${stage.rank}` : null}
                  </p>
                </div>
                {stage.note ? <p className="mt-0.5 text-xs text-ink-3">{stage.note}</p> : null}
              </li>
            ))}
          </ol>
        )}
      </div>

      {contributions.length > 0 ? (
        <div>
          <p className="mb-1.5 text-xs font-medium text-ink-3">Top feature contributions</p>
          <ul className="flex flex-col gap-2">
            {contributions.map((entry) => {
              const share = scale > 0 ? (Math.abs(entry.contribution) / scale) * 50 : 0;
              const positive = entry.contribution >= 0;
              return (
                <li key={entry.feature}>
                  <div className="flex items-baseline justify-between gap-3 text-xs">
                    <span className="min-w-0 truncate text-ink-2" title={entry.feature}>
                      {entry.feature}
                      {entry.value !== null ? <span className="text-ink-3"> = {formatMetric(entry.value)}</span> : null}
                    </span>
                    <span className="shrink-0 font-mono text-ink tabular-nums">
                      {positive ? "+" : "−"}
                      {formatMetric(Math.abs(entry.contribution))}
                    </span>
                  </div>
                  {/* Diverging bar from a centre baseline: right pushes the score up, left pulls it down. */}
                  <div className="relative mt-1 h-1.5 rounded-full bg-surface-2" aria-hidden="true">
                    <span className="absolute inset-y-0 left-1/2 w-px bg-field/60" />
                    <span
                      className={cn("absolute inset-y-0 rounded-full", positive ? "left-1/2" : "right-1/2")}
                      style={{ width: `${share}%`, background: positive ? "var(--viz-1)" : "var(--viz-8)" }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
        </div>
      ) : null}

      <dl className="grid grid-cols-2 gap-3 border-t border-hairline pt-3">
        <div>
          <dt className="text-xs text-ink-3">Propensity</dt>
          <dd className="font-mono text-sm text-ink tabular-nums" title={String(trace.propensity)}>
            {formatPercent(trace.propensity, 2)}
          </dd>
        </div>
        {trace.final_score !== null ? (
          <div>
            <dt className="text-xs text-ink-3">Final score</dt>
            <dd className="font-mono text-sm text-ink tabular-nums">{formatMetric(trace.final_score)}</dd>
          </div>
        ) : null}
      </dl>
    </div>
  );
}
