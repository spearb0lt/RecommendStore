"use client";

import Link from "next/link";
import { useLabState, useSession } from "@/lib/api/hooks";
import { surfaceLabel } from "@/lib/rec";
import { titleCase } from "@/lib/utils";
import { useLabUpdate } from "@/components/lab/lab-bar";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

/** What the Lab is currently doing to this session, with the switch that turns Lab mode on. */
export function LabStatus() {
  const session = useSession();
  const lab = useLabState();
  const { apply, isPending } = useLabUpdate();

  if (session.isPending) return <Skeleton className="mt-10 h-36 rounded-tile" />;
  if (session.isError) return null;

  const overrides = Object.keys(lab.overrides);
  const rows: Array<[string, string]> = [
    ["Lab mode", lab.enabled ? "On" : "Off"],
    ["Shopping as", session.data.persona?.label ?? "Yourself"],
    [
      "Policy overrides",
      overrides.length === 0 ? "None (every surface uses its default)" : overrides.map(surfaceLabel).join(", "),
    ],
    ["Reward preset", lab.reward_preset ? titleCase(lab.reward_preset) : "Policy default"],
    ["Inspector", lab.inspector ? "On: recommended tiles show a “why?” chip" : "Off"],
    ["LLM mode", `${titleCase(session.data.llm_mode)}${lab.llm_mode ? "" : " (server default)"}`],
  ];

  return (
    <section aria-labelledby="lab-status" className="mt-10 rounded-tile bg-surface p-6 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0 max-w-xl">
          <h2 id="lab-status" className="text-xl font-semibold tracking-tight">
            This session
          </h2>
          <p className="mt-1 text-sm text-ink-2">
            {lab.enabled
              ? "Lab mode is on. The control bar under the header changes these settings from any page."
              : "Turn Lab mode on to get a control bar under the header on every page."}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button
            variant={lab.enabled ? "secondary" : "primary"}
            disabled={isPending}
            onClick={() => apply({ enabled: !lab.enabled })}
          >
            {lab.enabled ? "Turn Lab mode off" : "Turn Lab mode on"}
          </Button>
          <Button asChild variant="outline">
            <Link href="/">See it on the store</Link>
          </Button>
        </div>
      </div>
      <dl className="mt-6 grid gap-x-8 gap-y-4 text-sm sm:grid-cols-2 xl:grid-cols-3">
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt className="text-ink-3">{label}</dt>
            <dd className="text-ink">{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
