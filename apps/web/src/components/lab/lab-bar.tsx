"use client";

import { useId, useState } from "react";
import Link from "next/link";
import { X } from "lucide-react";
import {
  errorMessage,
  useLabState,
  usePolicies,
  useSelectPersona,
  useSession,
  useUpdateLabState,
} from "@/lib/api/hooks";
import {
  LLM_MODES,
  REWARD_PRESETS,
  SURFACES,
  type LabStateUpdate,
  type LlmMode,
  type RewardPreset,
  type Surface,
} from "@/lib/api/types";
import { surfaceLabel } from "@/lib/rec";
import { toast } from "@/lib/store/ui";
import { titleCase } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/controls";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select } from "@/components/ui/select";

/** Radix Select cannot hold an empty value, so "no choice" travels as this sentinel. */
export const DEFAULT_CHOICE = "__default";

export function useLabUpdate() {
  const update = useUpdateLabState();
  return {
    isPending: update.isPending,
    apply: (change: LabStateUpdate) =>
      update.mutate(change, {
        onError: (error) =>
          toast({ title: "The Lab setting could not be saved", description: errorMessage(error), tone: "danger" }),
      }),
  };
}

export const REWARD_OPTIONS = [
  { value: DEFAULT_CHOICE, label: "Policy default" },
  ...REWARD_PRESETS.map((preset) => ({ value: preset, label: titleCase(preset) })),
];

export const LLM_OPTIONS = [
  { value: DEFAULT_CHOICE, label: "Server default" },
  ...LLM_MODES.map((mode) => ({ value: mode, label: titleCase(mode) })),
];

/** Pick a policy for one surface, and review or remove the overrides already set. */
export function OverridePicker() {
  const lab = useLabState();
  const policies = usePolicies(lab.enabled);
  const { apply } = useLabUpdate();
  const surfaceId = useId();
  const policyId = useId();
  const [surface, setSurface] = useState<Surface>("home_for_you");
  const [policy, setPolicy] = useState<string | undefined>(undefined);

  const overrides = Object.entries(lab.overrides);
  // Any policy can serve any surface; `surfaces` only says where a policy is the default.
  const candidates = [...(policies.data?.policies ?? [])].sort(
    (a, b) => Number(b.surfaces.includes(surface)) - Number(a.surfaces.includes(surface)),
  );
  const defaultId = policies.data?.defaults[surface];
  const nameOf = (id: string) => policies.data?.policies.find((entry) => entry.id === id)?.name ?? id;
  const chosen = policy && candidates.some((entry) => entry.id === policy) ? policy : undefined;

  const removeOverride = (key: string) => {
    const next = { ...lab.overrides };
    delete next[key];
    apply({ overrides: next });
  };

  return (
    <Popover>
      <PopoverTrigger className="inline-flex h-9 shrink-0 items-center gap-2 rounded-control bg-bg px-3 text-sm text-ink ring-1 ring-field/70 ring-inset hover:ring-field pointer-coarse:h-11">
        <span className="text-ink-3">Policies</span>
        {overrides.length === 0 ? "Defaults" : `${overrides.length} overridden`}
      </PopoverTrigger>
      <PopoverContent className="w-[22rem]">
        <p className="text-sm font-medium text-ink">Policy override per surface</p>
        <p className="mt-1 text-xs text-ink-3">
          An override applies to this session only. Every other surface keeps its default policy.
        </p>

        <div className="mt-4 flex flex-col gap-3">
          <div className="flex flex-col gap-1.5">
            <span id={surfaceId} className="text-xs font-medium text-ink-2">
              Surface
            </span>
            <Select
              aria-labelledby={surfaceId}
              value={surface}
              onValueChange={(value) => {
                setSurface(value as Surface);
                setPolicy(undefined);
              }}
              options={SURFACES.map((entry) => ({ value: entry, label: surfaceLabel(entry) }))}
              className="w-full"
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <span id={policyId} className="text-xs font-medium text-ink-2">
              Policy
            </span>
            {policies.isPending ? (
              <p className="text-sm text-ink-3">Loading policies…</p>
            ) : policies.isError ? (
              <p className="text-sm text-sale">Policies could not be loaded.</p>
            ) : candidates.length === 0 ? (
              <p className="text-sm text-ink-3">No policy is registered for this surface.</p>
            ) : (
              <Select
                aria-labelledby={policyId}
                value={chosen}
                onValueChange={setPolicy}
                placeholder="Choose a policy"
                options={candidates.map((entry) => ({
                  value: entry.id,
                  label: entry.name,
                  hint: !entry.available
                    ? "Not loaded on this deployment"
                    : entry.id === defaultId
                      ? "Default for this surface"
                      : entry.family,
                  disabled: !entry.available,
                }))}
                className="w-full"
              />
            )}
          </div>
          <Button
            size="sm"
            disabled={!chosen}
            onClick={() => {
              if (!chosen) return;
              apply({ overrides: { ...lab.overrides, [surface]: chosen } });
              setPolicy(undefined);
            }}
          >
            Set override
          </Button>
        </div>

        <div className="mt-5 border-t border-hairline pt-4">
          <div className="flex items-center justify-between gap-3">
            <p className="text-xs font-medium text-ink-2">Active overrides</p>
            {overrides.length > 0 ? (
              <Button variant="link" onClick={() => apply({ overrides: {} })}>
                Clear all
              </Button>
            ) : null}
          </div>
          {overrides.length === 0 ? (
            <p className="mt-1 text-sm text-ink-3">None. Every surface uses its default policy.</p>
          ) : (
            <ul className="mt-2 flex flex-col gap-1.5">
              {overrides.map(([key, value]) => (
                <li key={key} className="flex items-center justify-between gap-2 rounded-control bg-surface py-1.5 pr-1 pl-3">
                  <span className="min-w-0 text-sm">
                    <span className="block truncate text-xs text-ink-3">{surfaceLabel(key)}</span>
                    <span className="block truncate text-ink">{nameOf(value)}</span>
                  </span>
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    aria-label={`Remove the override for ${surfaceLabel(key)}`}
                    onClick={() => removeOverride(key)}
                  >
                    <X />
                  </Button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
}

/**
 * The slim Lab control bar under the header, visible while Lab mode is on: who you are shopping
 * as, policy overrides, reward preset, the inspector and the LLM mode. Every control writes to
 * `PUT /v1/lab/state`.
 */
export function LabBar() {
  const session = useSession();
  const lab = useLabState();
  const { apply } = useLabUpdate();
  const selectPersona = useSelectPersona();
  const inspectorId = useId();

  if (!lab.enabled) return null;
  const persona = session.data?.persona ?? null;

  return (
    <section aria-label="Lab controls" className="border-t border-hairline bg-surface">
      <div className="container-page no-scrollbar flex items-center gap-3 overflow-x-auto py-2">
        <Link href="/lab" className="shrink-0 text-sm font-semibold tracking-tight text-ink underline-offset-4 hover:underline">
          Lab
        </Link>

        <div className="flex shrink-0 items-center gap-1 text-sm">
          <Link
            href="/lab/personas"
            className="inline-flex h-9 items-center gap-2 rounded-control bg-bg px-3 text-ink ring-1 ring-field/70 ring-inset hover:ring-field pointer-coarse:h-11"
          >
            <span className="text-ink-3">Shopping as</span>
            <span className="max-w-40 truncate">{persona ? persona.label : "Yourself"}</span>
          </Link>
          {persona ? (
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Back to myself"
              disabled={selectPersona.isPending}
              onClick={() =>
                selectPersona.mutate(null, {
                  onError: (error) =>
                    toast({ title: "Could not switch back", description: errorMessage(error), tone: "danger" }),
                })
              }
            >
              <X />
            </Button>
          ) : null}
        </div>

        <OverridePicker />

        <Select
          size="sm"
          aria-label="Reward preset"
          prefix="Reward"
          value={lab.reward_preset ?? DEFAULT_CHOICE}
          onValueChange={(value) =>
            apply({ reward_preset: value === DEFAULT_CHOICE ? null : (value as RewardPreset) })
          }
          options={REWARD_OPTIONS}
          className="shrink-0"
        />

        <Select
          size="sm"
          aria-label="LLM mode"
          prefix="LLM"
          value={lab.llm_mode ?? DEFAULT_CHOICE}
          onValueChange={(value) => apply({ llm_mode: value === DEFAULT_CHOICE ? null : (value as LlmMode) })}
          options={LLM_OPTIONS}
          className="shrink-0"
        />

        <div className="flex shrink-0 items-center gap-2">
          <Switch
            id={inspectorId}
            checked={lab.inspector}
            onCheckedChange={(checked) => apply({ inspector: checked })}
          />
          <label htmlFor={inspectorId} className="text-sm text-ink">
            Inspector
          </label>
        </div>
      </div>
    </section>
  );
}
