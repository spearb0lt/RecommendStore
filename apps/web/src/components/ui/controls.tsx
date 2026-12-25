"use client";

import type { ComponentProps, ReactNode } from "react";
import { Checkbox as CheckboxPrimitive, RadioGroup as RadioPrimitive, Switch as SwitchPrimitive } from "radix-ui";
import { Check, Minus, Plus } from "lucide-react";
import { cn } from "@/lib/utils";

export function Checkbox({ className, ...props }: ComponentProps<typeof CheckboxPrimitive.Root>) {
  return (
    <CheckboxPrimitive.Root
      className={cn(
        "inline-flex size-5 shrink-0 items-center justify-center rounded-md bg-bg ring-1 ring-inset ring-field transition-colors duration-150",
        "data-[state=checked]:bg-accent data-[state=checked]:text-accent-ink data-[state=checked]:ring-accent",
        "disabled:cursor-not-allowed disabled:opacity-50",
        className,
      )}
      {...props}
    >
      <CheckboxPrimitive.Indicator>
        <Check className="size-3.5" strokeWidth={3} aria-hidden="true" />
      </CheckboxPrimitive.Indicator>
    </CheckboxPrimitive.Root>
  );
}

export function Switch({ className, ...props }: ComponentProps<typeof SwitchPrimitive.Root>) {
  return (
    <SwitchPrimitive.Root
      className={cn(
        "relative inline-flex h-6 w-10 shrink-0 items-center rounded-full bg-field/60 transition-colors duration-150 ease-out",
        "data-[state=checked]:bg-accent disabled:cursor-not-allowed disabled:opacity-50",
        // Extend the hit area to 44px without changing the visual size.
        "after:absolute after:-inset-x-0.5 after:-inset-y-2.5 after:content-['']",
        className,
      )}
      {...props}
    >
      <SwitchPrimitive.Thumb className="block size-5 translate-x-0.5 rounded-full bg-white transition-transform duration-150 ease-out data-[state=checked]:translate-x-[1.125rem]" />
    </SwitchPrimitive.Root>
  );
}

export const RadioGroup = RadioPrimitive.Root;

/** A large selectable row: the whole card is the radio's label. */
export function RadioCard({
  value,
  id,
  title,
  description,
  trailing,
  disabled,
}: {
  value: string;
  id: string;
  title: string;
  description?: string;
  trailing?: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label
      htmlFor={id}
      className={cn(
        "flex cursor-pointer items-start gap-3 rounded-2xl bg-bg p-4 ring-1 ring-inset ring-hairline transition-shadow duration-150",
        "has-[[data-state=checked]]:ring-2 has-[[data-state=checked]]:ring-accent",
        "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-accent",
        disabled && "cursor-not-allowed opacity-50",
      )}
    >
      <RadioPrimitive.Item
        id={id}
        value={value}
        disabled={disabled}
        className="mt-0.5 inline-flex size-5 shrink-0 items-center justify-center rounded-full bg-bg ring-1 ring-inset ring-field outline-none data-[state=checked]:ring-accent"
      >
        <RadioPrimitive.Indicator className="size-2.5 rounded-full bg-accent" />
      </RadioPrimitive.Item>
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="text-sm font-medium text-ink">{title}</span>
        {description ? <span className="text-sm text-ink-3">{description}</span> : null}
      </span>
      {trailing ? <span className="shrink-0 text-sm text-ink-2">{trailing}</span> : null}
    </label>
  );
}

/** Two or three mutually exclusive choices shown inline. */
export function Segmented<T extends string>({
  value,
  onValueChange,
  options,
  label,
  className,
}: {
  value: T;
  onValueChange: (value: T) => void;
  options: ReadonlyArray<{ value: T; label: string }>;
  label: string;
  className?: string;
}) {
  return (
    <RadioPrimitive.Root
      value={value}
      onValueChange={(next) => onValueChange(next as T)}
      aria-label={label}
      orientation="horizontal"
      className={cn("inline-flex rounded-full bg-surface-2 p-1", className)}
    >
      {options.map((option) => (
        <RadioPrimitive.Item
          key={option.value}
          value={option.value}
          className={cn(
            "h-8 rounded-full px-3.5 text-sm font-medium text-ink-2 transition-colors duration-150 ease-out pointer-coarse:h-10",
            "data-[state=checked]:bg-bg data-[state=checked]:text-ink data-[state=checked]:ring-1 data-[state=checked]:ring-hairline",
          )}
        >
          {option.label}
        </RadioPrimitive.Item>
      ))}
    </RadioPrimitive.Root>
  );
}

/** Quantity stepper with explicit, labelled buttons. */
export function QuantityStepper({
  value,
  onChange,
  min = 1,
  max = 99,
  label,
  size = "md",
  disabled,
}: {
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  /** What is being counted, for the accessible names: "Quantity of Example product". */
  label: string;
  size?: "sm" | "md";
  disabled?: boolean;
}) {
  const button =
    "inline-flex items-center justify-center rounded-full text-ink transition-colors duration-150 hover:bg-surface-2 " +
    "disabled:pointer-events-none disabled:opacity-35 " +
    (size === "sm" ? "size-8 pointer-coarse:size-11" : "size-10 pointer-coarse:size-11");
  return (
    <div
      role="group"
      aria-label={label}
      className={cn(
        "inline-flex items-center rounded-full bg-bg ring-1 ring-inset ring-field/60",
        size === "sm" ? "h-9 pointer-coarse:h-11" : "h-11",
      )}
    >
      <button
        type="button"
        className={button}
        aria-label={value <= min && min === 0 ? "Remove" : "Decrease quantity"}
        disabled={disabled || value <= min}
        onClick={() => onChange(Math.max(min, value - 1))}
      >
        <Minus className="size-4" aria-hidden="true" />
      </button>
      <span aria-live="polite" className="min-w-7 text-center text-sm font-medium tabular-nums">
        {value}
      </span>
      <button
        type="button"
        className={button}
        aria-label="Increase quantity"
        disabled={disabled || value >= max}
        onClick={() => onChange(Math.min(max, value + 1))}
      >
        <Plus className="size-4" aria-hidden="true" />
      </button>
    </div>
  );
}
