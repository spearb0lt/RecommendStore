"use client";

import type { ComponentProps, ReactNode } from "react";
import { Select as SelectPrimitive } from "radix-ui";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

export interface SelectOption {
  value: string;
  label: string;
  hint?: string;
  disabled?: boolean;
}

/**
 * A single-choice dropdown. Radix forbids the empty string as an option value, so callers that
 * need a "none" choice pass a sentinel such as "__default".
 */
export function Select({
  value,
  onValueChange,
  options,
  placeholder,
  size = "md",
  className,
  prefix,
  disabled,
  id,
  "aria-label": ariaLabel,
  "aria-labelledby": ariaLabelledBy,
}: {
  value: string | undefined;
  onValueChange: (value: string) => void;
  options: SelectOption[];
  placeholder?: string;
  size?: "sm" | "md";
  className?: string;
  /** Quiet text shown before the value, for example "Sort". */
  prefix?: ReactNode;
  disabled?: boolean;
  id?: string;
  "aria-label"?: string;
  "aria-labelledby"?: string;
}) {
  return (
    <SelectPrimitive.Root value={value} onValueChange={onValueChange} disabled={disabled}>
      <SelectPrimitive.Trigger
        id={id}
        aria-label={ariaLabel}
        aria-labelledby={ariaLabelledBy}
        className={cn(
          "inline-flex max-w-full items-center justify-between gap-2 rounded-control bg-bg text-ink ring-1 ring-inset ring-field/70",
          "transition-shadow duration-150 ease-out hover:ring-field focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent",
          "disabled:cursor-not-allowed disabled:opacity-50 data-[placeholder]:text-ink-3",
          size === "sm" ? "h-9 px-3 text-sm pointer-coarse:h-11" : "h-11 px-3.5 text-sm",
          className,
        )}
      >
        <span className="flex min-w-0 items-center gap-1.5">
          {prefix ? <span className="shrink-0 text-ink-3">{prefix}</span> : null}
          <span className="truncate">
            <SelectPrimitive.Value placeholder={placeholder} />
          </span>
        </span>
        <SelectPrimitive.Icon>
          <ChevronDown className="size-4 text-ink-3" aria-hidden="true" />
        </SelectPrimitive.Icon>
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Content
          position="popper"
          sideOffset={6}
          collisionPadding={12}
          className={cn(
            "z-50 max-h-[min(22rem,var(--radix-select-content-available-height))] min-w-[max(11rem,var(--radix-select-trigger-width))]",
            "overflow-hidden rounded-2xl bg-bg shadow-pop ring-1 ring-hairline",
            "data-[state=open]:animate-fade-in data-[state=closed]:animate-fade-out",
          )}
        >
          <SelectPrimitive.Viewport className="p-1.5">
            {options.map((option) => (
              <SelectItem key={option.value} value={option.value} disabled={option.disabled} hint={option.hint}>
                {option.label}
              </SelectItem>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
}

function SelectItem({
  className,
  children,
  hint,
  ...props
}: ComponentProps<typeof SelectPrimitive.Item> & { hint?: string }) {
  return (
    <SelectPrimitive.Item
      className={cn(
        "relative flex min-h-10 cursor-pointer items-center rounded-control py-2 pr-9 pl-3 text-sm text-ink outline-none select-none",
        "data-[highlighted]:bg-surface-2 data-[disabled]:pointer-events-none data-[disabled]:opacity-45 pointer-coarse:min-h-11",
        className,
      )}
      {...props}
    >
      <span className="flex flex-col">
        <SelectPrimitive.ItemText>{children}</SelectPrimitive.ItemText>
        {hint ? <span className="text-xs text-ink-3">{hint}</span> : null}
      </span>
      <SelectPrimitive.ItemIndicator className="absolute right-3 inline-flex">
        <Check className="size-4" aria-hidden="true" />
      </SelectPrimitive.ItemIndicator>
    </SelectPrimitive.Item>
  );
}
