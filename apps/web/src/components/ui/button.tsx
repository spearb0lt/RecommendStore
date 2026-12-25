import type { ButtonHTMLAttributes, Ref } from "react";
import { Slot } from "radix-ui";
import { cn } from "@/lib/utils";

type Variant = "primary" | "accent" | "secondary" | "outline" | "ghost" | "link" | "danger";
type Size = "sm" | "md" | "lg" | "icon" | "icon-sm";

const base =
  "inline-flex shrink-0 items-center justify-center gap-2 rounded-full font-medium whitespace-nowrap select-none " +
  "transition-[background-color,color,box-shadow,opacity,transform] duration-150 ease-out " +
  "active:scale-[0.98] disabled:pointer-events-none disabled:opacity-45 aria-disabled:pointer-events-none aria-disabled:opacity-45 " +
  "[&_svg]:pointer-events-none [&_svg]:shrink-0";

const variants: Record<Variant, string> = {
  primary: "bg-ink text-bg hover:bg-ink/85",
  accent: "bg-accent text-accent-ink hover:bg-accent-hover",
  secondary: "bg-surface-2 text-ink hover:bg-hairline",
  outline: "bg-transparent text-ink ring-1 ring-inset ring-field/60 hover:bg-surface",
  ghost: "bg-transparent text-ink hover:bg-surface-2",
  link: "h-auto rounded-none p-0 text-accent underline-offset-4 hover:underline active:scale-100",
  danger: "bg-sale text-bg hover:bg-sale/90",
};

// Touch devices always get a 44px target.
const sizes: Record<Size, string> = {
  sm: "h-9 px-4 text-sm pointer-coarse:h-11 [&_svg]:size-4",
  md: "h-11 px-5 text-sm [&_svg]:size-4",
  lg: "h-12 px-7 text-base [&_svg]:size-5",
  icon: "size-11 [&_svg]:size-5",
  "icon-sm": "size-9 pointer-coarse:size-11 [&_svg]:size-4",
};

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
  /** Render the child element (for example a Link) with the button's styles. */
  asChild?: boolean;
  ref?: Ref<HTMLButtonElement>;
}

export function buttonClass(variant: Variant = "primary", size: Size = "md", className?: string) {
  return cn(base, variants[variant], variant === "link" ? "text-sm" : sizes[size], className);
}

export function Button({ variant = "primary", size = "md", asChild, className, type, ...props }: ButtonProps) {
  const Comp = asChild ? Slot.Root : "button";
  return (
    <Comp
      className={buttonClass(variant, size, className)}
      {...(asChild ? {} : { type: type ?? "button" })}
      {...props}
    />
  );
}
