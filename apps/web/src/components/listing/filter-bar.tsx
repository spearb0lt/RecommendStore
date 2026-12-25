"use client";

import { useId, useState, type FormEvent, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import type { Facets, FacetValue, SortKey } from "@/lib/api/types";
import { formatInt, formatMoney } from "@/lib/format";
import { cn, parseNumber } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/controls";
import { Input } from "@/components/ui/input";
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, type SelectOption } from "@/components/ui/select";

/** The filters a listing URL can carry. */
export interface ListingFilters {
  brands: string[];
  minPrice?: number;
  maxPrice?: number;
  minRating?: number;
  /** Sub-category chosen with the chip (query param `category_id`). */
  categoryId?: number;
  /** Department chosen with the chip; only offered on search. */
  dept?: string;
}

export type FilterChange = Partial<Record<keyof ListingFilters, ListingFilters[keyof ListingFilters] | null>>;

function FilterChip({
  label,
  value,
  children,
  disabled,
  width = "w-72",
}: {
  label: string;
  /** Short summary of the active choice; the chip is highlighted when set. */
  value?: string | null;
  /** Content, or a function that receives `close` for forms that close the chip themselves. */
  children: ReactNode | ((close: () => void) => ReactNode);
  disabled?: boolean;
  width?: string;
}) {
  const [open, setOpen] = useState(false);
  const active = !!value;
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger
        disabled={disabled}
        className={cn(
          "inline-flex h-9 shrink-0 items-center gap-1.5 rounded-control px-3 text-sm font-medium whitespace-nowrap pointer-coarse:h-11",
          "transition-colors duration-150 ease-out disabled:pointer-events-none disabled:opacity-45",
          active
            ? "bg-accent-wash text-accent ring-1 ring-accent/40 ring-inset"
            : "bg-surface-2 text-ink hover:bg-hairline data-[state=open]:bg-hairline",
        )}
      >
        {active ? (
          <>
            <span className="sr-only">{label}: </span>
            <span className="max-w-44 truncate">{value}</span>
          </>
        ) : (
          label
        )}
        <ChevronDown className="size-4 opacity-70" aria-hidden="true" />
      </PopoverTrigger>
      <PopoverContent className={width}>
        {typeof children === "function" ? children(() => setOpen(false)) : children}
      </PopoverContent>
    </Popover>
  );
}

function OptionRow({
  selected,
  onSelect,
  label,
  count,
}: {
  selected: boolean;
  onSelect: () => void;
  label: string;
  count?: number;
}) {
  return (
    <PopoverClose asChild>
      <button
        type="button"
        role="radio"
        aria-checked={selected}
        onClick={onSelect}
        className={cn(
          "flex min-h-10 w-full items-center justify-between gap-3 rounded-control px-3 text-left text-sm hover:bg-surface-2 pointer-coarse:min-h-11",
          selected ? "bg-surface-2 font-medium text-ink" : "text-ink-2",
        )}
      >
        <span className="min-w-0 truncate">{label}</span>
        {count !== undefined ? <span className="shrink-0 text-xs text-ink-3 tabular-nums">{formatInt(count)}</span> : null}
      </button>
    </PopoverClose>
  );
}

function PriceForm({
  facets,
  minPrice,
  maxPrice,
  onApply,
}: {
  facets: Facets | null;
  minPrice?: number;
  maxPrice?: number;
  onApply: (change: FilterChange) => void;
}) {
  const id = useId();
  const [min, setMin] = useState(minPrice !== undefined ? String(minPrice) : "");
  const [max, setMax] = useState(maxPrice !== undefined ? String(maxPrice) : "");
  const minValue = parseNumber(min);
  const maxValue = parseNumber(max);
  const invalid =
    (minValue !== undefined && minValue < 0) ||
    (maxValue !== undefined && maxValue < 0) ||
    (minValue !== undefined && maxValue !== undefined && minValue > maxValue);

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (invalid) return;
    onApply({ minPrice: minValue ?? null, maxPrice: maxValue ?? null });
  };

  return (
    <form onSubmit={onSubmit} className="flex flex-col gap-3" noValidate>
      <p className="text-sm font-medium text-ink">Price range (USD)</p>
      <div className="flex items-end gap-2">
        <div className="flex flex-1 flex-col gap-1">
          <label htmlFor={`${id}-min`} className="text-xs text-ink-3">
            Minimum
          </label>
          <Input
            id={`${id}-min`}
            type="number"
            inputMode="decimal"
            min={0}
            step="any"
            value={min}
            placeholder={facets ? String(Math.floor(facets.price_min)) : "0"}
            onChange={(event) => setMin(event.target.value)}
            aria-invalid={invalid || undefined}
          />
        </div>
        <span className="pb-3 text-ink-3" aria-hidden="true">
          –
        </span>
        <div className="flex flex-1 flex-col gap-1">
          <label htmlFor={`${id}-max`} className="text-xs text-ink-3">
            Maximum
          </label>
          <Input
            id={`${id}-max`}
            type="number"
            inputMode="decimal"
            min={0}
            step="any"
            value={max}
            placeholder={facets ? String(Math.ceil(facets.price_max)) : "Any"}
            onChange={(event) => setMax(event.target.value)}
            aria-invalid={invalid || undefined}
          />
        </div>
      </div>
      {invalid ? (
        <p role="alert" className="text-xs text-sale">
          Enter a minimum that is not above the maximum.
        </p>
      ) : facets ? (
        <p className="text-xs text-ink-3">
          Products here range from {formatMoney(facets.price_min)} to {formatMoney(facets.price_max)}.
        </p>
      ) : null}
      <div className="flex justify-end gap-2">
        <Button variant="ghost" size="sm" onClick={() => onApply({ minPrice: null, maxPrice: null })}>
          Clear
        </Button>
        <Button type="submit" size="sm" disabled={invalid}>
          Apply
        </Button>
      </div>
    </form>
  );
}

function BrandList({
  options,
  selected,
  onApply,
}: {
  options: FacetValue[];
  selected: string[];
  onApply: (change: FilterChange) => void;
}) {
  const [needle, setNeedle] = useState("");
  const known = new Set(options.map((option) => option.value));
  // Selected brands stay listed even if the current facets no longer include them.
  const all: FacetValue[] = [
    ...selected.filter((value) => !known.has(value)).map((value) => ({ value, label: value, count: 0 })),
    ...options,
  ];
  const filtered = needle.trim()
    ? all.filter((option) => option.label.toLowerCase().includes(needle.trim().toLowerCase()))
    : all;

  const toggle = (value: string, checked: boolean) => {
    const next = checked ? [...selected, value] : selected.filter((entry) => entry !== value);
    onApply({ brands: next });
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3">
        <p className="text-sm font-medium text-ink">Brand</p>
        {selected.length > 0 ? (
          <Button variant="link" onClick={() => onApply({ brands: [] })}>
            Clear
          </Button>
        ) : null}
      </div>
      {all.length > 8 ? (
        <Input
          type="search"
          value={needle}
          onChange={(event) => setNeedle(event.target.value)}
          placeholder="Find a brand"
          aria-label="Find a brand"
          className="h-10 text-sm"
        />
      ) : null}
      {filtered.length === 0 ? (
        <p className="py-2 text-sm text-ink-3">No brands match.</p>
      ) : (
        <ul className="-mx-1 flex max-h-64 flex-col overflow-y-auto px-1">
          {filtered.slice(0, 200).map((option) => {
            const checked = selected.includes(option.value);
            return (
              <li key={option.value}>
                <label className="flex min-h-10 cursor-pointer items-center gap-3 rounded-control px-2 text-sm text-ink hover:bg-surface-2 pointer-coarse:min-h-11">
                  <Checkbox checked={checked} onCheckedChange={(state) => toggle(option.value, state === true)} />
                  <span className="min-w-0 flex-1 truncate">{option.label}</span>
                  {option.count > 0 ? (
                    <span className="shrink-0 text-xs text-ink-3 tabular-nums">{formatInt(option.count)}</span>
                  ) : null}
                </label>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function priceSummary(min?: number, max?: number): string | null {
  if (min !== undefined && max !== undefined) return `${formatMoney(min)} – ${formatMoney(max)}`;
  if (min !== undefined) return `From ${formatMoney(min)}`;
  if (max !== undefined) return `Up to ${formatMoney(max)}`;
  return null;
}

/**
 * Sticky bar of filter chips with the sort control. It only reports changes; the listing owns the
 * URL. Options come from the API's facets, so a chip never offers a value with no results.
 */
export function FilterBar({
  facets,
  filters,
  onChange,
  onClear,
  sort,
  sortOptions,
  onSortChange,
  showDepartment,
  disabled,
}: {
  facets: Facets | null;
  filters: ListingFilters;
  onChange: (change: FilterChange) => void;
  onClear: () => void;
  sort: SortKey;
  sortOptions: SelectOption[];
  onSortChange: (sort: SortKey) => void;
  showDepartment?: boolean;
  disabled?: boolean;
}) {
  const categories = facets?.categories ?? [];
  const ratings = facets?.ratings ?? [];
  const departments = facets?.departments ?? [];
  const categoryLabel =
    filters.categoryId !== undefined
      ? (categories.find((entry) => entry.value === String(filters.categoryId))?.label ?? "Selected category")
      : null;
  const departmentLabel = filters.dept
    ? (departments.find((entry) => entry.value === filters.dept)?.label ?? filters.dept)
    : null;
  const ratingLabel =
    filters.minRating !== undefined
      ? (ratings.find((entry) => Number(entry.value) === filters.minRating)?.label ?? `${filters.minRating} stars and up`)
      : null;
  const brandLabel =
    filters.brands.length === 0
      ? null
      : filters.brands.length === 1
        ? filters.brands[0]
        : `${filters.brands[0]} +${filters.brands.length - 1}`;
  const priceLabel = priceSummary(filters.minPrice, filters.maxPrice);
  const anyActive = !!(categoryLabel || departmentLabel || ratingLabel || brandLabel || priceLabel);

  return (
    <div className="sticky top-[var(--header-h,4rem)] z-30 border-b border-hairline bg-bg/90 backdrop-blur-md">
      <div className="container-page flex items-center gap-3 py-3">
        <div
          role="group"
          aria-label="Filters"
          className="no-scrollbar relative -my-1 flex min-w-0 flex-1 items-center gap-2 overflow-x-auto py-1"
        >
          {showDepartment && (departments.length > 0 || departmentLabel) ? (
            <FilterChip label="Department" value={departmentLabel} disabled={disabled}>
              <div role="radiogroup" aria-label="Department" className="flex max-h-72 flex-col overflow-y-auto">
                <OptionRow selected={!filters.dept} onSelect={() => onChange({ dept: null })} label="All departments" />
                {departments.map((entry) => (
                  <OptionRow
                    key={entry.value}
                    selected={filters.dept === entry.value}
                    onSelect={() => onChange({ dept: entry.value })}
                    label={entry.label}
                    count={entry.count}
                  />
                ))}
              </div>
            </FilterChip>
          ) : null}

          {categories.length > 0 || categoryLabel ? (
            <FilterChip label="Category" value={categoryLabel} disabled={disabled}>
              <div role="radiogroup" aria-label="Category" className="flex max-h-72 flex-col overflow-y-auto">
                <OptionRow
                  selected={filters.categoryId === undefined}
                  onSelect={() => onChange({ categoryId: null })}
                  label="All categories"
                />
                {categories.map((entry) => (
                  <OptionRow
                    key={entry.value}
                    selected={String(filters.categoryId) === entry.value}
                    onSelect={() => onChange({ categoryId: Number(entry.value) })}
                    label={entry.label}
                    count={entry.count}
                  />
                ))}
              </div>
            </FilterChip>
          ) : null}

          <FilterChip label="Price" value={priceLabel} disabled={disabled}>
            {(close) => (
              <PriceForm
                key={`${filters.minPrice ?? ""}-${filters.maxPrice ?? ""}`}
                facets={facets}
                minPrice={filters.minPrice}
                maxPrice={filters.maxPrice}
                onApply={(change) => {
                  onChange(change);
                  close();
                }}
              />
            )}
          </FilterChip>

          <FilterChip label="Brand" value={brandLabel} disabled={disabled || (!facets && filters.brands.length === 0)}>
            <BrandList options={facets?.brands ?? []} selected={filters.brands} onApply={onChange} />
          </FilterChip>

          <FilterChip label="Rating" value={ratingLabel} disabled={disabled || (ratings.length === 0 && !ratingLabel)} width="w-60">
            <div role="radiogroup" aria-label="Minimum rating" className="flex flex-col">
              <OptionRow
                selected={filters.minRating === undefined}
                onSelect={() => onChange({ minRating: null })}
                label="Any rating"
              />
              {ratings.map((entry) => (
                <OptionRow
                  key={entry.value}
                  selected={filters.minRating === Number(entry.value)}
                  onSelect={() => onChange({ minRating: Number(entry.value) })}
                  label={entry.label}
                  count={entry.count}
                />
              ))}
            </div>
          </FilterChip>

          {anyActive ? (
            <Button variant="link" onClick={onClear} className="shrink-0 px-1">
              Clear all
            </Button>
          ) : null}
        </div>

        <Select
          size="sm"
          aria-label="Sort by"
          prefix={<span className="hidden sm:inline">Sort</span>}
          value={sort}
          onValueChange={(value) => onSortChange(value as SortKey)}
          options={sortOptions}
          className="shrink-0"
        />
      </div>
    </div>
  );
}
