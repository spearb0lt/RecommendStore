"use client";

import { useId, useRef, useState, type KeyboardEvent } from "react";
import { useRouter } from "next/navigation";
import { Search, X } from "lucide-react";
import { useSuggestions } from "@/lib/api/hooks";
import type { Suggestion } from "@/lib/api/types";
import { formatMoney } from "@/lib/format";
import { trackClick } from "@/lib/tracking";
import { useDebounced } from "@/lib/use-debounced";
import { cn } from "@/lib/utils";

const KIND_LABEL: Record<Suggestion["kind"], string> = {
  query: "Search",
  category: "Category",
  brand: "Brand",
  item: "Product",
};

/** Only same-site paths are followed; anything else falls back to a plain search. */
function suggestionHref(suggestion: Suggestion): string {
  const { href } = suggestion;
  if (href.startsWith("/") && !href.startsWith("//")) return href;
  return `/search?q=${encodeURIComponent(suggestion.text)}`;
}

/**
 * Header search with autocomplete (WAI-ARIA combobox with a listbox popup).
 * Typing is debounced; Up / Down move through suggestions, Enter opens the highlighted one or
 * runs the search, Escape closes the list.
 */
export function SearchBox({ className }: { className?: string }) {
  const router = useRouter();
  const listId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [value, setValue] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);

  const debounced = useDebounced(value.trim(), 180);
  const { data, isFetching } = useSuggestions(debounced);
  const ready = debounced.length >= 2 && debounced === value.trim();
  const suggestions = ready ? (data?.suggestions ?? []) : [];
  const showList = open && value.trim().length >= 2 && (suggestions.length > 0 || (ready && !isFetching));
  const activeIndex = active < suggestions.length ? active : -1;

  const close = () => {
    setOpen(false);
    setActive(-1);
  };

  const go = (href: string) => {
    close();
    inputRef.current?.blur();
    router.push(href);
  };

  const submit = () => {
    const query = value.trim();
    if (!query) return;
    go(`/search?q=${encodeURIComponent(query)}`);
  };

  const choose = (suggestion: Suggestion) => {
    if (suggestion.item) trackClick(suggestion.item.id);
    setValue(suggestion.kind === "item" ? "" : suggestion.text);
    go(suggestionHref(suggestion));
  };

  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (!open) setOpen(true);
      if (suggestions.length > 0) setActive((activeIndex + 1) % suggestions.length);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      if (suggestions.length > 0) setActive(activeIndex <= 0 ? suggestions.length - 1 : activeIndex - 1);
    } else if (event.key === "Enter") {
      if (showList && activeIndex >= 0) {
        event.preventDefault();
        choose(suggestions[activeIndex]);
      }
    } else if (event.key === "Escape") {
      if (open) {
        event.preventDefault();
        close();
      }
    }
  };

  return (
    <form
      role="search"
      aria-label="Search products"
      className={cn("relative w-full", className)}
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) close();
      }}
    >
      <Search
        className="pointer-events-none absolute top-1/2 left-3.5 size-4 -translate-y-1/2 text-ink-3"
        aria-hidden="true"
      />
      <input
        ref={inputRef}
        type="search"
        name="q"
        value={value}
        placeholder="Search products, brands and categories"
        aria-label="Search products"
        role="combobox"
        aria-expanded={showList}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={showList && activeIndex >= 0 ? `${listId}-${activeIndex}` : undefined}
        autoComplete="off"
        autoCorrect="off"
        spellCheck={false}
        enterKeyHint="search"
        // Browsers and extensions add their own attributes to inputs before React hydrates
        // (Chrome's autofill debugging does); that is not a mismatch in our markup.
        suppressHydrationWarning
        onChange={(event) => {
          setValue(event.target.value);
          setOpen(true);
          setActive(-1);
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={onKeyDown}
        className={cn(
          "h-11 w-full rounded-full bg-surface pr-11 pl-10 text-base text-ink placeholder:text-ink-3 md:text-sm",
          "ring-1 ring-transparent transition-[box-shadow,background-color] duration-150 ease-out ring-inset",
          "hover:bg-surface-2 focus-visible:bg-bg focus-visible:ring-2 focus-visible:ring-accent focus-visible:outline-none",
        )}
      />
      {value ? (
        <button
          type="button"
          aria-label="Clear search"
          onClick={() => {
            setValue("");
            close();
            inputRef.current?.focus();
          }}
          className="absolute top-1/2 right-1 inline-flex size-9 -translate-y-1/2 items-center justify-center rounded-full text-ink-3 hover:text-ink"
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      ) : null}

      <div
        className={cn(
          "absolute inset-x-0 top-full z-50 mt-2 overflow-hidden rounded-2xl bg-bg shadow-pop ring-1 ring-hairline",
          showList ? "animate-fade-in" : "hidden",
        )}
      >
        <ul id={listId} role="listbox" aria-label="Suggestions" className="max-h-[min(26rem,60dvh)] overflow-y-auto p-1.5">
          {suggestions.map((suggestion, index) => (
            <li
              key={`${suggestion.kind}-${suggestion.href}-${index}`}
              id={`${listId}-${index}`}
              role="option"
              aria-selected={index === activeIndex}
              // Keep focus in the input so the list does not close before the click lands.
              onMouseDown={(event) => event.preventDefault()}
              onMouseEnter={() => setActive(index)}
              onClick={() => choose(suggestion)}
              className={cn(
                "flex min-h-11 cursor-pointer items-center gap-3 rounded-control px-3 py-2 text-sm",
                index === activeIndex && "bg-surface-2",
              )}
            >
              {suggestion.item ? (
                <span className="relative size-10 shrink-0 overflow-hidden rounded-lg bg-well">
                  <img
                    src={suggestion.item.image}
                    alt=""
                    loading="lazy"
                    decoding="async"
                    referrerPolicy="no-referrer"
                    className="absolute inset-0 size-full object-contain mix-blend-multiply"
                  />
                </span>
              ) : (
                <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-surface text-ink-3">
                  <Search className="size-4" aria-hidden="true" />
                </span>
              )}
              <span className="min-w-0 flex-1">
                <span className="line-clamp-1 text-ink">{suggestion.text}</span>
                <span className="block text-xs text-ink-3">
                  {KIND_LABEL[suggestion.kind] ?? "Suggestion"}
                  {suggestion.item ? ` · ${formatMoney(suggestion.item.price)}` : ""}
                </span>
              </span>
            </li>
          ))}
        </ul>
        {showList && suggestions.length === 0 ? (
          <p className="px-4 pt-1 pb-4 text-sm text-ink-3">
            No suggestions. Press Enter to search for “{value.trim()}”.
          </p>
        ) : null}
        <p role="status" className="sr-only">
          {showList ? `${suggestions.length} suggestions available.` : ""}
        </p>
      </div>
    </form>
  );
}
