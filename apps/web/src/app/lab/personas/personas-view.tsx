"use client";

import Link from "next/link";
import { Check, UserRound } from "lucide-react";
import { errorMessage, useDepartments, usePersonas, useSelectPersona, useSession } from "@/lib/api/hooks";
import type { Persona } from "@/lib/api/types";
import { formatInt, pluralize } from "@/lib/format";
import { productHref } from "@/lib/rec";
import { toast } from "@/lib/store/ui";
import { cn } from "@/lib/utils";
import { PageHeader } from "@/components/layout/page-header";
import { ProductImage } from "@/components/product/product-image";
import { EmptyState, ErrorState, LoadingStatus } from "@/components/states/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

function PersonaCard({
  persona,
  active,
  busy,
  deptName,
  onSelect,
}: {
  persona: Persona;
  active: boolean;
  busy: boolean;
  deptName: (value: string) => string;
  onSelect: () => void;
}) {
  return (
    <li
      className={cn(
        "flex flex-col gap-5 rounded-tile bg-surface p-5 sm:p-6",
        active && "ring-2 ring-accent ring-inset",
      )}
    >
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-xl font-semibold tracking-tight">{persona.label}</h2>
          <p className="mt-1 text-sm text-ink-3">
            {formatInt(persona.n_interactions)} {pluralize(persona.n_interactions, "interaction")} in the dataset
          </p>
        </div>
        {active ? (
          <Badge tone="info">
            <Check className="size-3.5" aria-hidden="true" />
            Shopping as
          </Badge>
        ) : null}
      </div>

      {persona.description ? <p className="text-ink-2">{persona.description}</p> : null}

      {persona.top_departments.length > 0 ? (
        <div>
          <p className="text-xs font-medium text-ink-3">Shops mostly in</p>
          <ul className="mt-2 flex flex-wrap gap-1.5">
            {persona.top_departments.map((dept) => (
              <li key={dept}>
                <Badge>{deptName(dept)}</Badge>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {persona.sample_items.length > 0 ? (
        <div>
          <p className="text-xs font-medium text-ink-3">From their history</p>
          <ul className="mt-2 grid grid-cols-5 gap-2">
            {persona.sample_items.slice(0, 5).map((item) => (
              <li key={item.id}>
                <Link
                  href={productHref(item.id)}
                  title={item.title}
                  className="block transition-opacity duration-150 hover:opacity-80"
                >
                  <ProductImage src={item.image} alt={item.title} />
                </Link>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      <div className="mt-auto pt-1">
        <Button
          variant={active ? "secondary" : "primary"}
          disabled={busy || active}
          onClick={onSelect}
          aria-label={active ? `Shopping as ${persona.label}` : `Shop as ${persona.label}`}
        >
          {active ? "Selected" : "Shop as this persona"}
        </Button>
      </div>
    </li>
  );
}

export function PersonasView() {
  const session = useSession();
  const personas = usePersonas();
  const departments = useDepartments();
  const select = useSelectPersona();

  const current = session.data?.persona ?? null;
  const deptName = (value: string) => departments.data?.find((dept) => dept.slug === value)?.name ?? value;

  const choose = (persona: Persona | null) =>
    select.mutate(persona ? persona.id : null, {
      onSuccess: () =>
        toast({
          title: persona ? `You are now shopping as ${persona.label}` : "You are shopping as yourself again",
          description: persona
            ? "Recommendations across the store now use this history."
            : "Recommendations use your own history again.",
          tone: "success",
        }),
      onError: (error) =>
        toast({ title: "The persona could not be changed", description: errorMessage(error), tone: "danger" }),
    });

  return (
    <div>
      <PageHeader
        eyebrow="The Lab"
        title="Personas"
        description="Shop as a real, anonymised history from the dataset. Every model scores from a list of recent items, so switching persona re-personalises the whole store without retraining anything."
      />

      <section aria-label="Current identity" className="mt-8 flex flex-wrap items-center justify-between gap-4 rounded-tile bg-surface p-5 sm:p-6">
        <div className="flex min-w-0 items-center gap-4">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-full bg-surface-2 text-ink-2">
            <UserRound className="size-5" aria-hidden="true" />
          </span>
          <div className="min-w-0">
            <p className="text-sm text-ink-3">Shopping as</p>
            <p className="truncate text-lg font-semibold tracking-tight" aria-live="polite">
              {current ? current.label : "Yourself"}
            </p>
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          {current ? (
            <Button variant="secondary" disabled={select.isPending} onClick={() => choose(null)}>
              Back to myself
            </Button>
          ) : null}
          <Button asChild variant="outline">
            <Link href="/">See the store</Link>
          </Button>
        </div>
      </section>

      <p className="mt-4 max-w-3xl text-sm text-ink-3">
        To shop as a blank new visitor instead, clear your own history on the{" "}
        <Link href="/account" className="text-accent underline-offset-4 hover:underline">
          account page
        </Link>
        .
      </p>

      <div className="mt-8">
        {personas.isPending ? (
          <>
            <LoadingStatus label="Loading personas" />
            <div className="grid gap-4 md:grid-cols-2">
              {Array.from({ length: 4 }, (_, index) => (
                <Skeleton key={index} className="h-80 rounded-tile" />
              ))}
            </div>
          </>
        ) : personas.isError ? (
          <ErrorState error={personas.error} onRetry={() => void personas.refetch()} />
        ) : personas.data.length === 0 ? (
          <EmptyState
            icon={<UserRound aria-hidden="true" />}
            title="No personas are available"
            description="Personas are picked from the dataset when the catalog is built. None have been loaded on this deployment."
          />
        ) : (
          <ul className="grid gap-4 md:grid-cols-2">
            {personas.data.map((persona) => (
              <PersonaCard
                key={persona.id}
                persona={persona}
                active={current?.id === persona.id}
                busy={select.isPending}
                deptName={deptName}
                onSelect={() => choose(persona)}
              />
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
