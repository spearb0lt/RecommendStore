import type { ReactNode } from "react";

/** Long-form text pages (About, Privacy, Data attribution): one readable column. */
export function ProsePage({
  eyebrow,
  title,
  lead,
  children,
}: {
  eyebrow?: string;
  title: string;
  lead: ReactNode;
  children: ReactNode;
}) {
  return (
    <article className="container-page pt-12 md:pt-20">
      <div className="mx-auto max-w-[44rem]">
        {eyebrow ? <p className="text-sm font-medium text-ink-3">{eyebrow}</p> : null}
        <h1 className="mt-3 text-4xl md:text-5xl">{title}</h1>
        <p className="mt-6 text-lg text-ink-2 md:text-xl">{lead}</p>
        <div className="mt-12 flex flex-col gap-12">{children}</div>
      </div>
    </article>
  );
}

export function ProseSection({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="text-2xl">{title}</h2>
      <div className="mt-4 flex flex-col gap-4 text-ink-2 [&_a]:text-ink [&_a]:underline [&_a]:underline-offset-4 [&_li]:pl-1 [&_strong]:font-medium [&_strong]:text-ink [&_ul]:flex [&_ul]:list-disc [&_ul]:flex-col [&_ul]:gap-2 [&_ul]:pl-5">
        {children}
      </div>
    </section>
  );
}

/** A clearly marked placeholder for a value the project owner still has to supply. */
export function TodoPlaceholder({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-2 rounded-control bg-warning-wash px-2.5 py-1 font-mono text-sm text-warning">
      <span className="font-semibold">TODO</span>
      {children}
    </span>
  );
}
