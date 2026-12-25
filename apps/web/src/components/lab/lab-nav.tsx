"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { LAB_NAV } from "@/lib/lab";
import { cn } from "@/lib/utils";

function NavList({ pathname }: { pathname: string | null }) {
  return (
    <nav aria-label="Lab" className="flex gap-6 lg:flex-col lg:gap-7">
      {LAB_NAV.map((group) => (
        <div key={group.title} className="shrink-0">
          <p className="px-3 pb-1.5 text-xs font-medium text-ink-3">{group.title}</p>
          <ul className="flex gap-1 lg:flex-col lg:gap-0.5">
            {group.links.map((link) => {
              const active = pathname === link.href;
              return (
                <li key={link.href}>
                  <Link
                    href={link.href}
                    aria-current={active ? "page" : undefined}
                    className={cn(
                      "flex h-9 items-center rounded-control px-3 text-sm whitespace-nowrap transition-colors duration-150 ease-out pointer-coarse:h-11",
                      active ? "bg-surface-2 font-medium text-ink" : "text-ink-2 hover:bg-surface hover:text-ink",
                    )}
                  >
                    {link.label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </nav>
  );
}

/** Left navigation of the Lab (a horizontal strip on small screens), with the current page marked. */
export function LabNav() {
  return <NavList pathname={usePathname()} />;
}

/** The same links without the current-page mark, used while the pathname is not known yet. */
export function LabNavFallback() {
  return <NavList pathname={null} />;
}
