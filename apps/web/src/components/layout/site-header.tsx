"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { ChevronDown, FlaskConical, Heart, Menu, ShoppingBag, User } from "lucide-react";
import { errorMessage, useDepartments, useLabState, useSession, useUpdateLabState } from "@/lib/api/hooks";
import { toast, useUi } from "@/lib/store/ui";
import { cn } from "@/lib/utils";
import { LabBar } from "@/components/lab/lab-bar";
import { Button, buttonClass } from "@/components/ui/button";
import { Dialog, DialogTrigger, DrawerContent } from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";
import { SearchBox } from "./search-box";
import { ThemeChoice, ThemeToggle } from "./theme-toggle";

function CountBadge({ count }: { count: number }) {
  if (count <= 0) return null;
  return (
    <span
      aria-hidden="true"
      className="absolute top-1 right-0.5 inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-full bg-accent px-1 text-[11px] leading-none font-semibold text-accent-ink tabular-nums"
    >
      {count > 99 ? "99+" : count}
    </span>
  );
}

function DepartmentsMenu() {
  const departments = useDepartments();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger className={buttonClass("ghost", "md", "px-3.5 data-[state=open]:bg-surface-2")}>
        Departments
        <ChevronDown className="text-ink-3" aria-hidden="true" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-64">
        <DropdownMenuLabel>Shop by department</DropdownMenuLabel>
        {departments.isPending ? (
          <div className="flex flex-col gap-2 p-3" aria-hidden="true">
            {[0, 1, 2, 3].map((row) => (
              <Skeleton key={row} className="h-5 w-full" />
            ))}
          </div>
        ) : departments.isError ? (
          <p className="px-3 py-2 text-sm text-ink-3">Departments could not be loaded.</p>
        ) : departments.data.length === 0 ? (
          <p className="px-3 py-2 text-sm text-ink-3">No departments yet.</p>
        ) : (
          departments.data.map((department) => (
            <DropdownMenuItem key={department.slug} asChild>
              <Link href={`/d/${encodeURIComponent(department.slug)}`}>{department.name}</Link>
            </DropdownMenuItem>
          ))
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** Global Lab mode switch. Persisted on the session through `PUT /v1/lab/state`. */
function LabToggle({ className }: { className?: string }) {
  const lab = useLabState();
  const update = useUpdateLabState();
  return (
    <button
      type="button"
      role="switch"
      aria-checked={lab.enabled}
      aria-label="Lab mode"
      onClick={() =>
        update.mutate(
          { enabled: !lab.enabled },
          {
            onError: (error) =>
              toast({ title: "Lab mode could not be changed", description: errorMessage(error), tone: "danger" }),
          },
        )
      }
      className={cn(
        "inline-flex h-11 shrink-0 items-center gap-2 rounded-full px-3.5 text-sm font-medium transition-colors duration-150 ease-out",
        lab.enabled ? "bg-accent-wash text-accent" : "text-ink hover:bg-surface-2",
        className,
      )}
    >
      <FlaskConical className="size-[18px]" aria-hidden="true" />
      {/* On the narrowest phones (320 px) the row has no room for the word; the switch keeps its name. */}
      <span className="max-[359px]:hidden">Lab</span>
      <span
        aria-hidden="true"
        className={cn(
          "relative hidden h-4 w-7 rounded-full transition-colors duration-150 lg:inline-block",
          lab.enabled ? "bg-accent" : "bg-field/60",
        )}
      >
        <span
          className={cn(
            "absolute top-0.5 left-0.5 size-3 rounded-full bg-white transition-transform duration-150 ease-out",
            lab.enabled && "translate-x-3",
          )}
        />
      </span>
    </button>
  );
}

function MobileMenu() {
  const [open, setOpen] = useState(false);
  const departments = useDepartments();
  const session = useSession();
  const close = () => setOpen(false);
  const link = "flex min-h-11 items-center justify-between rounded-control px-3 text-base text-ink hover:bg-surface-2";
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger aria-label="Menu" className={buttonClass("ghost", "icon", "-ml-2 md:hidden")}>
        <Menu />
      </DialogTrigger>
      <DrawerContent title="Menu" className="max-w-[340px]">
        <nav aria-label="Main" className="flex flex-col gap-6 p-4">
          <div>
            <p className="px-3 pb-1 text-xs font-medium text-ink-3">Departments</p>
            {departments.isPending ? (
              <div className="flex flex-col gap-3 p-3" aria-hidden="true">
                {[0, 1, 2, 3].map((row) => (
                  <Skeleton key={row} className="h-5 w-2/3" />
                ))}
              </div>
            ) : departments.isError ? (
              <p className="px-3 py-2 text-sm text-ink-3">Departments could not be loaded.</p>
            ) : (
              <ul>
                {departments.data.map((department) => (
                  <li key={department.slug}>
                    <Link href={`/d/${encodeURIComponent(department.slug)}`} onClick={close} className={link}>
                      {department.name}
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </div>
          <div>
            <p className="px-3 pb-1 text-xs font-medium text-ink-3">You</p>
            <ul>
              <li>
                <Link href="/account" onClick={close} className={link}>
                  Account
                  {session.data ? <span className="text-sm text-ink-3">{session.data.display_name}</span> : null}
                </Link>
              </li>
              <li>
                <Link href="/wishlist" onClick={close} className={link}>
                  Wishlist
                  {session.data && session.data.wishlist_count > 0 ? (
                    <span className="text-sm text-ink-3 tabular-nums">{session.data.wishlist_count}</span>
                  ) : null}
                </Link>
              </li>
              <li>
                <Link href="/orders" onClick={close} className={link}>
                  Orders
                </Link>
              </li>
              <li>
                <Link href="/compare" onClick={close} className={link}>
                  Compare
                </Link>
              </li>
            </ul>
          </div>
          <div>
            <p className="px-3 pb-1 text-xs font-medium text-ink-3">Project</p>
            <ul>
              <li>
                <Link href="/lab" onClick={close} className={link}>
                  The Lab
                </Link>
              </li>
              <li>
                <Link href="/about" onClick={close} className={link}>
                  About
                </Link>
              </li>
              <li>
                <Link href="/privacy" onClick={close} className={link}>
                  Privacy
                </Link>
              </li>
            </ul>
          </div>
          <div className="px-3">
            <p className="pb-2 text-xs font-medium text-ink-3">Theme</p>
            <ThemeChoice />
          </div>
        </nav>
      </DrawerContent>
    </Dialog>
  );
}

/**
 * Sticky site header: wordmark, departments, search, Lab switch, theme, wishlist, account, cart.
 * The Lab control bar sits directly underneath when Lab mode is on. The combined height is
 * published as `--header-h` so other sticky bars (listing filters) can sit below it.
 */
export function SiteHeader() {
  const ref = useRef<HTMLElement>(null);
  const session = useSession();
  const setCartOpen = useUi((state) => state.setCartOpen);
  const cartCount = session.data?.cart_count ?? 0;
  const wishlistCount = session.data?.wishlist_count ?? 0;

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const observer = new ResizeObserver(() => {
      document.documentElement.style.setProperty("--header-h", `${element.offsetHeight}px`);
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return (
    <header ref={ref} className="sticky top-0 z-40 border-b border-hairline bg-bg/85 backdrop-blur-md">
      <div className="container-page flex h-16 items-center gap-1 md:gap-2">
        <MobileMenu />
        <Link href="/" className="mr-1 shrink-0 text-lg font-semibold tracking-tight text-ink md:mr-3">
          RecommendStore
        </Link>
        <nav aria-label="Departments" className="hidden md:block">
          <DepartmentsMenu />
        </nav>
        <div className="mx-2 hidden min-w-0 flex-1 md:block lg:mx-6">
          <SearchBox className="mx-auto max-w-xl" />
        </div>
        <div className="ml-auto flex shrink-0 items-center md:ml-0">
          <LabToggle />
          <ThemeToggle className="hidden md:inline-flex" />
          <Link
            href="/wishlist"
            aria-label={wishlistCount > 0 ? `Wishlist, ${wishlistCount} saved` : "Wishlist"}
            className={buttonClass("ghost", "icon", "relative hidden md:inline-flex")}
          >
            <Heart aria-hidden="true" />
            <CountBadge count={wishlistCount} />
          </Link>
          <Link href="/account" aria-label="Account" className={buttonClass("ghost", "icon", "hidden md:inline-flex")}>
            <User aria-hidden="true" />
          </Link>
          <Button
            variant="ghost"
            size="icon"
            aria-label={cartCount > 0 ? `Cart, ${cartCount} ${cartCount === 1 ? "item" : "items"}` : "Cart"}
            onClick={() => setCartOpen(true)}
            data-cart-button
            className="relative -mr-2"
          >
            <ShoppingBag aria-hidden="true" />
            <CountBadge count={cartCount} />
          </Button>
        </div>
      </div>
      <div className="container-page pb-3 md:hidden">
        <SearchBox />
      </div>
      <LabBar />
    </header>
  );
}
