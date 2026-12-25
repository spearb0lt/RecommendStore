import Link from "next/link";

const GROUPS: Array<{ title: string; links: Array<{ href: string; label: string }> }> = [
  {
    title: "Shop",
    links: [
      { href: "/", label: "Home" },
      { href: "/wishlist", label: "Wishlist" },
      { href: "/compare", label: "Compare" },
      { href: "/cart", label: "Cart" },
      { href: "/orders", label: "Orders" },
    ],
  },
  {
    title: "The Lab",
    links: [
      { href: "/lab", label: "Overview" },
      { href: "/lab/policies", label: "Policies" },
      { href: "/lab/leaderboard", label: "Leaderboard" },
      { href: "/lab/compare", label: "Side by side" },
    ],
  },
  {
    title: "Project",
    links: [
      { href: "/about", label: "About" },
      { href: "/privacy", label: "Privacy" },
      { href: "/data-attribution", label: "Data attribution" },
      { href: "/account", label: "Account" },
    ],
  },
];

export function SiteFooter() {
  return (
    <footer className="mt-24 border-t border-hairline bg-surface">
      <div className="container-page grid gap-10 py-14 md:grid-cols-[1.4fr_repeat(3,1fr)]">
        <div className="max-w-sm">
          <p className="text-lg font-semibold tracking-tight">RecommendStore</p>
          <p className="mt-3 text-sm text-ink-2">
            A non-commercial research demo. The catalog is derived from the Amazon Reviews 2023 dataset (McAuley Lab,
            UC San Diego). This site is not affiliated with Amazon. Prices are historical dataset values in USD.
            Checkout is simulated and nothing can be bought.
          </p>
        </div>
        {GROUPS.map((group) => (
          <nav key={group.title} aria-label={group.title}>
            <p className="text-sm font-medium text-ink">{group.title}</p>
            <ul className="mt-3 flex flex-col">
              {group.links.map((link) => (
                <li key={link.href}>
                  <Link
                    href={link.href}
                    className="inline-flex min-h-9 items-center text-sm text-ink-2 underline-offset-4 hover:text-ink hover:underline pointer-coarse:min-h-11"
                  >
                    {link.label}
                  </Link>
                </li>
              ))}
            </ul>
          </nav>
        ))}
      </div>
    </footer>
  );
}
