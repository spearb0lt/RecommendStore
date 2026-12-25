import path from "node:path";

import { expect, test, type Page, type StoreFacts } from "./store";

/**
 * Automated accessibility rules (axe-core, WCAG 2.x levels A and AA) on the key pages, in the light
 * and the dark theme. The rule that matters most here is colour contrast: it is measured on the
 * rendered page, so it covers every text and background pair the page really produces, including
 * nested ones a token table cannot see.
 *
 * An automated scan finds a subset of accessibility problems. It does not replace the keyboard test
 * (keyboard.spec.ts) or a screen-reader pass.
 */
const AXE = path.join(__dirname, "..", "node_modules", "axe-core", "axe.min.js");
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

type Target = { name: string; path: string | ((store: StoreFacts) => string); ready: (page: Page) => Promise<void> };

const heading = (level: number) => async (page: Page) => {
  await expect(page.getByRole("heading", { level }).first()).toBeVisible();
};
const products = async (page: Page) => {
  await expect(page.locator('a[href^="/p/"]').first()).toBeVisible();
};

const TARGETS: Target[] = [
  { name: "home", path: "/", ready: products },
  { name: "department", path: "/d/electronics", ready: products },
  { name: "search", path: (store) => `/search?q=${store.search}`, ready: products },
  { name: "product", path: (store) => store.productPath, ready: heading(1) },
  { name: "cart", path: "/cart", ready: heading(1) },
  { name: "wishlist", path: "/wishlist", ready: heading(1) },
  { name: "orders", path: "/orders", ready: heading(1) },
  { name: "about", path: "/about", ready: heading(1) },
  { name: "lab", path: "/lab", ready: heading(1) },
  { name: "lab policies", path: "/lab/policies", ready: heading(1) },
  { name: "lab leaderboard", path: "/lab/leaderboard", ready: heading(1) },
  { name: "lab compare", path: "/lab/compare", ready: heading(1) },
  { name: "lab document", path: "/lab/docs/ope", ready: heading(1) },
];

type Violation = { id: string; impact: string | null; nodes: { target: string[]; summary: string }[] };

async function scan(page: Page): Promise<Violation[]> {
  await page.addScriptTag({ path: AXE });
  return page.evaluate(async (tags) => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const axe = (window as any).axe;
    const result = await axe.run(document, { runOnly: { type: "tag", values: tags }, resultTypes: ["violations"] });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    return result.violations.map((v: any) => ({
      id: v.id,
      impact: v.impact,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      nodes: v.nodes.map((n: any) => ({ target: n.target, summary: n.failureSummary })),
    }));
  }, TAGS);
}

function describeViolations(violations: Violation[]): string {
  return violations
    .flatMap((v) => v.nodes.map((n) => `${v.id} (${v.impact}): ${n.target.join(" ")}\n    ${n.summary.replace(/\n\s*/g, " | ")}`))
    .join("\n");
}

for (const scheme of ["light", "dark"] as const) {
  test.describe(`accessibility rules, ${scheme} theme`, () => {
    // Entrance animations fade content in; a scan in the middle of a fade measures a half-transparent
    // colour. With reduced motion the finished state is there at once.
    test.use({ colorScheme: scheme, reducedMotion: "reduce" });

    for (const target of TARGETS) {
      test(`${target.name} has no WCAG A or AA violation axe can detect`, async ({ page, store }) => {
        await page.goto(typeof target.path === "string" ? target.path : target.path(store));
        await target.ready(page);
        await expect(page.locator("html")).toHaveAttribute("data-theme", scheme);
        // Let late content (recommendation rails, charts) arrive before the scan. A page whose
        // product photos are slow never goes fully idle, so the wait is bounded: the scan then runs
        // on what is rendered, which already passed the `ready` check above.
        await page.waitForLoadState("networkidle", { timeout: 15_000 }).catch(() => undefined);
        const violations = await scan(page);
        expect(violations, describeViolations(violations)).toEqual([]);
      });
    }
  });
}
