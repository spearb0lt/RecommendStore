import path from "node:path";

import { expect, test, type Page, type StoreFacts } from "./store";

/**
 * What a screen-reader user meets, checked on the accessibility tree: the things the WCAG rule scan
 * (a11y.spec.ts) does not look at. Page titles, the heading outline, landmarks and their names, how
 * a product, its rating and a bundle's price are read out, and where focus goes when the cart's
 * dialogs open and close.
 *
 * This reads what the browser exposes to assistive technology. It is not a session with a screen
 * reader: nobody has listened to these pages, and how a given reader announces them is not tested.
 */
const AXE = path.join(__dirname, "..", "node_modules", "axe-core", "axe.min.js");
// axe's structural best-practice rules; the WCAG-tagged ones run in a11y.spec.ts.
const STRUCTURE = [
  "region",
  "heading-order",
  "page-has-heading-one",
  "landmark-one-main",
  "landmark-no-duplicate-banner",
  "landmark-no-duplicate-contentinfo",
  "landmark-no-duplicate-main",
  "landmark-unique",
  "landmark-banner-is-top-level",
  "landmark-contentinfo-is-top-level",
  "landmark-complementary-is-top-level",
  "landmark-main-is-top-level",
];

const PAGES: { name: string; path: string | ((store: StoreFacts) => string) }[] = [
  { name: "home", path: "/" },
  { name: "department", path: "/d/electronics" },
  { name: "search", path: (store) => `/search?q=${store.search}` },
  { name: "product", path: (store) => store.productPath },
  { name: "cart", path: "/cart" },
  { name: "wishlist", path: "/wishlist" },
  { name: "checkout", path: "/checkout" },
  { name: "orders", path: "/orders" },
  { name: "account", path: "/account" },
  { name: "about", path: "/about" },
  { name: "lab", path: "/lab" },
  { name: "lab policies", path: "/lab/policies" },
  { name: "lab side by side", path: "/lab/compare" },
  { name: "lab personas", path: "/lab/personas" },
  { name: "lab leaderboard", path: "/lab/leaderboard" },
];

interface Outline {
  title: string;
  headings: number[];
  banners: number;
  mains: number;
  footers: number;
  navigation: string[];
  unnamedImages: number;
  structure: string[];
}

async function outline(page: Page): Promise<Outline> {
  await page.addScriptTag({ path: AXE });
  return page.evaluate(async (rules) => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const axe = (window as any).axe;
    const result = await axe.run(document, { runOnly: { type: "rule", values: rules }, resultTypes: ["violations"] });
    const named = (element: Element) => {
      const ids = element.getAttribute("aria-labelledby");
      const byId = ids ? ids.split(/\s+/).map((id) => document.getElementById(id)?.textContent ?? "").join(" ") : "";
      return (element.getAttribute("aria-label") ?? byId).trim();
    };
    const visible = (element: Element) => (element as HTMLElement).getClientRects().length > 0;
    return {
      title: document.title,
      headings: [...document.querySelectorAll("h1,h2,h3,h4,h5,h6")].filter(visible).map((h) => Number(h.tagName[1])),
      banners: document.querySelectorAll("body > header, [role=banner]").length,
      mains: document.querySelectorAll("main, [role=main]").length,
      footers: document.querySelectorAll("body > footer, [role=contentinfo]").length,
      navigation: [...document.querySelectorAll("nav, [role=navigation]")].filter(visible).map(named),
      unnamedImages: [...document.querySelectorAll("img")].filter((img) => !img.hasAttribute("alt")).length,
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      structure: result.violations.map((v: any) => `${v.id}: ${v.nodes.map((n: any) => n.target.join(" ")).join(", ")}`),
    };
  }, STRUCTURE);
}

test.describe("what a screen reader is given", () => {
  test.use({ reducedMotion: "reduce" });

  test("every page has its own title, one h1, an unbroken heading outline and named landmarks", async ({
    page,
    store,
  }) => {
    const titles = new Map<string, string>();
    for (const target of PAGES) {
      await page.goto(typeof target.path === "string" ? target.path : target.path(store));
      await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
      await page.waitForLoadState("networkidle", { timeout: 15_000 }).catch(() => undefined);
      const found = await outline(page);
      const where = `${target.name} (${page.url()})`;

      expect(found.title, `${where}: title`).toMatch(/RecommendStore/);
      expect(found.headings.filter((level) => level === 1), `${where}: h1`).toHaveLength(1);
      expect(found.headings[0], `${where}: the first heading is the h1`).toBe(1);
      // going deeper, a heading may only step down one level; coming back up, any number
      const skips = found.headings.filter((level, index) => index > 0 && level > found.headings[index - 1] + 1);
      expect(skips, `${where}: heading levels skipped (${found.headings.join(" ")})`).toEqual([]);
      expect([found.banners, found.mains, found.footers], `${where}: banner, main, footer`).toEqual([1, 1, 1]);
      expect(found.navigation.every((name) => name.length > 0), `${where}: a navigation without a name`).toBe(true);
      expect(new Set(found.navigation).size, `${where}: navigation names ${found.navigation.join(", ")}`).toBe(
        found.navigation.length,
      );
      expect(found.unnamedImages, `${where}: images without an alt attribute`).toBe(0);
      expect(found.structure, `${where}: structural rules`).toEqual([]);
      titles.set(target.name, found.title);
    }
    // a title tells the pages apart: it is what a reader announces first, and what a tab shows
    const repeated = [...titles.values()].filter((title, index, all) => all.indexOf(title) !== index);
    expect(repeated, "pages that share a title").toEqual([]);
  });

  test("a product, its rating and a bundle's price are read out in words", async ({ page, store }) => {
    await page.goto("/");
    const rail = page.getByRole("region", { name: "Picked for you" });
    const tile = rail.getByRole("listitem").first();
    const name = (await tile.getByRole("heading").innerText()).trim();
    await expect(tile.getByRole("link", { name })).toBeVisible();
    await expect(tile.getByRole("button", { name: `Save ${name} to wishlist` })).toBeAttached();
    await expect(tile.getByRole("button", { name: `Add ${name} to cart` })).toBeAttached();
    // the stars are a picture; the sentence beside them is what is read
    await expect(tile.getByText(/^(Rated \d\.\d out of 5 from [\d,]+ ratings?|No ratings yet)$/)).toBeAttached();

    const bundle = page.getByRole("region", { name: "Bundle deals" }).getByRole("listitem").first();
    await expect(bundle.getByText(/Bundle price\s*\$[\d,.]+\s*Separately\s*\$[\d,.]+\s*Save\s*\$[\d,.]+/)).toBeAttached();

    await page.goto(store.productPath);
    await expect(page.getByRole("navigation", { name: "Breadcrumb" })).toBeVisible();
    const reviews = page.getByRole("region", { name: "Ratings and reviews" });
    const chart = reviews.getByRole("table", { name: "Number of ratings by star level" });
    await expect(chart.getByRole("row")).toHaveCount(5);
    for (const row of await chart.getByRole("row").all()) {
      // "5 stars 23 ratings", and one rating is "1 rating"
      expect((await row.innerText()).replace(/\s+/g, " ").trim()).toMatch(/^\d stars? ([\d,]+ ratings|1 rating)$/);
    }
    // The average is the source's figure and the bars count this store's data: when the two are
    // different sets of ratings, the page has to say so.
    const counted = (await chart.getByRole("cell").allInnerTexts())
      .map((text) => Number(text.replace(/\D/g, "")))
      .reduce((sum, value) => sum + value, 0);
    const shown = Number(((await reviews.getByText(/^[\d,]+ ratings?$/).first().innerText()).match(/[\d,]+/) ?? ["0"])[0].replace(/,/g, "")); // prettier-ignore
    const explained = reviews.getByText(/The bars show the [\d,]+ ratings? in this store.s data/);
    if (counted === shown) await expect(explained).toHaveCount(0);
    else await expect(explained).toBeVisible();
  });

  test("the cart's dialogs take focus, are named, and give focus back to the button that opened them", async ({
    page,
    store,
  }, testInfo) => {
    test.skip(testInfo.project.name === "phone", "focus is driven from a keyboard here");
    await page.goto(store.productPath);
    const add = page.getByRole("button", { name: "Add to cart", exact: true });
    const focused = () => page.evaluate(() => document.activeElement?.tagName.toLowerCase() ?? "");

    // The confirmation is a dialog with a name, and focus moves into it.
    await add.focus();
    await page.keyboard.press("Enter");
    const sheet = page.getByRole("dialog", { name: "Added to cart" });
    await expect(sheet).toBeVisible();
    await expect.poll(() => sheet.evaluate((dialog) => dialog.contains(document.activeElement))).toBe(true);
    await page.keyboard.press("Escape");
    await expect(sheet).toBeHidden();
    await expect(add).toBeFocused();

    // From the confirmation into the cart drawer: the button pressed there is gone when the drawer
    // closes, and focus must not fall to the top of the page.
    await page.keyboard.press("Enter");
    await expect(sheet).toBeVisible();
    await sheet.getByRole("button", { name: "View cart" }).press("Enter");
    const drawer = page.getByRole("dialog", { name: "Your cart" });
    await expect(drawer).toBeVisible();
    await expect.poll(() => drawer.evaluate((dialog) => dialog.contains(document.activeElement))).toBe(true);
    await expect(drawer.getByRole("group", { name: /^Quantity of / }).first()).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(drawer).toBeHidden();
    await expect(add).toBeFocused();
    expect(await focused()).not.toBe("body");

    // Opened from the header, the drawer returns to the header's button.
    const cart = page.getByRole("banner").getByRole("button", { name: /^Cart/ });
    await cart.focus();
    await page.keyboard.press("Enter");
    await expect(drawer).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(drawer).toBeHidden();
    await expect(cart).toBeFocused();

    // Saving is a toggle that says which state it is in.
    const save = page.getByRole("button", { name: /^Saved?$/ });
    await expect(save).toHaveAttribute("aria-pressed", "false");
    await save.press("Enter");
    await expect(save).toHaveAttribute("aria-pressed", "true");
    await save.press("Enter"); // leave the wishlist as it was found
    await expect(save).toHaveAttribute("aria-pressed", "false");
  });

  test("a page change made in the browser changes the title", async ({ page }) => {
    await page.goto("/");
    const home = await page.title();
    await page.getByRole("contentinfo").getByRole("link", { name: "About", exact: false }).first().click();
    await expect(page).toHaveURL(/\/about$/);
    await expect.poll(() => page.title()).not.toBe(home);
    expect(await page.title()).toMatch(/About/);
  });
});
