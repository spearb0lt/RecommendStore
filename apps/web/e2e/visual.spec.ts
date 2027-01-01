import fs from "node:fs";
import path from "node:path";

import { expect, test, type Page } from "./store";

/**
 * Visual regression: screenshots of six key pages, compared with committed baselines.
 *
 * The baselines are of the made-up demo catalog (`reco serve demo`). That is the only catalog whose
 * pictures and names may be committed, and the only one that is the same on every machine. Three
 * things keep a screenshot the same from run to run:
 *
 * - only the first screen of a page is captured, and recommendation rails (sampled on every
 *   request) are masked;
 * - the listing is sorted by price, not by the recommender;
 * - motion is off and fonts are loaded before the capture.
 *
 * Text is rasterised differently on each operating system, so there is one baseline set per
 * platform. Without a set for the current platform the tests are skipped, not failed. To create or
 * refresh a set, run with UPDATE_VISUAL=1 and `--update-snapshots` against a production build:
 *
 *   UPDATE_VISUAL=1 npx playwright test e2e/visual.spec.ts --update-snapshots
 */
const BASELINES = path.join(__dirname, "__screenshots__");
const haveBaselines =
  fs.existsSync(BASELINES) && fs.readdirSync(BASELINES).some((file) => file.endsWith(`-${process.platform}.png`));
const updating = process.env.UPDATE_VISUAL === "1";

async function settle(page: Page) {
  await page.waitForLoadState("networkidle", { timeout: 15_000 }).catch(() => undefined);
  await page.evaluate(() => document.fonts.ready);
}

async function capture(page: Page, name: string) {
  await settle(page);
  await expect(page).toHaveScreenshot(`${name}.png`, {
    animations: "disabled",
    mask: [page.locator("[data-rec-surface]")],
    maxDiffPixelRatio: 0.01,
  });
}

test.describe("visual regression on the demo catalog", () => {
  test.skip(({ store }) => store.kind !== "demo", "the baselines are of the demo catalog");
  test.skip(!haveBaselines && !updating, `no baselines for ${process.platform} yet`);
  test.use({ colorScheme: "light", reducedMotion: "reduce" });

  test("home", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Shop by department" })).toBeVisible();
    await expect(page.getByRole("complementary", { name: "Demo catalog" })).toBeVisible();
    await capture(page, "home");
  });

  test("listing, sorted by price", async ({ page }) => {
    await page.goto("/d/electronics?sort=price_asc");
    await expect(page.locator('main a[href^="/p/"]').first()).toBeVisible();
    await capture(page, "listing");
  });

  test("product", async ({ page, store }) => {
    await page.goto(store.productPath);
    await expect(page.getByRole("button", { name: "Add to cart", exact: true })).toBeVisible();
    await capture(page, "product");
  });

  test("cart and checkout with one product", async ({ page }) => {
    await page.goto("/cart"); // the first page load creates the visitor
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    const added = await page.request.post("/api/v1/cart/lines", { data: { item_id: 20, quantity: 1 } });
    expect(added.ok()).toBe(true);
    await page.reload();
    await expect(page.getByRole("link", { name: "Cobalt Ceramic Speaker 120" }).first()).toBeVisible();
    await capture(page, "cart");

    await page.goto("/checkout");
    await expect(page.getByRole("button", { name: "Fill with demo data" })).toBeVisible();
    await capture(page, "checkout");
  });

  test("the Lab", async ({ page }) => {
    await page.goto("/lab");
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await capture(page, "lab");
  });

  test.describe("dark theme", () => {
    test.use({ colorScheme: "dark" });

    test("home", async ({ page }) => {
      await page.goto("/");
      await expect(page.getByRole("heading", { name: "Shop by department" })).toBeVisible();
      await capture(page, "home-dark");
    });
  });
});
