import { expect, test, type Page } from "./store";

/** The page must never scroll sideways: the check behind the phone-layout fixes. */
async function expectNoSidewaysScroll(page: Page) {
  const [scroll, client] = await page.evaluate(() => [
    document.documentElement.scrollWidth,
    document.documentElement.clientWidth,
  ]);
  expect(scroll, `sideways scroll on ${page.url()}`).toBeLessThanOrEqual(client);
}

test("a visitor can browse, search, save, add to cart and check out", async ({ page, store }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));

  // Home: the hero, and at least one recommendation rail with products in it.
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Trending now" })).toBeVisible();
  // The home page's deals: priced bundles, with a button that adds the whole bundle.
  await expect(page.getByRole("heading", { name: "Bundle deals" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Add bundle/ }).first()).toBeVisible();
  await expectNoSidewaysScroll(page);

  // Search, with a typo: the store corrects it and still finds products.
  await page.goto(`/search?q=${encodeURIComponent(store.typo.query)}`);
  const results = page.locator('a[href^="/p/"]');
  await expect(results.first()).toBeVisible();
  await expect(page.getByText(store.typo.corrected).first()).toBeVisible();
  await expectNoSidewaysScroll(page);

  // Product page, reached by clicking a result.
  await results.first().click();
  await expect(page).toHaveURL(/\/p\/\d+/);
  const title = (await page.getByRole("heading", { level: 1 }).innerText()).trim();
  expect(title.length).toBeGreaterThan(3);
  await expectNoSidewaysScroll(page);

  // Save it, then add it to the cart.
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByRole("button", { name: "Saved", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Add to cart", exact: true }).click();
  // "Added to cart" sheet, then the cart drawer, then the full cart page
  await expect(page.getByText("Added to cart")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Goes well with this" })).toBeVisible();
  await page.getByRole("button", { name: "View cart" }).click();
  await page.getByRole("link", { name: "View cart" }).click();
  await expect(page).toHaveURL(/\/cart$/);
  await expect(page.getByRole("link", { name: title }).first()).toBeVisible();
  await expectNoSidewaysScroll(page);

  // The wishlist holds the saved product.
  await page.goto("/wishlist");
  await expect(page.getByRole("link", { name: title }).first()).toBeVisible();
  await expectNoSidewaysScroll(page);

  // Checkout with the demo address and the demo wallet: there are no card fields to fill.
  await page.goto("/checkout");
  await page.getByRole("button", { name: "Fill with demo data" }).click();
  await expectNoSidewaysScroll(page);
  await expect(page.locator('input[autocomplete^="cc-"], input[name*="card" i]')).toHaveCount(0);
  await page.getByRole("button", { name: "Pay with demo wallet" }).click();
  await expect(page.getByRole("heading", { name: "Thank you. Your demo order is in." })).toBeVisible();
  await expect(page.getByText(title).first()).toBeVisible();
  await expectNoSidewaysScroll(page);

  // The order is in the history, the cart is empty again, and the account page shows the log.
  await page.goto("/orders");
  await expect(page.locator('a[href^="/orders/"]').first()).toBeVisible();
  await page.goto("/account");
  await expect(page.getByRole("heading", { name: "Your history" })).toBeVisible();
  await expect(page.getByText("Bought (simulated)").first()).toBeVisible();
  await expectNoSidewaysScroll(page);

  expect(errors, "uncaught errors in the page").toEqual([]);
});

/** Prices of the product tiles in the main grid, in the order shown. */
async function gridPrices(page: Page): Promise<number[]> {
  const texts = await page.locator("main h3 ~ div p.tabular-nums").allInnerTexts();
  return texts.map((text) => Number(text.replace(/[^0-9.]/g, "")));
}

test("a department listing sorts, filters and pages", async ({ page }) => {
  await page.goto("/");
  const department = page.locator('a[href^="/d/"]').first();
  await expect(department).toBeVisible();
  await department.click();
  await expect(page).toHaveURL(/\/d\//);
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  await expect(page.getByText(/[\d,]+ results/).first()).toBeVisible();
  await expectNoSidewaysScroll(page);

  // Sorted by price, with a price ceiling: both live in the address, so a link can be shared.
  const base = new URL(page.url()).pathname;
  await page.goto(`${base}?sort=price_asc&max_price=40&min_rating=4`);
  await expect(page.locator('main a[href^="/p/"]').first()).toBeVisible();
  const prices = await gridPrices(page);
  expect(prices.length).toBeGreaterThan(4);
  expect(prices).toEqual([...prices].sort((a, b) => a - b));
  expect(Math.max(...prices)).toBeLessThanOrEqual(40);

  // The next page continues where the first stopped.
  await page.getByRole("button", { name: "Next page" }).first().click();
  await expect(page).toHaveURL(/page=2/);
  await expect.poll(async () => (await gridPrices(page))[0] ?? 0).toBeGreaterThanOrEqual(prices[prices.length - 1]);
  await expectNoSidewaysScroll(page);
});

test("an unknown address gives the 404 page with a way back", async ({ page }) => {
  const response = await page.goto("/no-such-page");
  expect(response?.status()).toBe(404);
  await expect(page.getByRole("heading", { name: "This page does not exist" })).toBeVisible();
  await expect(page.locator('a[href^="/p/"]').first()).toBeVisible(); // the recovery rail
});
