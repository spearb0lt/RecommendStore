import { expect, test, type Page } from "./store";

/** What the keyboard focus is on, and whether it shows a focus ring. */
async function focused(page: Page) {
  return page.evaluate(async () => {
    // With reduced motion a transition lasts 0.01 ms, not zero: it ends on the next frame. A style
    // read in the same frame as the key press can still see the starting value (it did, on a slow
    // CI machine), so wait for two painted frames first.
    await new Promise<void>((done) => requestAnimationFrame(() => requestAnimationFrame(() => done())));
    const el = document.activeElement as HTMLElement | null;
    if (!el || el === document.body) return null;
    // The focus indicator is the global 2 px outline, or the 2 px ring (a spread-only box shadow)
    // that fields use; a product tile draws it around the whole tile, so the ancestors count too.
    const shows = (node: Element) => {
      const style = getComputedStyle(node);
      return (
        (style.outlineStyle !== "none" && parseFloat(style.outlineWidth) >= 2) ||
        /0px 0px 0px [2-9]px/.test(style.boxShadow)
      );
    };
    let ring = false;
    for (let node: Element | null = el, depth = 0; node && depth < 5 && !ring; node = node.parentElement, depth++) {
      ring = shows(node);
    }
    const box = el.getBoundingClientRect();
    return {
      tag: el.tagName,
      role: el.getAttribute("role"),
      text: (el.innerText || el.getAttribute("aria-label") || "").trim().slice(0, 80),
      href: el.getAttribute("href"),
      ring,
      onScreen: box.width > 0 && box.height > 0 && box.bottom > 0 && box.top < window.innerHeight,
    };
  });
}

/** Press Tab until `want` holds for the focused element; fail after `limit` presses. */
async function tabTo(page: Page, want: (f: NonNullable<Awaited<ReturnType<typeof focused>>>) => boolean, limit: number) {
  for (let i = 0; i < limit; i++) {
    await page.keyboard.press("Tab");
    const now = await focused(page);
    if (now && want(now)) return now;
  }
  throw new Error(`focus did not reach the target within ${limit} Tab presses`);
}

test.describe("keyboard", () => {
  test.skip(({ isMobile }) => isMobile, "a hardware keyboard is a desktop concern");

  test("the store can be shopped without a mouse, and focus is always visible", async ({ page, store }) => {
    // Focus styles fade in over 150 ms; with reduced motion they are there at once, so a style read
    // straight after a key press sees the finished state.
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "Trending now" })).toBeVisible();

    // The first Tab stop is the skip link, and it becomes visible when focused.
    await page.keyboard.press("Tab");
    const skip = await focused(page);
    expect(skip).toMatchObject({ text: "Skip to content", href: "#main", onScreen: true });
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/#main$/);

    // Search from the keyboard.
    await page.goto("/");
    const search = await tabTo(page, (f) => f.role === "combobox", 12);
    expect(search.ring).toBe(true);
    await page.keyboard.type(store.search);
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(new RegExp(`/search\\?q=${store.search}`));
    await expect(page.locator('main a[href^="/p/"]').first()).toBeVisible();

    // Every stop on the way to the first product shows the focus ring and is on screen.
    const stops: NonNullable<Awaited<ReturnType<typeof focused>>>[] = [];
    const product = await tabTo(
      page,
      (f) => {
        stops.push(f);
        return f.tag === "A" && !!f.href && /^\/p\/\d+/.test(f.href);
      },
      60,
    );
    expect(stops.filter((s) => !s.ring).map((s) => `${s.tag} ${s.text}`)).toEqual([]);
    expect(product.onScreen).toBe(true);
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/p\/\d+/);

    // Add to cart with Enter: the sheet takes the focus, Escape closes it and gives the focus back.
    const add = page.getByRole("button", { name: "Add to cart", exact: true });
    await add.focus();
    await page.keyboard.press("Enter");
    const sheet = page.getByRole("dialog");
    await expect(sheet).toBeVisible();
    await expect.poll(() => page.evaluate(() => !!document.activeElement?.closest('[role="dialog"]'))).toBe(true);
    await page.keyboard.press("Escape");
    await expect(sheet).toBeHidden();
    await expect(add).toBeFocused();
  });

  test("reduced motion is honoured", async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto("/");
    await expect(page.locator('a[href^="/p/"]').first()).toBeVisible();
    const slowest = await page.evaluate(() => {
      const seconds = (value: string) =>
        Math.max(...value.split(",").map((part) => (part.trim().endsWith("ms") ? parseFloat(part) / 1000 : parseFloat(part))));
      let worst = 0;
      for (const el of document.querySelectorAll("body *")) {
        const style = getComputedStyle(el);
        worst = Math.max(worst, seconds(style.transitionDuration), seconds(style.animationDuration));
      }
      return worst;
    });
    expect(slowest).toBeLessThan(0.001);
  });
});
