// Run with `npm test` (Node's own runner; Node 24 reads the TypeScript file directly).
import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { EARLY_LISTING_MAX_AGE_MS, listingStartScript, takeEarlyListing } from "./listing-start.ts";
import { HOSTED_PHOTO, PHOTO_WIDTHS, TILE_SIZES, photoSrcSet } from "./photo.ts";

const I = "https://m.media-amazon.com/images/I";
const SCRIPT = listingStartScript({
  itemsPath: "/api/v1/items",
  categoryQuery: [
    ["category_id", "0"],
    ["sort", "recommended"],
    ["page", "1"],
    ["page_size", "24"],
    ["facets", "true"],
  ],
  deptQuery: [
    ["dept", "-"],
    ["sort", "recommended"],
    ["page", "1"],
    ["page_size", "24"],
    ["facets", "true"],
  ],
  photo: { pattern: HOSTED_PHOTO, widths: PHOTO_WIDTHS, sizes: TILE_SIZES },
  photoCount: 2,
});

/**
 * Runs the inline script as a browser would on the page at `address`. `session` is what the
 * session script left on `window` (null: that script did not run); `answer` is the items
 * endpoint's reply.
 */
function open(address, { session = Promise.resolve({ visitor_id: "v" }), answer = { items: [] }, ok = true } = {}) {
  const url = new URL(address, "https://store.example");
  const fetched = [];
  const links = [];
  const window = session === null ? {} : { __recoSession: session };
  const document = {
    createElement: () => {
      const attributes = {};
      return { attributes, setAttribute: (name, value) => (attributes[name] = value) };
    },
    head: { appendChild: (link) => links.push(link.attributes) },
  };
  const fetchStub = async (target, init) => {
    fetched.push({ target, init });
    return { ok, json: async () => answer };
  };
  globalThis.window = window;
  new Function("window", "location", "document", "fetch", SCRIPT)(
    window,
    { pathname: url.pathname, search: url.search },
    document,
    fetchStub,
  );
  return { fetched, links, window };
}

afterEach(() => {
  delete globalThis.window;
});

test("a category page asks for exactly the request the listing sends", async () => {
  const page = open("/c/0010");
  const url = "/api/v1/items?category_id=10&sort=recommended&page=1&page_size=24&facets=true";
  assert.deepEqual(await takeEarlyListing(url), { items: [] });
  assert.equal(page.fetched.length, 1);
  assert.equal(page.fetched[0].target, url);
  assert.equal(page.fetched[0].init.credentials, "include");
});

test("a department page does too, with the slug written as the API client writes it", async () => {
  const page = open("/d/home%20%26%20kitchen/");
  const url = `/api/v1/items?${new URLSearchParams([
    ["dept", "home & kitchen"],
    ["sort", "recommended"],
    ["page", "1"],
    ["page_size", "24"],
    ["facets", "true"],
  ])}`;
  assert.deepEqual(await takeEarlyListing(url), { items: [] });
  assert.equal(page.fetched[0].target, url);
});

test("nothing is asked for on other pages, with a query in the address, or without a session", async () => {
  for (const address of ["/", "/p/12", "/search?q=desk", "/c/10?sort=newest", "/c/10?page=2", "/c/abc", "/c/10/x", "/d/a/b"]) {
    const page = open(address);
    assert.equal(page.window.__recoListing, undefined, address);
    assert.equal(page.fetched.length, 0, address);
  }
  assert.equal(open("/c/10", { session: null }).window.__recoListing, undefined);

  // The session request failed: the listing fetches for itself, as it does without the script.
  const page = open("/c/10", { session: Promise.resolve(null) });
  assert.equal(await page.window.__recoListing.answer, null);
  assert.equal(page.fetched.length, 0);
});

test("the answer is for the listing the page opened with, and is handed over once", async () => {
  const url = "/api/v1/items?category_id=10&sort=recommended&page=1&page_size=24&facets=true";
  open("/c/10", { answer: { items: [], total: 0 } });
  assert.deepEqual(await takeEarlyListing(url), { items: [], total: 0 });
  assert.equal(await takeEarlyListing(url), null);

  // Another request came first (a filter chosen before the scripts ran): the answer is dropped.
  open("/c/10");
  assert.equal(await takeEarlyListing(url.replace("page=1", "page=2")), null);
  assert.equal(await takeEarlyListing(url), null);

  // The scripts took over long after the page opened: the answer is too old to show.
  const late = open("/c/10");
  assert.equal(await takeEarlyListing(url, late.window.__recoListing.at + EARLY_LISTING_MAX_AGE_MS + 1), null);
  const inTime = open("/c/10");
  assert.deepEqual(await takeEarlyListing(url, inTime.window.__recoListing.at + EARLY_LISTING_MAX_AGE_MS), { items: [] });

  // A refused request hands over nothing.
  open("/c/10", { ok: false });
  assert.equal(await takeEarlyListing(url), null);

  delete globalThis.window;
  assert.equal(await takeEarlyListing(url), null);
});

test("the first tiles' photos are asked for with the srcset the photo component writes", async () => {
  const photos = [`${I}/41z17ln0ZeL._AC_.jpg`, `${I}/61koCt5nZ-L._AC_SL1000_.jpg`, `${I}/51tduqyx+oL.jpg`];
  const page = open("/c/10", { answer: { items: photos.map((image) => ({ image })) } });
  await page.window.__recoListing.answer;
  assert.equal(page.links.length, 2);
  page.links.forEach((link, index) => {
    assert.equal(link.rel, "preload");
    assert.equal(link.as, "image");
    assert.equal(link.href, photos[index]);
    assert.equal(link.imagesrcset, photoSrcSet(photos[index]));
    assert.equal(link.imagesizes, TILE_SIZES);
    assert.equal(link.fetchpriority, "high");
    assert.equal(link.referrerpolicy, "no-referrer");
  });
});

test("a photo the rule does not cover is asked for as it is, and an inline picture not at all", async () => {
  const items = [{ image: "data:image/svg+xml;base64,AAAA" }, { image: "https://example.com/a.jpg" }, { image: null }];
  const page = open("/c/10", { answer: { items } });
  await page.window.__recoListing.answer;
  assert.deepEqual(page.links, [
    { rel: "preload", as: "image", href: "https://example.com/a.jpg", fetchpriority: "high", referrerpolicy: "no-referrer" },
  ]);
  assert.equal(photoSrcSet("https://example.com/a.jpg"), undefined);
});

test("a value cannot end the script element", () => {
  const script = listingStartScript({
    itemsPath: "</script><script>alert(1)",
    categoryQuery: [["category_id", "</script>"]],
    deptQuery: [],
    photo: { pattern: /<\/script>/, widths: [], sizes: "</script>" },
    photoCount: 2,
  });
  assert.ok(!script.includes("<"));
});
