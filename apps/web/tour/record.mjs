/**
 * A scripted tour of the running store, recorded as a video with captions.
 *
 *   node tour/record.mjs [--base http://localhost:3000] [--out ../../artifacts/tour] [--no-encode]
 *
 * It drives the installed Chrome through the store the way a visitor would (search, product,
 * cart, checkout, then the Lab) and writes, into the output folder:
 *
 *   tour.mp4    the recording, 1920 x 1080, H.264, captions drawn into the picture
 *   tour.vtt    the same captions as a WebVTT track, with the times they were shown
 *   preview.gif a faster, smaller animation of five of the scenes, for a README
 *
 * The pictures come from Chrome's own screencast (one frame whenever the page changes) and are
 * put together by the ffmpeg on the PATH; without one, the frames and their timing file stay in
 * `frames/` and the command to run is printed. Playwright's video recorder is not used: it needs
 * a download of its own.
 *
 * The tour adapts to the store it finds, like the browser tests: the made-up demo catalog
 * (`reco serve demo`) or the real one. A recording of the real catalog shows product photos and
 * names from the dataset, which is not committed to this repository; the output folder is outside
 * version control for that reason. Only a recording of the demo catalog belongs in `docs/`.
 */
import { chromium } from "@playwright/test";
import { spawnSync } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { cues, FPS, frameList, toVtt } from "./captions.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const at = args.indexOf(name);
  return at >= 0 && args[at + 1] ? args[at + 1] : fallback;
};
const base = option("--base", "http://localhost:3000").replace(/\/$/, "");
const out = path.resolve(option("--out", path.join(here, "..", "..", "..", "artifacts", "tour")));
const encode = !args.includes("--no-encode");
const SIZE = { width: 1280, height: 720 };
const SCALE = 1.5; // device pixels per CSS pixel: frames of 1920 x 1080

/** Runs in every document of the tour's browser: the caption bar and a pointer that can be seen. */
function overlay() {
  const CAPTION = "tour-caption";
  const POINTER = "tour-pointer";
  const place = (dot, x, y) => {
    dot.style.transform = `translate(${x - 11}px, ${y - 11}px)`;
  };
  const build = () => {
    if (!document.body || document.getElementById(CAPTION)) return;
    const bar = document.createElement("div");
    bar.id = CAPTION;
    bar.setAttribute("aria-hidden", "true");
    bar.style.cssText =
      "position:fixed;left:50%;bottom:26px;transform:translateX(-50%);width:max-content;max-width:940px;" +
      "padding:12px 22px;border-radius:14px;background:rgba(17,17,20,.93);color:#fff;" +
      "border:1px solid rgba(255,255,255,.3);" + // the bar must stand out on the dark theme too
      "font:500 20px/1.35 system-ui,'Segoe UI',sans-serif;text-align:center;z-index:2147483647;" +
      "pointer-events:none;box-shadow:0 10px 34px rgba(0,0,0,.28)";
    const text = sessionStorage.getItem(CAPTION) ?? "";
    bar.textContent = text;
    bar.style.display = text ? "block" : "none";
    const dot = document.createElement("div");
    dot.id = POINTER;
    dot.setAttribute("aria-hidden", "true");
    dot.style.cssText =
      "position:fixed;left:0;top:0;width:22px;height:22px;border-radius:50%;background:rgba(43,92,255,.32);" +
      "border:2px solid rgba(43,92,255,.95);z-index:2147483647;pointer-events:none;will-change:transform";
    const [x, y] = (sessionStorage.getItem(POINTER) ?? "640,360").split(",").map(Number);
    place(dot, x, y);
    document.body.append(bar, dot);
  };
  addEventListener(
    "mousemove",
    (event) => {
      sessionStorage.setItem(POINTER, `${event.clientX},${event.clientY}`);
      const dot = document.getElementById(POINTER);
      if (dot) place(dot, event.clientX, event.clientY);
    },
    true,
  );
  window.__tourCaption = (text) => {
    sessionStorage.setItem(CAPTION, text);
    build();
    const bar = document.getElementById(CAPTION);
    if (bar) {
      bar.textContent = text;
      bar.style.display = text ? "block" : "none";
    }
  };
  // after the page has drawn itself, so the store's own markup is what React finds first
  if (document.readyState === "complete") build();
  else addEventListener("load", build);
}

const health = await fetch(`${base}/api/healthz`).then((r) => (r.ok ? r.json() : null), () => null);
if (!health) {
  console.error(`The store is not reachable at ${base} (its /api/healthz did not answer). Start the API and the storefront first.`);
  process.exit(1);
}
const demo = health.dataset_version === "synthetic";
const typo = demo ? "wireles speeker" : "blutooth speeker";

const frameDir = path.join(out, "frames");
rmSync(out, { recursive: true, force: true });
mkdirSync(frameDir, { recursive: true });
const browser = await chromium.launch({ channel: "chrome" });
const context = await browser.newContext({
  baseURL: base,
  viewport: SIZE,
  deviceScaleFactor: SCALE,
  colorScheme: "light",
});
await context.addInitScript(overlay);
const page = await context.newPage();

// Chrome sends a frame whenever the picture changes, with the time it was drawn.
const frames = [];
const screen = await context.newCDPSession(page);
screen.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
  const name = `f${String(frames.length).padStart(6, "0")}.jpg`;
  writeFileSync(path.join(frameDir, name), Buffer.from(data, "base64"));
  frames.push({ name, at: metadata.timestamp * 1000 });
  screen.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
});
await screen.send("Page.startScreencast", { format: "jpeg", quality: 93, everyNthFrame: 1 });
const started = Date.now();
const shown = [];

const pause = (ms) => page.waitForTimeout(ms);

/**
 * Show a caption (and note when, for the caption track). An empty text clears it. A scene whose
 * caption is marked `preview` is also part of the short animation.
 */
async function caption(text, { preview = false } = {}) {
  shown.push({ at: Date.now() - started, text, preview });
  await page.evaluate((t) => window.__tourCaption?.(t), text);
}

async function go(url) {
  await page.goto(url, { waitUntil: "networkidle" });
  await page.evaluate((t) => window.__tourCaption?.(t), shown.at(-1)?.text ?? "");
}

/** Glide the pointer to the middle of an element. */
async function pointAt(locator) {
  await locator.scrollIntoViewIfNeeded();
  const box = await locator.boundingBox();
  if (box) await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2, { steps: 28 });
  await pause(220);
}

async function click(locator) {
  await pointAt(locator);
  await locator.click();
}

/** Scroll so that an element sits a little below the sticky header, smoothly. */
async function scrollTo(locator, offset = 150) {
  await locator.first().waitFor({ state: "attached" });
  await locator.first().evaluate((element, gap) => {
    const top = element.getBoundingClientRect().top + window.scrollY - gap;
    window.scrollTo({ top, behavior: "smooth" });
  }, offset);
  await pause(1100);
}

/** Pick an option of one of the store's select boxes. */
async function choose(box, option) {
  await click(box);
  await click(page.getByRole("option", { name: option }).first());
  await pause(300);
}

// 1. Home
await go("/");
await pause(600);
await caption("RecommendStore: a store where every recommendation rail is served by a policy you can inspect and switch.");
await pause(3800);
await caption("The home page: picked for you, trending now, and bundles priced together.", { preview: true });
await scrollTo(page.getByRole("heading", { name: "Picked for you" }));
await pause(2200);
await scrollTo(page.getByRole("heading", { name: "Bundle deals" }));
await pause(2600);

// 2. Search, misspelt
await page.evaluate(() => window.scrollTo({ top: 0, behavior: "smooth" }));
await pause(900);
await caption("Search corrects a misspelt query and still finds the products.");
const search = page.getByRole("combobox", { name: "Search products" }).first();
await click(search);
await search.pressSequentially(typo, { delay: 75 });
await pause(500);
await page.keyboard.press("Enter");
await page.waitForURL(/\/search\?/);
await page.locator('main a[href^="/p/"]').first().waitFor();
await pause(3000);

// 3. Product page
await caption("A product page: what is bought together with it, as a bundle, and similar items.", { preview: true });
await click(page.locator('main a[href^="/p/"]').first());
await page.waitForURL(/\/p\/\d+/);
await page.getByRole("heading", { level: 1 }).waitFor();
await pause(2000);
await scrollTo(page.getByRole("heading", { name: "Frequently bought together" }));
await pause(2600);
await scrollTo(page.getByRole("heading", { name: "Similar items" }));
await pause(2600);

// 4. Save, add to cart
await page.evaluate(() => window.scrollTo({ top: 0, behavior: "smooth" }));
await pause(900);
await caption("Adding to the cart asks for what goes well with it.");
await click(page.getByRole("button", { name: "Save", exact: true }));
await pause(500);
await click(page.getByRole("button", { name: "Add to cart", exact: true }));
await page.getByText("Added to cart").waitFor();
await pause(3200);
await click(page.getByRole("button", { name: "View cart" }));
await pause(1400);
await click(page.getByRole("link", { name: "View cart" }));
await page.waitForURL(/\/cart$/);
await pause(2400);

// 5. Checkout
await caption("Checkout is simulated: a demo address and a demo wallet, no card fields.");
await go("/checkout");
await pause(800);
await click(page.getByRole("button", { name: "Fill with demo data" }));
await pause(1200);
await click(page.getByRole("button", { name: "Pay with demo wallet" }));
await page.getByRole("heading", { name: "Thank you. Your demo order is in." }).waitFor();
await pause(2800);

// 6. The Lab
await caption("The Lab shows the working. Lab mode puts a control bar on every page.");
await go("/lab");
await pause(1600);
await click(page.getByRole("button", { name: "Turn Lab mode on" }));
await pause(2400);

// 7. Shop as a stored shopper
await caption("Shop as a stored shopper: the same models now score that shopper's history.");
await go("/lab/personas");
await pause(1200);
const personas = page.getByRole("button", { name: /^Shop as / });
await click(personas.nth(Math.min(2, (await personas.count()) - 1)));
await pause(1800);
await go("/");
await scrollTo(page.getByRole("heading", { name: "Picked for you" }));
await pause(2800);

// 8. Inspector
await caption("The inspector: which retrievers proposed an item, its rank at every stage, and the propensity that is logged.", { preview: true });
await click(page.getByRole("switch", { name: "Inspector" }));
await pause(1500);
await scrollTo(page.getByRole("heading", { name: "Picked for you" }), 260);
await click(page.getByRole("button", { name: /^Why was/ }).first());
await pause(5200);
await page.keyboard.press("Escape");
await pause(500);

// 9. Switch the policy behind a surface
await caption("Switch the policy behind one surface, for this session only.", { preview: true });
await click(page.getByRole("button", { name: /^Policies/ }));
const dialog = page.getByRole("dialog");
await dialog.waitFor();
await pause(900);
await choose(dialog.getByRole("combobox").nth(1), "Most popular");
await click(dialog.getByRole("button", { name: "Set override" }));
await pause(1800);
await page.keyboard.press("Escape");
await pause(600);
await scrollTo(page.getByRole("heading", { name: "Picked for you" }));
await page.getByText(/Ranked by\s+Most popular/).first().waitFor({ timeout: 15_000 });
await pause(3400);

// 10. Side by side
await caption("Side by side: two policies on the same shopper and the same surface.", { preview: true });
await go("/lab/compare");
await pause(1400);
await click(page.getByRole("button", { name: "Compare", exact: true }));
await page.getByText("Items in both lists").waitFor();
await scrollTo(page.getByText("Items in both lists"), 240);
await pause(4200);

// 11. Real catalog only: the measured results (the demo catalog has none to show)
if (!demo) {
  await caption("The leaderboard: every model scored on the held-out test period, with intervals.");
  await go("/lab/leaderboard");
  await pause(900);
  await click(page.getByRole("radio", { name: "Test", exact: true })); // the page opens on validation
  await pause(4400);
}

// 12. Themes
await caption("Light and dark themes.");
await click(page.getByRole("button", { name: "Theme" }));
await click(page.getByRole("menuitemradio", { name: "Dark" }));
await pause(900);
await page.keyboard.press("Escape");
await go("/");
await pause(2600);
await caption(
  demo
    ? "This recording uses the made-up demo catalog. Code and write-up: github.com/spearb0lt/RecommendStore"
    : "Code and write-up: github.com/spearb0lt/RecommendStore",
);
await pause(4200);

const ended = Date.now();
await screen.send("Page.stopScreencast").catch(() => {});
await context.close();
await browser.close();

// Times are counted from the first frame, which is where the video starts.
const zero = frames[0]?.at ?? started;
const length = ended - zero;
const timed = frames.map((frame) => ({ name: frame.name, at: frame.at - zero }));
const track = cues(
  shown.map((entry) => ({ ...entry, at: Math.max(0, entry.at + started - zero) })),
  length,
);
const list = path.join(frameDir, "frames.txt");
const cut = path.join(frameDir, "preview.txt");
writeFileSync(list, frameList(timed, length), "utf8");
writeFileSync(cut, frameList(timed, length, FPS, track.filter((cue) => cue.preview)), "utf8");
writeFileSync(path.join(out, "tour.vtt"), toVtt(track), "utf8");
console.log(`${(length / 1000).toFixed(0)} s, ${frames.length} frames, on the ${demo ? "demo" : "real"} catalog`);

const mp4 = path.join(out, "tour.mp4");
const gif = path.join(out, "preview.gif");
const from = (file) => ["-f", "concat", "-safe", "0", "-i", file];
const jobs = [
  [...from(list), "-vf", `fps=${FPS},scale=1920:1080:flags=lanczos`, "-c:v", "libx264", "-preset", "slow", "-crf", "19",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", mp4], // prettier-ignore
  // The preview: the marked scenes at twice the speed, 8 frames a second, 760 pixels wide, a
  // palette of its own.
  [...from(cut), "-vf", "setpts=PTS/2,fps=8,scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];" +
      "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", gif], // prettier-ignore
];
let encoded = encode;
for (const job of encode ? jobs : []) {
  const run = spawnSync("ffmpeg", ["-y", "-loglevel", "error", ...job], { stdio: "inherit" });
  if (run.error || run.status !== 0) {
    console.log(run.error ? "ffmpeg is not on the PATH." : `ffmpeg failed (${run.status}).`);
    encoded = false;
    break;
  }
  console.log(job.at(-1));
}
if (encoded) rmSync(frameDir, { recursive: true, force: true });
else console.log(`The frames are in ${frameDir}. To put them together:\n  ffmpeg ${jobs[0].join(" ")}`);
