import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests against a running site: the API on port 8000 and the storefront. The API can
 * serve the real catalog (local only: it is derived from a dataset that is not committed) or the
 * made-up demo catalog, which is what CI uses. `e2e/store.ts` adapts the tests to whichever it
 * finds. Start the API first, then let this config start the storefront:
 *
 *   uv run --no-sync python -m reco serve api --port 8000      (repository root; real catalog)
 *   uv run --no-sync python -m reco serve demo --port 8000     (or: the demo catalog)
 *   npm run e2e                                                 (apps/web)
 *
 * The installed Chrome is used, so no browser download is needed. Every test starts as a new
 * anonymous visitor; the orders and events it leaves behind belong to that visitor only.
 */
const baseURL = process.env.E2E_BASE_URL ?? "http://localhost:3000";

export default defineConfig({
  testDir: "./e2e",
  timeout: 90_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  outputDir: "./e2e/.results",
  // Screenshot baselines, one per project and operating system (fonts are rasterised differently).
  snapshotPathTemplate: "{testDir}/__screenshots__/{arg}-{projectName}-{platform}{ext}",
  use: {
    baseURL,
    channel: "chrome",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], channel: "chrome" } },
    { name: "phone", use: { ...devices["Pixel 7"], channel: "chrome" } },
  ],
  webServer: {
    command: "npm run dev -- --port 3000",
    url: baseURL,
    reuseExistingServer: true,
    timeout: 120_000,
  },
});
