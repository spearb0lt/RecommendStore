import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests against a running site. They need the API (port 8000) with a loaded catalog and
 * the storefront, so they run locally, not in CI: the catalog is derived from a dataset that is not
 * committed. Start both first, or let this config start the storefront:
 *
 *   uv run --no-sync python -m reco serve api --port 8000      (repository root)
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
