import { test as base } from "@playwright/test";

/**
 * The browser tests run against either store: the real catalog (the API with the processed dataset,
 * local only) or the made-up demo catalog (`reco serve demo`, which is what CI starts). The few
 * things a test needs to know about the catalog are here, chosen by what the API reports.
 */
export interface StoreFacts {
  kind: "real" | "demo";
  /** A misspelt query and the correction the store should offer for it. */
  typo: { query: string; corrected: RegExp };
  /** A query with plenty of results. */
  search: string;
  /** A product page that exists. */
  productPath: string;
}

const REAL: StoreFacts = {
  kind: "real",
  typo: { query: "blutooth speeker", corrected: /bluetooth speaker/i },
  search: "headphones",
  productPath: "/p/36286",
};

const DEMO: StoreFacts = {
  kind: "demo",
  typo: { query: "wireles speeker", corrected: /wireless speaker/i },
  search: "speaker",
  productPath: "/p/20",
};

export const test = base.extend<object, { store: StoreFacts }>({
  store: [
    async ({ playwright }, use, workerInfo) => {
      const context = await playwright.request.newContext({ baseURL: workerInfo.project.use.baseURL });
      const response = await context.get("/api/healthz");
      if (!response.ok()) throw new Error(`the store API is not reachable through the site (${response.status()})`);
      const health = (await response.json()) as { dataset_version: string | null };
      await context.dispose();
      await use(health.dataset_version === "synthetic" ? DEMO : REAL);
    },
    { scope: "worker" },
  ],
});

export { expect } from "@playwright/test";
export type { Page } from "@playwright/test";
