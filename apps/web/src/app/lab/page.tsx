import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { LAB_NAV } from "@/lib/lab";
import { LabStatus } from "./lab-status";

export const metadata: Metadata = { title: "The Lab" };

const DESCRIPTIONS: Record<string, string> = {
  "/lab/policies": "Every recommender policy, how its pipeline is assembled, and a button to serve it on a surface.",
  "/lab/personas": "Shop as a real user history from the dataset and watch the store re-personalise.",
  "/lab/compare": "The same context under two policies: both lists, their overlap and per-list metrics.",
  "/lab/leaderboard": "Offline metrics for every model, with confidence intervals and cold-start slices.",
  "/lab/simulator": "Pick policies, run them against simulated shoppers, watch reward and regret build up.",
  "/lab/docs/ope": "Estimated policy values with intervals, effective sample size and estimator agreement.",
  "/lab/docs/bandits": "Regret curves and replay results for the bandit policies.",
  "/lab/docs/presets": "One model family trained under different rewards, measured side by side.",
  "/lab/docs/rl": "Policy gradient and offline RL on simulated logs: true value against what the logs claim.",
  "/lab/docs/multitask": "One network for click, cart and purchase, against separate models, on a benchmark and on simulated logs.",
  "/lab/docs/experiments": "A/B and interleaving status, plus A/A, power and peeking demonstrations.",
  "/lab/docs/simulator": "Policies run against simulated shoppers: cumulative reward and regret.",
  "/lab/docs/model_cards": "Data, split, metrics and known limitations for each model.",
  "/lab/docs/data_card": "What is in the catalog slice and how it was selected.",
  "/lab/docs/ablation": "What each stage of the pipeline adds.",
  "/lab/docs/cold_start": "New shoppers after 0 to 5 clicks, and items nobody has bought yet.",
  "/lab/docs/rails": "Is a rail of similar products filled, and is the product a shopper turned to next in it?",
  "/lab/docs/complements": "Can a model put back an item taken out of a basket? Plus the bundle rule, measured.",
  "/lab/docs/tuning": "Trials per model, default settings against the best trial, and what a larger budget changed.",
  "/lab/docs/health": "Latency, error rate, model versions, drift and propensity monitors.",
  "/lab/docs/monitors": "Click-through, coverage, popularity, propensities and rollouts: ok, alarm or no data.",
  "/lab/docs/gate": "Which models pass the promotion rules, and which checks could not be made.",
  "/lab/docs/drift": "How far the validation and test periods moved from the training period.",
  "/lab/docs/loadtest": "Requests per second, error rate and latency percentiles per endpoint.",
  "/lab/docs/registry": "Champion and challenger per surface, and which registry aliases the gateway applied or refused.",
  "/lab/docs/pipeline": "Events from the API through Kafka into a Parquet lake, the dbt models over it, and the feature store.",
  "/lab/llm": "Switch the LLM layer between off, light and full for this session.",
  "/lab/assistant": "A conversational assistant that searches the store for you (full mode only).",
};

export default function LabOverviewPage() {
  return (
    <div>
      <header className="max-w-3xl">
        <p className="text-sm font-medium text-ink-3">The Lab</p>
        <h1 className="mt-3 text-3xl wrap-break-word sm:text-4xl md:text-5xl">See how the recommendations are made.</h1>
        <p className="mt-5 text-lg text-ink-2">
          The storefront is the demo; this is the working. Switch the policy behind any recommendation surface, change
          the reward it optimises, shop as someone else, and read the evaluation that decides which model is worth
          serving.
        </p>
      </header>

      <LabStatus />

      {LAB_NAV.map((group) => {
        const links = group.links.filter((link) => link.href !== "/lab");
        return (
          <section key={group.title} aria-labelledby={`lab-${group.title}`} className="mt-14">
            <h2 id={`lab-${group.title}`} className="text-2xl">
              {group.title}
            </h2>
            <ul className="mt-5 grid gap-3 sm:grid-cols-2 md:gap-4 xl:grid-cols-3">
              {links.map((link) => (
                <li key={link.href}>
                  <Link
                    href={link.href}
                    className="group flex h-full flex-col rounded-tile bg-surface p-6 transition-colors duration-150 ease-out hover:bg-surface-2"
                  >
                    <span className="flex items-center justify-between gap-3 text-base font-semibold tracking-tight text-ink">
                      {link.label}
                      <ArrowRight
                        className="size-4 shrink-0 text-ink-3 transition-transform duration-150 ease-out group-hover:translate-x-0.5 group-hover:text-ink"
                        aria-hidden="true"
                      />
                    </span>
                    <span className="mt-2 text-sm text-ink-2">{DESCRIPTIONS[link.href]}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        );
      })}
    </div>
  );
}
