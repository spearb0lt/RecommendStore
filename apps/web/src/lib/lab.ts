import { LAB_DOC_KINDS, type LabDocKind, type TrainedOn } from "@/lib/api/types";

/** Display names for the generic Lab documents served by `GET /v1/lab/docs/{kind}`. */
export const LAB_DOC_TITLES: Record<LabDocKind, string> = {
  ope: "Off-policy evaluation",
  bandits: "Bandits",
  presets: "Reward presets",
  rl: "Reinforcement learning",
  multitask: "Multi-task ranker",
  experiments: "Experiments",
  simulator: "Simulator",
  model_cards: "Model cards",
  data_card: "Data card",
  ablation: "Ablation",
  cold_start: "Cold start",
  rails: "Similar rails",
  complements: "Complements and bundles",
  tuning: "Tuning",
  health: "System health",
  monitors: "Recommender monitors",
  gate: "Promotion gate",
  drift: "Drift",
  loadtest: "Load test",
  registry: "Model registry",
  pipeline: "Event pipeline",
};

export function isLabDocKind(value: string): value is LabDocKind {
  return (LAB_DOC_KINDS as readonly string[]).includes(value);
}

export const LAB_NAV: Array<{ title: string; links: Array<{ href: string; label: string }> }> = [
  {
    title: "Explore",
    links: [
      { href: "/lab", label: "Overview" },
      { href: "/lab/policies", label: "Policies" },
      { href: "/lab/personas", label: "Personas" },
      { href: "/lab/compare", label: "Side by side" },
      { href: "/lab/leaderboard", label: "Leaderboard" },
      { href: "/lab/simulator", label: "Simulator playground" },
    ],
  },
  {
    title: "Analysis",
    links: LAB_DOC_KINDS.map((kind) => ({ href: `/lab/docs/${kind}`, label: LAB_DOC_TITLES[kind] })),
  },
  {
    title: "LLM",
    links: [
      { href: "/lab/llm", label: "LLM mode" },
      { href: "/lab/assistant", label: "Shopping assistant" },
    ],
  },
];

/** Where a model's training data came from. Simulated data is always called out as such. */
export function trainedOnLabel(trainedOn: TrainedOn | string): string {
  switch (trainedOn) {
    case "amazon_reviews":
      return "Amazon Reviews 2023";
    case "simulated":
      return "Trained on simulated data";
    case "benchmark":
      return "Benchmark dataset";
    case "none":
      return "No training";
    default:
      return trainedOn;
  }
}
