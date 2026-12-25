import type { Metadata } from "next";
import { LlmView } from "./llm-view";

export const metadata: Metadata = { title: "LLM mode" };

export default function LlmPage() {
  return <LlmView />;
}
