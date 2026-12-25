import type { Metadata } from "next";
import { CompareListsView } from "./compare-lists-view";

export const metadata: Metadata = { title: "Side by side" };

export default function LabComparePage() {
  return <CompareListsView />;
}
