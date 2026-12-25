import type { Metadata } from "next";
import { SimulatorView } from "./simulator-view";

export const metadata: Metadata = { title: "Simulator playground" };

export default function SimulatorPage() {
  return <SimulatorView />;
}
