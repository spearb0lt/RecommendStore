import type { Metadata } from "next";
import { PersonasView } from "./personas-view";

export const metadata: Metadata = { title: "Personas" };

export default function PersonasPage() {
  return <PersonasView />;
}
