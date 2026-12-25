import Link from "next/link";
import { Button } from "@/components/ui/button";
import { DepartmentTiles, HomeRails, RecentlyViewed } from "./_home/home-sections";

export default function HomePage() {
  return (
    <>
      <section aria-labelledby="hero-heading" className="container-page pt-16 pb-14 md:pt-28 md:pb-24">
        <div className="mx-auto flex max-w-4xl flex-col items-center text-center">
          <p className="text-sm font-medium text-ink-3">A recommender-systems research demo</p>
          <h1 id="hero-heading" className="mt-4 text-4xl leading-[1.04] tracking-[-0.035em] md:text-5xl">
            A store that shows its working.
          </h1>
          <p className="mt-6 max-w-2xl text-lg text-ink-2 md:text-xl">
            Browse a multi-department catalog built from a public dataset. Every recommendation is served by a policy
            you can inspect, compare and switch in the Lab.
          </p>
          <div className="mt-9 flex flex-wrap items-center justify-center gap-3">
            <Button asChild size="lg">
              <Link href="#departments">Browse departments</Link>
            </Button>
            <Button asChild size="lg" variant="secondary">
              <Link href="/lab">Open the Lab</Link>
            </Button>
          </div>
          <p className="mt-8 max-w-xl text-xs text-ink-3">
            Not a real shop: checkout is simulated, nothing can be bought, and prices are historical dataset values in
            USD.{" "}
            <Link href="/about" className="underline underline-offset-4 hover:text-ink">
              About this project
            </Link>
          </p>
        </div>
      </section>

      <section id="departments" aria-labelledby="departments-heading" className="container-page scroll-mt-40">
        <h2 id="departments-heading" className="mb-5 text-2xl md:mb-7 md:text-3xl">
          Shop by department
        </h2>
        <DepartmentTiles />
      </section>

      <div className="container-page section-pad pb-0 lg:pb-0">
        <HomeRails />
      </div>

      <RecentlyViewed />
    </>
  );
}
