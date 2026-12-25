import type { Metadata } from "next";
import Link from "next/link";
import { ProsePage, ProseSection, TodoPlaceholder } from "@/components/layout/prose";

export const metadata: Metadata = {
  title: "Data attribution",
  description: "Where the RecommendStore catalog comes from, and how to request a takedown.",
};

export default function DataAttributionPage() {
  return (
    <ProsePage
      eyebrow="Data attribution"
      title="Where the catalog comes from."
      lead="Every product, photo, price, rating and review on this site comes from a public research dataset. None of it was created by this project, and none of it is a live listing."
    >
      <ProseSection title="The dataset">
        <p>
          The catalog is derived from the <strong>Amazon Reviews 2023</strong> dataset, collected and published by the{" "}
          <strong>McAuley Lab at the University of California San Diego</strong>.
        </p>
        <ul>
          <li>
            Dataset site:{" "}
            <a href="https://amazon-reviews-2023.github.io/" target="_blank" rel="noreferrer noopener">
              amazon-reviews-2023.github.io
            </a>
          </li>
          <li>
            Dataset card:{" "}
            <a
              href="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
              target="_blank"
              rel="noreferrer noopener"
            >
              huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
            </a>
          </li>
        </ul>
        <p>
          The store shows a filtered slice of the dataset: products that have a title, a price, a photo and a category.
        </p>
      </ProseSection>

      <ProseSection title="Not affiliated with Amazon">
        <p>
          RecommendStore is an independent, <strong>non-commercial research demo</strong>. It is not affiliated with,
          endorsed by or sponsored by Amazon, and it uses no Amazon branding. Product names and brands belong to their
          respective owners.
        </p>
      </ProseSection>

      <ProseSection title="Prices, ratings and reviews">
        <ul>
          <li>
            <strong>Prices are historical dataset values in US dollars.</strong> They are not current, not converted,
            and not offers. Nothing can be bought here.
          </li>
          <li>
            Ratings, rating counts and review text are as recorded in the dataset and do not change with activity on
            this site.
          </li>
          <li>
            Bundle discounts are the one invented number. They exist to demonstrate bundle recommendations and are
            labelled as demo pricing wherever they appear.
          </li>
        </ul>
      </ProseSection>

      <ProseSection title="Photos">
        <p>
          Product photos are not copied or re-hosted. Each image is loaded directly from the URL recorded in the
          dataset. If a link stops working, a neutral placeholder is shown instead.
        </p>
      </ProseSection>

      <ProseSection title="Takedown requests">
        <p>
          If you own the rights to a product listing or photo shown here and would like it removed, write to the
          contact below with a link to the product page. It will be removed from the demo.
        </p>
        <p>
          {/* TODO(owner): replace this placeholder with the real takedown contact email before launch. */}
          <TodoPlaceholder>takedown contact email not set yet</TodoPlaceholder>
        </p>
      </ProseSection>

      <ProseSection title="Other data used by the project">
        <p>
          Some results in <Link href="/lab">the Lab</Link> come from separate benchmark datasets or from a simulator
          rather than from this catalog. They are labelled where they appear, and anything trained on simulated
          shopper behaviour is tagged as such.
        </p>
      </ProseSection>
    </ProsePage>
  );
}
