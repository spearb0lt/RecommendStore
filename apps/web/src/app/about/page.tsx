import type { Metadata } from "next";
import Link from "next/link";
import { ProsePage, ProseSection } from "@/components/layout/prose";

export const metadata: Metadata = {
  title: "About",
  description: "What RecommendStore is: a non-commercial research demo of recommender systems.",
};

export default function AboutPage() {
  return (
    <ProsePage
      eyebrow="About"
      title="A research demo, not a shop."
      lead="RecommendStore is a non-commercial portfolio project about recommender systems. It looks like an online store so that the recommendations have somewhere real to live, but nothing here can be bought."
    >
      <ProseSection title="What it is">
        <p>
          A multi-department storefront whose every recommendation surface (the rails on the home page, the similar
          items on a product page, the suggestions in the cart) is filled by a recommender policy. Which policy fills
          which surface is configuration, and you can change it yourself in <Link href="/lab">the Lab</Link>.
        </p>
        <p>
          The Lab also shows how each policy performs in offline evaluation, lets you compare two policies on the same
          context, and can explain why a particular product was shown to you.
        </p>
      </ProseSection>

      <ProseSection title="What it is not">
        <ul>
          <li>
            <strong>Not a real store.</strong> Checkout is simulated. The only payment method is a pretend &ldquo;demo
            wallet&rdquo;. No card or bank details are ever requested, no payment data is collected, and nothing is
            shipped.
          </li>
          <li>
            <strong>Not affiliated with Amazon.</strong> The catalog is derived from a public research dataset; see{" "}
            <Link href="/data-attribution">Data attribution</Link>.
          </li>
          <li>
            <strong>Not current pricing.</strong> Prices are historical values recorded in the dataset, in US dollars.
            They are shown as they are and are never converted or discounted. The one exception is a bundle offer,
            whose discount is invented for the demo and labelled as demo pricing.
          </li>
        </ul>
      </ProseSection>

      <ProseSection title="Honest labels">
        <p>
          Every rail names the policy that ranked it. When a policy was trained on simulated shopper behaviour rather
          than on the dataset, the rail carries a &ldquo;trained on simulated data&rdquo; tag. Ratings and review
          counts come from the dataset and are not live.
        </p>
      </ProseSection>

      <ProseSection title="What is logged">
        <p>
          An anonymous visitor ID, the recommendations you were shown, and what you did with them. The details, and a
          button to delete it all, are on the <Link href="/privacy">Privacy</Link> page.
        </p>
      </ProseSection>
    </ProsePage>
  );
}
