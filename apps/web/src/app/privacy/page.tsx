import type { Metadata } from "next";
import Link from "next/link";
import { ResetHistoryButton } from "@/components/account/reset-history";
import { ProsePage, ProseSection } from "@/components/layout/prose";

export const metadata: Metadata = {
  title: "Privacy",
  description: "Exactly what RecommendStore logs about a visitor, and how to delete it.",
};

export default function PrivacyPage() {
  return (
    <ProsePage
      eyebrow="Privacy"
      title="What this demo remembers about you."
      lead="As little as a recommender needs: an anonymous ID and what you did with the products you were shown. You can delete it whenever you like."
    >
      <ProseSection title="What is logged">
        <ul>
          <li>
            <strong>An anonymous visitor ID.</strong> A random identifier kept in an http-only cookie. It is not tied
            to your name, your device or any other site.
          </li>
          <li>
            <strong>Recommendations shown.</strong> For each rail: which products were shown, in what order, and which
            policy chose them.
          </li>
          <li>
            <strong>What you did with them.</strong> Views (a product tile that stayed on screen), clicks, time spent
            on a product page, additions to the cart or wishlist, removals, and simulated purchases.
          </li>
        </ul>
        <p>
          These events are what personalise your recommendations and what the project uses to evaluate its policies.
        </p>
      </ProseSection>

      <ProseSection title="What is not collected">
        <ul>
          <li>
            <strong>No payment data.</strong> Checkout is simulated and has no card or bank fields at all.
          </li>
          <li>
            <strong>No advertising or analytics trackers.</strong> There are no third-party analytics scripts, and
            fonts are served from this site.
          </li>
          <li>
            <strong>No real address is needed.</strong> The checkout form can be filled with obviously fake demo data
            using one button, and you should not enter a real address.
          </li>
        </ul>
      </ProseSection>

      <ProseSection title="Optional account">
        <p>
          You can browse and &ldquo;buy&rdquo; without an account. If you create one, the store keeps your email
          address, a name, and a hashed password so that your history follows you between visits. Do not reuse a
          password from another service.
        </p>
      </ProseSection>

      <ProseSection title="Kept in your browser only">
        <p>
          Your theme choice, the compare list and the &ldquo;recently viewed&rdquo; row are stored in this
          browser&rsquo;s local storage and are never sent to the server. The optional assistant key in the Lab is
          held in memory only and disappears when you leave the page.
        </p>
      </ProseSection>

      <ProseSection title="Product photos">
        <p>
          Product photos are loaded directly from the dataset&rsquo;s image host, so that host sees a request from
          your browser for each photo. The request is sent without a referrer.
        </p>
      </ProseSection>

      <ProseSection title="Delete your history">
        <p>
          This deletes the events logged for your visitor ID and empties your cart and wishlist. Recommendations then
          start again from nothing. Your <Link href="/account">account page</Link> has the same button, and shows what
          is logged for you: how many events of each kind, your latest actions, and the latest recommendation lists
          you were shown.
        </p>
        <div>
          <ResetHistoryButton variant="secondary" />
        </div>
      </ProseSection>
    </ProsePage>
  );
}
