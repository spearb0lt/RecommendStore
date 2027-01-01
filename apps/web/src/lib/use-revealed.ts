import { useEffect, useRef, useState, type RefObject } from "react";

/**
 * True once the element has come into view, and from then on.
 *
 * For the entry animation of a section further down the page (`data-reveal` in `globals.css`):
 * the section stays transparent until this turns true.
 */
export function useRevealed<T extends Element>(rootMargin = "0px 0px -40px 0px"): [RefObject<T | null>, boolean] {
  const ref = useRef<T | null>(null);
  const [revealed, setRevealed] = useState(false);

  useEffect(() => {
    const element = ref.current;
    if (revealed || !element) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) setRevealed(true);
      },
      { rootMargin },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [revealed, rootMargin]);

  return [ref, revealed];
}
