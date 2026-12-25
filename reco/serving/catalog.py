"""The read-only product catalog, held in memory by the serving process.

Everything a product tile, a filter, a facet count or a search needs is here as NumPy arrays and
plain lists, so browsing never touches the database. Long text (description, bullet points, the
image gallery) stays in Postgres and is read one item at a time on the product page.

48,000 items cost roughly 40 MB resident, search index included.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from reco import config

DEPT_NAMES = {
    "electronics": "Electronics",
    "phones": "Phones & Accessories",
    "home": "Home & Kitchen",
    "beauty": "Beauty",
    "sports": "Sports & Outdoors",
    "toys": "Toys & Games",
    "games": "Video Games",
    "office": "Office",
}

NEW_ITEM_MAX_TRAIN = 5  # fewer training interactions than this: a cold-start ("new") item
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
        "your",
        "you",
        "our",
        "set",
        "pack",
        "pcs",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with a light plural fold. Deliberately simple and predictable."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if len(tok) > 3 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("es") and tok[-3] in "sxz":
            tok = tok[:-2]
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def _trigrams(term: str) -> set[str]:
    padded = f"  {term} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _edit_distance(a: str, b: str, cap: int = 3) -> int:
    """Edit distance where swapping two neighbouring letters counts as one edit ("cabel" -> "cable"),
    capped at `cap`. Transpositions are the most common typing slip, so they must not cost two."""
    if abs(len(a) - len(b)) >= cap:
        return cap
    prev2: list[int] | None = None
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            best = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if prev2 is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                best = min(best, prev2[j - 2] + 1)
            cur.append(best)
        prev2, prev = prev, cur
    return min(prev[-1], cap)


@dataclass
class Filters:
    dept: str | None = None
    category_id: int | None = None
    brands: tuple[str, ...] = ()
    min_price: float | None = None
    max_price: float | None = None
    min_rating: float | None = None


@dataclass
class SearchResult:
    ids: np.ndarray  # matching item ids, best first
    scores: np.ndarray  # text relevance, aligned with ids
    corrected_query: str | None = None


@dataclass
class Catalog:
    n_items: int
    version: str
    title: list[str]
    brand: list[str]
    image: list[str]
    price: np.ndarray  # float32
    rating: np.ndarray  # float32, NaN when unknown
    rating_count: np.ndarray  # int32
    dept_idx: np.ndarray  # int16 index into `depts`
    cat: np.ndarray  # int32 leaf category id
    cat_l1: np.ndarray  # int32 level-1 category id
    n_train: np.ndarray  # int32 training-period interactions
    popularity: np.ndarray  # float32, log1p of training interactions (never uses the test period)
    first_ts: np.ndarray  # int64 ms, first interaction seen for the item
    is_new: np.ndarray  # bool
    depts: list[str]
    cat_name: dict[int, str]
    cat_parent: dict[int, int | None]
    cat_level: dict[int, int]
    cat_dept: dict[int, str]
    cat_path: dict[int, list[str]]
    dept_cat: dict[str, int]  # department slug -> its level-0 category id
    # search index
    _vocab: dict[str, int] = field(default_factory=dict, repr=False)
    _terms: list[str] = field(default_factory=list, repr=False)
    _bm25: sp.csc_matrix | None = field(default=None, repr=False)
    _df: np.ndarray | None = field(default=None, repr=False)
    _tri: dict[str, list[int]] = field(default_factory=dict, repr=False)
    _brand_norm: dict[str, str] = field(default_factory=dict, repr=False)
    _brand_count: Counter = field(default_factory=Counter, repr=False)
    _bayes: np.ndarray | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, root: Path | None = None) -> Catalog:
        root = Path(root or config.PROCESSED)
        cols = [
            "item_idx", "dept", "title", "brand", "price", "category_id", "category_l1_id",
            "image_large", "rating_avg", "rating_count", "n_train", "first_ts",
        ]  # fmt: skip
        items = pl.read_parquet(root / "items.parquet", columns=cols).sort("item_idx")
        cats = pl.read_parquet(root / "categories.parquet")
        manifest = json.loads((root / "manifest.json").read_text())
        return cls.from_frames(items, cats, manifest.get("dataset_version", "unknown"))

    @classmethod
    def from_frames(cls, items: pl.DataFrame, cats: pl.DataFrame, version: str) -> Catalog:
        n = items.height
        assert items["item_idx"].to_list() == list(range(n)), "item_idx must be 0..n-1 in order"
        depts = sorted(
            set(items["dept"].to_list()), key=lambda d: list(DEPT_NAMES).index(d) if d in DEPT_NAMES else 99
        )
        dept_pos = {d: i for i, d in enumerate(depts)}
        cat_name, cat_parent, cat_level, cat_dept, cat_path = {}, {}, {}, {}, {}
        dept_cat: dict[str, int] = {}
        for row in cats.iter_rows(named=True):
            cid = int(row["category_id"])
            cat_name[cid] = row["name"]
            cat_parent[cid] = None if row["parent_id"] is None else int(row["parent_id"])
            cat_level[cid] = int(row["level"])
            cat_dept[cid] = row["dept"]
            if int(row["level"]) == 0:
                dept_cat[row["dept"]] = cid
        for cid in cat_name:
            path, cur = [], cid
            while cur is not None:
                path.append(cat_name[cur])
                cur = cat_parent[cur]
            cat_path[cid] = path[::-1]
        n_train = items["n_train"].fill_null(0).to_numpy().astype(np.int32)
        rating = items["rating_avg"].cast(pl.Float32).fill_null(float("nan")).to_numpy().astype(np.float32)
        first_ts = items["first_ts"].fill_null(0).to_numpy().astype(np.int64)
        self = cls(
            n_items=n,
            version=version,
            title=items["title"].to_list(),
            brand=[b or "" for b in items["brand"].to_list()],
            image=[u or "" for u in items["image_large"].to_list()],
            price=items["price"].to_numpy().astype(np.float32),
            rating=rating,
            rating_count=items["rating_count"].fill_null(0).to_numpy().astype(np.int32),
            dept_idx=np.array([dept_pos[d] for d in items["dept"].to_list()], dtype=np.int16),
            cat=items["category_id"].to_numpy().astype(np.int32),
            cat_l1=items["category_l1_id"].to_numpy().astype(np.int32),
            n_train=n_train,
            popularity=np.log1p(n_train).astype(np.float32),
            first_ts=first_ts,
            is_new=n_train < NEW_ITEM_MAX_TRAIN,
            depts=depts,
            cat_name=cat_name,
            cat_parent=cat_parent,
            cat_level=cat_level,
            cat_dept=cat_dept,
            cat_path=cat_path,
            dept_cat=dept_cat,
        )
        self._build_search_index()
        return self

    # ------------------------------------------------------------------ cards

    def card(self, i: int) -> dict[str, Any]:
        i = int(i)
        dept = self.depts[int(self.dept_idx[i])]
        r = float(self.rating[i])
        return {
            "id": i,
            "title": self.title[i],
            "brand": self.brand[i],
            "dept": dept,
            "dept_name": DEPT_NAMES.get(dept, dept.title()),
            "category_id": int(self.cat[i]),
            "category_path": self.cat_path.get(int(self.cat[i]), []),
            "price": round(float(self.price[i]), 2),
            "rating_avg": None if math.isnan(r) else round(r, 1),
            "rating_count": int(self.rating_count[i]),
            "image": self.image[i],
            "is_new": bool(self.is_new[i]),
        }

    def cards(self, ids) -> list[dict[str, Any]]:
        return [self.card(i) for i in ids]

    def valid(self, i: int) -> bool:
        return 0 <= int(i) < self.n_items

    def price_cents(self, i: int) -> int:
        return round(float(self.price[int(i)]) * 100)

    # ------------------------------------------------------------------ filters, sorting, facets

    def category_mask(self, category_id: int) -> np.ndarray:
        level = self.cat_level.get(int(category_id))
        if level is None:
            return np.zeros(self.n_items, dtype=bool)
        if level == 0:
            return self.dept_idx == self.depts.index(self.cat_dept[int(category_id)])
        if level == 1:
            return self.cat_l1 == category_id
        return self.cat == category_id

    def mask(self, f: Filters, skip: str | None = None) -> np.ndarray:
        """Boolean mask of items passing the filters. `skip` leaves one filter out (for its own facet)."""
        m = np.ones(self.n_items, dtype=bool)
        if f.dept and skip != "dept":
            m &= self.dept_idx == self.depts.index(f.dept) if f.dept in self.depts else False
        if f.category_id is not None and skip != "category":
            m &= self.category_mask(f.category_id)
        if f.brands and skip != "brand":
            wanted = {b.lower() for b in f.brands}
            m &= np.fromiter((b.lower() in wanted for b in self.brand), dtype=bool, count=self.n_items)
        if skip != "price":
            if f.min_price is not None:
                m &= self.price >= f.min_price
            if f.max_price is not None:
                m &= self.price <= f.max_price
        if f.min_rating is not None and skip != "rating":
            m &= np.nan_to_num(self.rating, nan=0.0) >= f.min_rating
        return m

    def bayes_rating(self) -> np.ndarray:
        """Rating shrunk toward the catalog mean, so 5.0 from three ratings does not top the list."""
        if self._bayes is None:
            r = np.nan_to_num(self.rating, nan=0.0)
            c = self.rating_count.astype(np.float64)
            known = c > 0
            prior = float((r[known] * c[known]).sum() / max(c[known].sum(), 1.0)) if known.any() else 0.0
            m = 50.0
            self._bayes = ((r * c + prior * m) / (c + m)).astype(np.float32)
        return self._bayes

    def sort_ids(self, ids: np.ndarray, sort: str) -> np.ndarray:
        """Stable ordering of `ids` by a non-personalised key. Ties break on item id."""
        if sort == "price_asc":
            key = (ids, self.price[ids])
        elif sort == "price_desc":
            key = (ids, -self.price[ids])
        elif sort == "rating":
            key = (ids, -self.bayes_rating()[ids])
        elif sort == "newest":
            key = (ids, -self.first_ts[ids])
        else:  # popular
            key = (ids, -self.n_train[ids].astype(np.int64))
        return ids[np.lexsort(key)]

    def facets(self, f: Filters, base: np.ndarray | None = None) -> dict[str, Any]:
        """Facet counts. Each facet is counted with its own filter removed, the usual storefront rule.

        `base` restricts everything to a set of items first (the search hits).
        """

        def scope(skip: str) -> np.ndarray:
            m = self.mask(f, skip=skip)
            return m & base if base is not None else m

        m_dept = scope("dept")
        dept_counts = np.bincount(self.dept_idx[m_dept], minlength=len(self.depts))
        departments = [
            {"value": d, "label": DEPT_NAMES.get(d, d.title()), "count": int(dept_counts[i])}
            for i, d in enumerate(self.depts)
            if dept_counts[i] > 0
        ]

        m_cat = scope("category")
        categories: list[dict[str, Any]] = []
        level = self.cat_level.get(f.category_id) if f.category_id is not None else None
        if f.category_id is not None and level is not None and level >= 1:
            # inside a level-1 or leaf category: show the leaves under the level-1 parent
            parent = f.category_id if level == 1 else self.cat_parent[f.category_id]
            m = m_cat & (self.cat_l1 == parent)
            counts = Counter(self.cat[m].tolist())
        elif f.dept or f.category_id is not None:
            counts = Counter(self.cat_l1[m_cat].tolist())
        else:
            counts = Counter()
        for cid, cnt in counts.most_common(40):
            if self.cat_level.get(cid, 0) >= 1:
                categories.append({"value": str(cid), "label": self.cat_name[cid], "count": int(cnt)})

        m_brand = scope("brand")
        brand_counts = Counter(self.brand[i] for i in np.flatnonzero(m_brand) if self.brand[i])
        selected = {b.lower() for b in f.brands}
        top = brand_counts.most_common(24)
        seen = {b.lower() for b, _ in top}
        for b in f.brands:  # a selected brand always stays visible
            if b.lower() not in seen:
                top.append((b, brand_counts.get(b, 0)))
        brands = [{"value": b, "label": b, "count": int(c)} for b, c in top if c > 0 or b.lower() in selected]

        m_price = scope("price")
        prices = self.price[m_price]
        m_rating = scope("rating")
        rr = np.nan_to_num(self.rating[m_rating], nan=0.0)
        ratings = [
            {"value": str(t), "label": f"{t} stars and up", "count": int((rr >= t).sum())}
            for t in (4, 3, 2)
            if (rr >= t).any()
        ]
        return {
            "departments": departments,
            "categories": categories,
            "brands": brands,
            "price_min": float(np.floor(prices.min())) if len(prices) else 0.0,
            "price_max": float(np.ceil(prices.max())) if len(prices) else 0.0,
            "ratings": ratings,
        }

    def department_summary(self) -> list[dict[str, Any]]:
        out = []
        for i, d in enumerate(self.depts):
            ids = np.flatnonzero(self.dept_idx == i)
            hero = int(ids[np.argmax(self.n_train[ids])]) if len(ids) else None
            out.append(
                {
                    "slug": d,
                    "name": DEPT_NAMES.get(d, d.title()),
                    "item_count": len(ids),
                    "image": self.image[hero] if hero is not None else None,
                }
            )
        return out

    def category_tree(self, dept: str | None = None) -> list[dict[str, Any]]:
        counts_leaf = Counter(self.cat.tolist())
        counts_l1 = Counter(self.cat_l1.tolist())
        counts_dept = Counter(self.dept_idx.tolist())
        children: dict[int | None, list[int]] = {}
        for cid, parent in self.cat_parent.items():
            children.setdefault(parent, []).append(cid)

        def count(cid: int) -> int:
            level = self.cat_level[cid]
            if level == 0:
                return (
                    counts_dept.get(self.depts.index(self.cat_dept[cid]), 0)
                    if self.cat_dept[cid] in self.depts
                    else 0
                )
            return counts_l1.get(cid, 0) if level == 1 else counts_leaf.get(cid, 0)

        def node(cid: int) -> dict[str, Any]:
            kids = [node(c) for c in children.get(cid, [])]
            kids = sorted((k for k in kids if k["item_count"] > 0), key=lambda k: -k["item_count"])
            return {
                "id": cid,
                "name": self.cat_name[cid],
                "level": self.cat_level[cid],
                "item_count": count(cid),
                "children": kids,
            }

        roots = [c for c in children.get(None, []) if dept is None or self.cat_dept[c] == dept]
        order = {d: i for i, d in enumerate(self.depts)}
        roots.sort(key=lambda c: order.get(self.cat_dept[c], 99))
        return [node(c) for c in roots]

    # ------------------------------------------------------------------ search

    def _build_search_index(self) -> None:
        """BM25 over title (x1), brand (x2) and category path (x1.5), plus a trigram index of the vocabulary."""
        k1, b = 1.2, 0.75
        rows: list[int] = []
        cols: list[int] = []
        tfs: list[float] = []
        vocab: dict[str, int] = {}
        doc_len = np.zeros(self.n_items, dtype=np.float32)
        for i in range(self.n_items):
            weights: dict[int, float] = {}
            path = " ".join(self.cat_path.get(int(self.cat[i]), []))
            for text, w in ((self.title[i], 1.0), (self.brand[i], 2.0), (path, 1.5)):
                for tok in tokenize(text):
                    if tok in _STOP:
                        continue
                    t = vocab.setdefault(tok, len(vocab))
                    weights[t] = weights.get(t, 0.0) + w
            doc_len[i] = sum(weights.values())
            rows.extend([i] * len(weights))
            cols.extend(weights.keys())
            tfs.extend(weights.values())
        n_terms = max(len(vocab), 1)
        tf = sp.csr_matrix((np.asarray(tfs, dtype=np.float32), (rows, cols)), shape=(self.n_items, n_terms))
        df = np.asarray((tf > 0).sum(axis=0)).ravel().astype(np.float64)
        idf = np.log(1.0 + (self.n_items - df + 0.5) / (df + 0.5))
        avg = float(doc_len.mean()) if self.n_items else 1.0
        coo = tf.tocoo()
        norm = k1 * (1 - b + b * doc_len[coo.row] / max(avg, 1e-6))
        data = idf[coo.col] * coo.data * (k1 + 1) / (coo.data + norm)
        self._bm25 = sp.csc_matrix((data.astype(np.float32), (coo.row, coo.col)), shape=tf.shape)
        self._vocab = vocab
        self._terms = [""] * len(vocab)
        for term, t in vocab.items():
            self._terms[t] = term
        self._df = df
        tri: dict[str, list[int]] = {}
        for term, t in vocab.items():
            if df[t] >= 2 and len(term) >= 3 and not term.isdigit():
                for g in _trigrams(term):
                    tri.setdefault(g, []).append(t)
        self._tri = tri
        self._brand_count = Counter(b for b in self.brand if b)
        self._brand_norm = {b.lower(): b for b in self._brand_count}

    def _correct(self, tok: str) -> str | None:
        """Nearest vocabulary term for an unknown token, or None. Prefers frequent terms."""
        if len(tok) < 4 or tok.isdigit():
            return None
        grams = _trigrams(tok)
        votes: Counter = Counter()
        for g in grams:
            for t in self._tri.get(g, ()):
                votes[t] += 1
        best, best_key = None, None
        for t, shared in votes.most_common(40):
            term = self._terms[t]
            if term == tok:
                continue
            if shared / len(grams | _trigrams(term)) < 0.3:
                continue
            d = _edit_distance(tok, term)
            if d > (1 if len(tok) <= 5 else 2):
                continue
            # among equally close words prefer the one starting with the same letter, then the commoner
            key = (d, term[0] != tok[0], -self._df[t])
            if best_key is None or key < best_key:
                best, best_key = term, key
        return best

    def search(
        self, query: str, base: np.ndarray | None = None, limit: int | None = None, prefix: bool = False
    ) -> SearchResult:
        """Rank items for a text query.

        Items matching more of the query's words always rank above items matching fewer; inside a tier
        the order is BM25 with a mild popularity prior. Unknown words are spell-corrected against the
        catalog vocabulary. `base` is an optional boolean mask of eligible items. With `prefix`, the
        last word is treated as unfinished and stands for every vocabulary term that starts with it
        (search-as-you-type).
        """
        assert self._bm25 is not None and self._df is not None
        none = SearchResult(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32))
        raw = [t for t in tokenize(query) if t not in _STOP]
        if not raw:
            return none
        groups: list[list[int]] = []  # one group of term ids per query word
        fixed: list[str] = []
        changed = False
        for pos, tok in enumerate(raw):
            if prefix and pos == len(raw) - 1:
                starts = [t for term, t in self._vocab.items() if term.startswith(tok)]
                starts.sort(key=lambda t: -self._df[t])
                if starts:
                    groups.append(starts[:12])
                    fixed.append(tok)
                    continue
            if tok in self._vocab:
                t = self._vocab[tok]
                # a rare word with a far more common near-twin is probably a misspelling that also
                # occurs in a few titles ("blutooth"): search for both, and say so
                twin = self._correct(tok) if self._df[t] < 5 else None
                if twin is not None and self._df[self._vocab[twin]] >= 20 * self._df[t]:
                    groups.append([self._vocab[twin], t])
                    fixed.append(twin)
                    changed = True
                else:
                    groups.append([t])
                    fixed.append(tok)
                continue
            alt = self._correct(tok)
            if alt is not None:
                groups.append([self._vocab[alt]])
                fixed.append(alt)
                changed = True
            else:
                fixed.append(tok)
        if not groups:
            return none
        score = np.zeros(self.n_items, dtype=np.float64)
        matched = np.zeros(self.n_items, dtype=np.int32)
        for terms in groups:
            sub = self._bm25[:, terms]
            part = (
                np.asarray(sub.max(axis=1).todense()).ravel()
                if len(terms) > 1
                else np.asarray(sub.todense()).ravel()
            )
            score += part
            matched += part > 0
        if base is not None:
            matched = np.where(base, matched, 0)
        corrected = " ".join(fixed) if changed else None
        ids = np.flatnonzero(matched > 0)
        if len(ids) == 0:
            return SearchResult(ids, np.empty(0, dtype=np.float32), corrected)
        # require most of the query: every word for short queries, all but one for long ones
        need = len(groups) if len(groups) <= 2 else len(groups) - 1
        strict = ids[matched[ids] >= need]
        if len(strict):
            ids = strict
        rel = score[ids] * (1.0 + 0.08 * self.popularity[ids])
        order = np.lexsort((ids, -rel, -matched[ids]))
        ids, rel = ids[order], rel[order]
        if limit is not None:
            ids, rel = ids[:limit], rel[:limit]
        return SearchResult(ids, rel.astype(np.float32), corrected)

    def suggest(self, prefix: str, limit: int = 8) -> list[dict[str, Any]]:
        """Autocomplete: matching categories and brands first, then the best matching products."""
        q = prefix.strip().lower()
        if len(q) < 2:
            return []
        out: list[dict[str, Any]] = []
        cat_hits = [
            (cid, name)
            for cid, name in self.cat_name.items()
            if self.cat_level[cid] >= 1 and any(w.startswith(q) for w in name.lower().split())
        ]
        counts_l1 = Counter(self.cat_l1.tolist())
        counts_leaf = Counter(self.cat.tolist())
        cat_hits.sort(key=lambda x: -(counts_l1.get(x[0], 0) + counts_leaf.get(x[0], 0)))
        for cid, name in cat_hits[:2]:
            dept = self.cat_dept[cid]
            out.append(
                {
                    "kind": "category",
                    "text": f"{name} in {DEPT_NAMES.get(dept, dept)}",
                    "href": f"/c/{cid}",
                    "item": None,
                }
            )
        brand_hits = sorted(
            (b for b in self._brand_norm if b.startswith(q)),
            key=lambda b: -self._brand_count[self._brand_norm[b]],
        )
        for b in brand_hits[:2]:
            name = self._brand_norm[b]
            out.append({"kind": "brand", "text": name, "href": f"/search?q={_quote(name)}", "item": None})
        # query completions: frequent vocabulary terms completing the last word
        words = q.split()
        last, head = words[-1], " ".join(words[:-1])
        completions = sorted(
            (t for t in self._vocab if t.startswith(last) and t != last),
            key=lambda t: -self._df[self._vocab[t]],
        )
        for term in completions[:2]:
            text = f"{head} {term}".strip()
            out.append({"kind": "query", "text": text, "href": f"/search?q={_quote(text)}", "item": None})
        res = self.search(prefix, limit=max(0, limit - len(out)), prefix=True)
        out.extend(
            {"kind": "item", "text": self.title[int(i)], "href": f"/p/{int(i)}", "item": self.card(int(i))}
            for i in res.ids
        )
        return out[:limit]


def _quote(text: str) -> str:
    from urllib.parse import quote

    return quote(text, safe="")
