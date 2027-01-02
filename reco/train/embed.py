"""Content embeddings: sentence embeddings of the product text and CLIP embeddings of the main image.

Each run writes `artifacts/embeddings/<kind>.npy` (unit vectors, one row per item; a zero row means
"no embedding") and turns them into a served model: a user is the recency-weighted mean of the
embeddings in the history and items are ranked by cosine similarity. The models use no interaction
data at all, which is what makes them work for items nobody has bought yet.
"""

from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np
import yaml

from reco import config
from reco.data.photos import sized_photo
from reco.data.store import TEST, VAL, Dataset
from reco.eval import tracking
from reco.eval.evaluator import EvalConfig, evaluate
from reco.eval.runner import MODEL_DIR, evaluate_and_save
from reco.models.latent import PooledEmbedding
from reco.train.common import log, pick_device

EMB_DIR = config.ARTIFACTS / "embeddings"
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
RECENCY_GRID = (1.0, 0.9, 0.8, 0.6)
FETCH_WIDTH = 320  # pixels asked of the photo host; CLIP's input is 224


def item_texts(ds: Dataset, max_chars: int = 1200) -> list[str]:
    """One string per item: title, brand, category path and the first feature bullets."""
    frame = ds.items_frame
    out: list[str] = []
    for title, brand, path, feats in zip(
        frame["title"].to_list(),
        frame["brand"].to_list(),
        frame["category_path"].to_list(),
        frame["features"].to_list(),
        strict=True,
    ):
        parts = [title or ""]
        if brand:
            parts.append(f"Brand: {brand}")
        if path:
            parts.append("Category: " + " > ".join(path))
        if feats:
            parts.append(" ".join(feats[:5]))
        out.append(". ".join(p.strip() for p in parts if p and p.strip())[:max_chars])
    return out


def _save(kind: str, emb: np.ndarray, info: dict[str, Any]) -> None:
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMB_DIR / f"{kind}.npy", emb.astype(np.float32))
    (EMB_DIR / f"{kind}.json").write_text(json.dumps(info, indent=2))


def _save_search(name: str, trials: list[dict[str, Any]], tune_users: int, dataset_version: str) -> None:
    """The record of the grid, in the layout of the other models' searches (the Lab's Tuning page reads it).

    The one setting of a content model is the recency weight, and the search is the fixed grid
    above, not random draws: trial 0 is the plain mean of the history (no recency weight).
    """
    folder = config.ARTIFACTS / "eval" / "tuning"
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "model": name,
        "metric": "ndcg@10",
        "n_trials": len(trials),
        "budget": len(RECENCY_GRID),
        "eval_users": tune_users,
        "search": "grid",
        "best": max(trials, key=lambda t: t["ndcg@10"]),
        "trials": trials,
        "tuned_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": dataset_version,
    }
    (folder / f"{name}.json").write_text(json.dumps(record, indent=2))


def content_model(
    ds: Dataset, name: str, emb: np.ndarray, description: str, paper: str, tune_users: int = 15000
) -> PooledEmbedding:
    """Pick the recency weight on validation, write both leaderboard rows, save the served model."""
    best: tuple[float, float] | None = None
    trials: list[dict[str, Any]] = []
    for number, decay in enumerate(RECENCY_GRID):
        t0 = time.time()
        model = PooledEmbedding(label=name, l2_normalize=True, recency_decay=decay, family="content")
        model.set_embeddings(emb)
        value = evaluate(model, ds, EvalConfig(split=VAL, ks=(10,), max_users=tune_users, n_boot=0)).metrics[
            "ndcg@10"
        ]["value"]
        log(f"{name}: recency_decay={decay} ndcg@10={value:.4f}")
        trials.append(
            {
                "trial": number,
                "params": {"recency_decay": decay, "l2_normalize": True},
                "ndcg@10": float(value),
                "seconds": round(time.time() - t0, 1),
            }
        )
        if best is None or value > best[0]:
            best = (value, decay)
    assert best is not None
    _save_search(name, trials, tune_users, ds.version)
    model = PooledEmbedding(label=name, l2_normalize=True, recency_decay=best[1], family="content")
    model.set_embeddings(emb)
    note = "content only: no interaction data is used to build the item vectors"
    val = evaluate_and_save(model, ds, VAL, 0.0, notes=note, max_users=50000)
    test = evaluate_and_save(model, ds, TEST, 0.0, notes=note, max_users=50000)
    log(
        f"{name} val ndcg@10={val.metrics['ndcg@10']['value']:.4f}  "
        f"test ndcg@10={test.metrics['ndcg@10']['value']:.4f} cov@10={test.metrics['coverage@10']['value']:.3f}"
    )
    model.meta.update(
        trained_upto="none",
        dataset_version=ds.version,
        description=description,
        paper=paper,
        test_ndcg10=test.metrics["ndcg@10"]["value"],
    )
    model.save(MODEL_DIR / name)
    (config.CONFIGS / "models").mkdir(parents=True, exist_ok=True)
    (config.CONFIGS / "models" / f"{name}.yaml").write_text(
        yaml.safe_dump(
            {
                "model": name,
                "params": {"recency_decay": best[1], "l2_normalize": True},
                "selected_by": "ndcg@10 on validation",
                "validation_score": float(best[0]),
                "trials": len(RECENCY_GRID),
                "dataset_version": ds.version,
            },
            sort_keys=False,
        )
    )
    tracking.log_run(
        name,
        params={"recency_decay": best[1]},
        metrics={f"val_{k}": v["value"] for k, v in val.metrics.items()}
        | {f"test_{k}": v["value"] for k, v in test.metrics.items()},
        tags={"family": "content", "dataset_version": ds.version, "stage": "final"},
    )
    return model


def run_text(
    ds: Dataset, model_name: str = TEXT_MODEL, batch_size: int = 256, device: str | None = None
) -> np.ndarray:
    log("text embeddings: importing sentence-transformers")
    from sentence_transformers import SentenceTransformer

    dev = pick_device(device)
    texts = item_texts(ds)
    log(f"text embeddings: {len(texts):,} item texts built; loading {model_name} on {dev}")
    t0 = time.time()
    encoder = SentenceTransformer(model_name, device=str(dev))
    encoder.max_seq_length = 256
    # Longest first, so a batch holds similar lengths and the first batches show the worst-case memory.
    order = np.argsort([-len(t) for t in texts])
    dim_of = getattr(encoder, "get_embedding_dimension", None) or encoder.get_sentence_embedding_dimension
    emb = np.zeros((len(texts), int(dim_of())), dtype=np.float32)
    chunk = batch_size * 40
    for start in range(0, len(order), chunk):
        idx = order[start : start + chunk]
        emb[idx] = encoder.encode(
            [texts[i] for i in idx],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        log(f"text embeddings: {min(start + chunk, len(order)):,}/{len(order):,} in {time.time() - t0:.0f}s")
    log(f"text embeddings: {emb.shape} with {model_name} in {time.time() - t0:.0f}s on {dev}")
    _save(
        "text",
        emb,
        {
            "model": model_name,
            "dim": int(emb.shape[1]),
            "n_items": int(emb.shape[0]),
            "dataset_version": ds.version,
            "input": "title, brand, category path, first five feature bullets",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    content_model(
        ds,
        "text_emb",
        emb,
        "Nearest neighbours of sentence embeddings of the product text.",
        "Reimers & Gurevych, EMNLP 2019",
    )
    return emb


def run_images(
    ds: Dataset, batch_size: int = 128, workers: int = 16, limit: int | None = None, device: str | None = None
) -> np.ndarray:
    """Embed each item's main image. Images are fetched into memory, embedded and dropped."""
    import httpx
    import open_clip
    import torch
    from PIL import Image

    dev = pick_device(device)
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained=CLIP_PRETRAINED)
    model = model.to(dev).eval()
    frame = ds.items_frame
    urls = [
        a or b for a, b in zip(frame["image_large"].to_list(), frame["image_hires"].to_list(), strict=True)
    ]
    n = len(urls) if limit is None else min(limit, len(urls))
    emb = np.zeros((len(urls), model.visual.output_dim), dtype=np.float32)
    ok = np.zeros(len(urls), dtype=bool)
    client = httpx.Client(
        timeout=20.0, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 (research demo)"}
    )

    def fetch(i: int):
        url = urls[i]
        if not url:
            return i, None
        # The sized address first (the network reads 224 pixels; the stored photo is 500 or 1,500),
        # then the address as stored.
        for address in dict.fromkeys([sized_photo(url, FETCH_WIDTH) or url, url]):
            for attempt in range(3):
                try:
                    resp = client.get(address)
                    if resp.status_code == 200:
                        return i, preprocess(Image.open(io.BytesIO(resp.content)).convert("RGB"))
                    if resp.status_code in (403, 404):
                        break
                except Exception:
                    pass
                time.sleep(0.5 * (attempt + 1))
        return i, None

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n, batch_size):
            got = [
                (i, t) for i, t in pool.map(fetch, range(start, min(start + batch_size, n))) if t is not None
            ]
            if got:
                idx = np.array([i for i, _ in got])
                batch = torch.stack([t for _, t in got]).to(dev)
                with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                    vec = model.encode_image(batch).float()
                vec = torch.nn.functional.normalize(vec, dim=-1).cpu().numpy()
                emb[idx] = vec
                ok[idx] = True
            if (start // batch_size) % 20 == 0:
                log(
                    f"image embeddings: {min(start + batch_size, n):,}/{n:,} items, {int(ok.sum()):,} embedded"
                )
    client.close()
    log(f"image embeddings: {int(ok.sum()):,} of {n:,} in {time.time() - t0:.0f}s")
    _save(
        "image",
        emb,
        {
            "model": f"open_clip {CLIP_MODEL} / {CLIP_PRETRAINED}",
            "dim": int(emb.shape[1]),
            "n_items": int(emb.shape[0]),
            "embedded": int(ok.sum()),
            "attempted": int(n),
            "fetched_width": FETCH_WIDTH,
            "dataset_version": ds.version,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    if limit is None:
        content_model(
            ds,
            "image_emb",
            emb,
            "Nearest neighbours of CLIP embeddings of the main product image.",
            "Radford et al., ICML 2021",
        )
    return emb
