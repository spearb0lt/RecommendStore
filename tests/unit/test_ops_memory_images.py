"""The two monitors that do not come from the event log: memory per policy and dead image links."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from reco.models import RandomRecommender
from reco.ops import images, memory
from reco.ops import monitors as m
from reco.ops.monitors import ALARM, NO_DATA, OK, MonitorConfig

# ------------------------------------------------------------------ memory


def test_object_bytes_counts_arrays_once_and_looks_inside_project_objects():
    a = np.zeros((1000, 8), dtype=np.float32)  # 32,000 bytes
    assert memory.object_bytes(a) == 32_000
    # a view is its base, and the same array reached twice is counted once
    assert memory.object_bytes({"x": a, "y": a[:10], "z": [a, a.T]}) == 32_000
    assert memory.object_bytes(a[5:7]) == 32_000  # a view keeps the whole base alive
    csr = sp.random(200, 300, density=0.05, format="csr", dtype=np.float32, random_state=0)
    assert memory.object_bytes(csr) == csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes
    assert memory.object_bytes(b"x" * 500) == 500 and memory.object_bytes(bytearray(7)) == 7
    assert memory.object_bytes("a long string" * 100) == 0 and memory.object_bytes(None) == 0
    # an object of this project is walked; a foreign object is opaque
    model = RandomRecommender()
    model.W = csr
    model.extra = {"table": a}
    assert memory.object_bytes(model) == memory.object_bytes(csr) + 32_000
    assert memory.model_mb(model) * 1e6 == memory.object_bytes(model)
    assert memory.object_bytes(SimpleNamespace(big=a)) == 0
    # self-references end
    model.me = model
    assert memory.object_bytes(model) == memory.object_bytes(csr) + 32_000


def test_memory_readings_judge_the_process_and_each_policy_against_one_budget():
    cfg = MonitorConfig(max_resident_mb=400)
    policies = {
        "small": {"mb": 120.5, "loaded": 2, "models": 2},
        "huge": {"mb": 900.0, "loaded": 1, "models": 3},
        "cold": {"mb": 0.0, "loaded": 0, "models": 2},  # nothing in memory yet: no reading
    }
    out = {(r.monitor, r.policy): r for r in m.memory_readings(380.0, policies, cfg)}
    assert set(out) == {
        ("process_resident_mb", ""),
        ("policy_model_mb", "small"),
        ("policy_model_mb", "huge"),
    }
    assert out[("process_resident_mb", "")].state == OK and out[("process_resident_mb", "")].value == 380.0
    assert out[("policy_model_mb", "small")].state == OK and out[("policy_model_mb", "small")].samples == 2
    huge = out[("policy_model_mb", "huge")]
    assert huge.state == ALARM and huge.value == 900.0 and "1 of 3 models" in huge.detail
    over = m.memory_readings(401.0, {}, cfg)
    assert [(r.monitor, r.state) for r in over] == [("process_resident_mb", ALARM)]
    unknown = m.memory_readings(None, {}, cfg)
    assert unknown[0].state == NO_DATA and unknown[0].value is None


# ------------------------------------------------------------------ image links


def test_a_link_is_dead_on_an_error_or_a_non_image_answer_and_unknown_without_an_answer():
    assert images.classify(200, "image/jpeg") == images.ALIVE
    assert images.classify(206, "image/webp; charset=binary") == images.ALIVE  # the one-byte ranged GET
    assert images.classify(200, "") == images.ALIVE  # no content type: the host answered with something
    assert images.classify(200, "text/html") == images.DEAD  # a "not found" page served with 200
    assert images.classify(404, "image/jpeg") == images.DEAD and images.classify(503, "") == images.DEAD
    assert images.classify(None, "") == images.UNREACHABLE


def test_the_sample_is_seeded_and_skips_items_without_a_photo():
    urls = ["" if i % 5 == 0 else f"https://img.example/{i}.jpg" for i in range(100)]
    picked = images.sample_items(urls, 30, seed=3)
    assert picked == images.sample_items(urls, 30, seed=3) and picked == sorted(picked)
    assert len(picked) == len(set(picked)) == 30 and all(urls[i] for i in picked)
    assert picked != images.sample_items(urls, 30, seed=4)
    assert images.sample_items(urls, 500) == [i for i in range(100) if i % 5]  # fewer than asked: all


def test_the_check_reports_shares_over_the_links_that_answered(tmp_path):
    urls = [f"https://img.example/{i}.jpg" for i in range(40)]
    calls: list[str] = []

    def probe(url: str):
        calls.append(url)
        i = int(url.rsplit("/", 1)[1].split(".")[0])
        if i % 10 == 0:
            return 404, "text/html"
        if i % 10 == 1:
            return None, ""
        return 200, "image/jpeg"

    rows = images.check(range(40), urls, probe, workers=3)
    assert sorted(calls) == sorted(urls) and [r["item"] for r in rows] == list(range(40))
    report = images.build_report(rows, n_with_image=40, n_items=45, seed=0, dataset_version="v")
    assert (report["alive"], report["dead"], report["unreachable"]) == (32, 4, 4)
    assert report["answered"] == 36 and report["dead_share"] == 4 / 36
    assert report["dead_items"] == [0, 10, 20, 30] and report["items_without_image"] == 5
    assert report["by_status"] == {"200": 32, "404": 4, "none": 4}
    assert "https://" not in json.dumps(report)  # item indices only, no URL of the dataset
    path = images.store(report, tmp_path)
    assert path == tmp_path / "image_links.json" and images.load(tmp_path) == report
    assert images.load(tmp_path / "nowhere") is None
    path.write_text("{not json", encoding="utf-8")
    assert images.load(tmp_path) is None
    # nothing answered: no share
    none = images.build_report(images.check(range(3), urls, lambda u: (None, ""), 1), 40, 45, 0)
    assert none["dead_share"] is None and none["unreachable"] == 3


def test_the_image_monitor_never_alarms_on_a_check_that_could_not_reach_the_host():
    cfg = MonitorConfig(max_dead_image_share=0.02, min_image_checks=100)
    assert m.image_reading(None, cfg).state == NO_DATA
    assert m.image_reading({"unrelated": 1}, cfg).state == NO_DATA

    def report(sampled, answered, dead):
        return {
            "sampled": sampled,
            "answered": answered,
            "dead": dead,
            "generated_at": "2026-12-25T00:00:00+00:00",
        }

    fine = m.image_reading(report(400, 398, 3), cfg)
    assert fine.state == OK and fine.value == 3 / 398 and fine.samples == 398
    assert m.image_reading(report(400, 400, 8), cfg).state == OK  # exactly at the limit
    bad = m.image_reading(report(400, 400, 9), cfg)
    assert bad.state == ALARM and "9 dead of 400" in bad.detail
    # the network was down: almost nothing answered, whatever the few answers were
    offline = m.image_reading(report(400, 12, 12), cfg)
    assert offline.state == NO_DATA and offline.value is None and "could not reach" in offline.detail
    # a small check is reported with its value but not judged
    small = m.image_reading(report(60, 60, 30), cfg)
    assert small.state == NO_DATA and small.value == 0.5
