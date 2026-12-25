"""Offline checks of infra/observability: the files parse, and every metric name and every monitor
name they mention is one the API exports. Nothing here starts Prometheus or Grafana; the stack
was started by hand on 2026-12-26 and what it showed is recorded in docs/mlops.md, section 3."""

from __future__ import annotations

import json
import re

import yaml
from prometheus_client import Counter, Gauge, Histogram

from reco import config
from reco.ops import monitors

OBS = config.ROOT / "infra" / "observability"
COMPOSE = config.ROOT / "infra" / "compose" / "docker-compose.yml"
# Series the API does not define itself: `up` is made by Prometheus for every scrape target, and
# process_resident_memory_bytes by prometheus-client's process collector (Linux only).
EXTERNAL = {"up", "process_resident_memory_bytes"}
# PromQL words that look like metric names to the pattern below.
PROMQL = {
    "sum", "rate", "increase", "count", "max", "min", "avg", "by", "on", "or", "and", "unless", "without",
    "vector", "histogram_quantile", "le", "ignoring", "group_left", "group_right", "bool", "offset",
}  # fmt: skip
NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")


def exported() -> set[str]:
    """Every series name the API can expose: the metrics module's objects with the suffixes the
    client library adds, and the monitor gauges of the custom collector."""
    from recoapi import metrics

    names = set(monitors.METRICS)
    for obj in vars(metrics).values():
        if isinstance(obj, Counter):
            names.add(obj._name + "_total")
        elif isinstance(obj, Histogram):
            names |= {obj._name + suffix for suffix in ("_bucket", "_sum", "_count")}
        elif isinstance(obj, Gauge):
            names.add(obj._name)
    return names


def metric_names(expr: str) -> set[str]:
    """Identifiers of a PromQL expression that are series names: not inside a label matcher or a
    grouping clause, not a duration, not a function or keyword."""
    text = re.sub(r"\{[^}]*\}", "", expr)  # label matchers
    text = re.sub(r"\[[^\]]*\]", "", text)  # range selectors
    text = re.sub(r"\b(by|on|without|ignoring|group_left|group_right)\s*\([^)]*\)", " ", text)
    return {name for name in NAME.findall(text) if name not in PROMQL and not name[0].isdigit()}


def label_values(expr: str, label: str) -> set[str]:
    return set(re.findall(label + r'\s*=\s*"([^"]+)"', expr))


def rules() -> list[dict]:
    doc = yaml.safe_load((OBS / "alerts.yml").read_text(encoding="utf-8"))
    return [dict(rule, group=group["name"]) for group in doc["groups"] for rule in group["rules"]]


def dashboard() -> dict:
    return json.loads((OBS / "grafana" / "dashboards" / "recommendstore.json").read_text(encoding="utf-8"))


def test_the_name_extractor_itself():
    expr = 'histogram_quantile(0.95, sum by (le, surface) (rate(reco_shadow_seconds_bucket{outcome="x"}[10m]))) > 0.15'
    assert metric_names(expr) == {"reco_shadow_seconds_bucket"}
    assert metric_names("a_total / on(job) group_left(x) b and on() up == 0 or vector(0)") == {
        "a_total",
        "b",
        "up",
    }
    assert metric_names('process_resident_memory_bytes{job="api"} > 450 * 1024 * 1024') == {
        "process_resident_memory_bytes"
    }
    assert label_values('m{monitor="ctr", policy="x"} + m{monitor = "atc_rate"}', "monitor") == {
        "ctr",
        "atc_rate",
    }


def test_the_api_exports_what_this_test_believes_it_does():
    names = exported()
    assert {
        "reco_http_requests_total", "reco_http_request_seconds_bucket", "reco_recommend_seconds_bucket",
        "reco_slates_total", "reco_canary_state", "reco_canary_rollbacks_total", "reco_shadow_requests_total",
        "reco_shadow_queue_depth", "reco_monitor_state", "reco_monitor_value", "reco_monitor_refresh_ok",
    } <= names  # fmt: skip
    assert "reco_http_requests" not in names  # a counter is only ever exposed with its suffix


def test_the_collector_exports_exactly_the_declared_monitor_gauges():
    """The custom collector's family names are written out in the API; they must match METRICS."""
    source = (config.ROOT / "apps" / "api" / "recoapi" / "services" / "monitors.py").read_text(
        encoding="utf-8"
    )
    families = set(re.findall(r'GaugeMetricFamily\(\s*"(\w+)"', source))
    assert families == set(monitors.METRICS)


def test_every_monitor_name_is_one_the_library_produces():
    source = (config.ROOT / "reco" / "ops" / "monitors.py").read_text(encoding="utf-8")
    body = source.split("MONITORS = (", 1)[1].split(")", 1)[1]  # the code after the declaration
    for name in monitors.MONITORS:
        assert f'"{name}"' in body, f"{name} is declared but no reading is built with it"
    built = set(re.findall(r'Reading\(\s*"(\w+)"', body))
    assert built <= set(monitors.MONITORS), built - set(monitors.MONITORS)
    assert len(set(monitors.MONITORS)) == len(monitors.MONITORS)


def test_alert_rules_parse_and_only_use_exported_metrics():
    known = exported() | EXTERNAL
    seen = rules()
    assert len(seen) >= 25
    assert len({r["alert"] for r in seen}) == len(seen), "two rules share a name"
    for rule in seen:
        assert set(rule) == {"alert", "expr", "for", "labels", "annotations", "group"}, rule["alert"]
        assert rule["labels"]["severity"] in ("info", "warning", "critical"), rule["alert"]
        assert rule["annotations"]["summary"] and rule["annotations"]["description"], rule["alert"]
        assert re.fullmatch(r"\d+[smh]", str(rule["for"])), rule["alert"]
        names = metric_names(rule["expr"])
        assert names, rule["alert"]
        assert names <= known, f"{rule['alert']}: {sorted(names - known)} is not exported by the API"
        assert label_values(rule["expr"], "monitor") <= set(monitors.MONITORS), rule["alert"]
        assert rule["expr"].count("(") == rule["expr"].count(")"), rule["alert"]
        # label names used in the templates exist on the monitor gauges or the request-path metrics
        used = set(re.findall(r"\$labels\.(\w+)", rule["annotations"]["description"]))
        assert used <= {"monitor", "policy", "surface", "experiment", "route", "instance"}, rule["alert"]


def test_every_monitor_has_an_alert_rule_and_fires_only_on_the_alarm_state():
    by_monitor: dict[str, list[dict]] = {}
    for rule in rules():
        if rule["group"] != "recommendstore-monitors" or "reco_monitor_state" not in rule["expr"]:
            continue
        (name,) = label_values(rule["expr"], "monitor")
        by_monitor.setdefault(name, []).append(rule)
        # 1 is the alarm state; -1 (no data) must never page anyone
        assert rule["expr"].replace(" ", "").endswith("}==1"), rule["alert"]
    assert monitors.STATE_VALUE[monitors.ALARM] == 1 and monitors.STATE_VALUE[monitors.NO_DATA] == -1
    assert set(by_monitor) == set(monitors.MONITORS)
    assert all(len(found) == 1 for found in by_monitor.values())


def test_label_values_in_rules_exist_in_the_request_path():
    """`outcome`, `arm` and `fallback` values are typed in the rules; the same strings must be in the code."""
    api = config.ROOT / "apps" / "api" / "recoapi" / "services"
    source = (api / "rollout.py").read_text(encoding="utf-8") + (api / "recs.py").read_text(encoding="utf-8")
    text = " ".join(rule["expr"] for rule in rules())
    for label in ("outcome", "arm"):
        for value in {v for found in re.findall(label + r'=~?"([^"]+)"', text) for v in found.split("|")}:
            assert f'"{value}"' in source, f'{label}="{value}" is not a value the API sets'
    assert 'fallback="true"' in text and "str(slate.fallback_used).lower()" in source
    from recoapi.services import rollout

    canary = next(rule for rule in rules() if rule["alert"] == "CanaryRolledBack")
    assert canary["expr"] == f"reco_canary_state == {rollout.CANARY_ROLLED_BACK}"


def test_the_dashboard_parses_and_only_uses_exported_metrics():
    known = exported() | EXTERNAL
    dash = dashboard()
    assert dash["uid"] == "recommendstore-overview" and "Grafana 13.4.1" in dash["description"]
    panels = [p for p in dash["panels"] if p["type"] != "row"]
    assert len(panels) >= 30 and len({p["id"] for p in dash["panels"]}) == len(dash["panels"])
    used_monitors = set()
    for panel in panels:
        assert panel["datasource"] == {"type": "prometheus", "uid": "prometheus"}, panel["title"]
        assert panel["targets"], panel["title"]
        grid = panel["gridPos"]
        assert grid["x"] >= 0 and grid["x"] + grid["w"] <= 24, panel["title"]
        for target in panel["targets"]:
            names = metric_names(target["expr"])
            assert names and names <= known, f"{panel['title']}: {sorted(names - known)}"
            assert target["expr"].count("(") == target["expr"].count(")"), panel["title"]
            found = label_values(target["expr"], "monitor")
            assert found <= set(monitors.MONITORS), panel["title"]
            used_monitors |= found
    assert len(used_monitors) >= 8
    # no two panels overlap on the grid
    cells = set()
    for panel in dash["panels"]:
        grid = panel["gridPos"]
        for x in range(grid["x"], grid["x"] + grid["w"]):
            for y in range(grid["y"], grid["y"] + grid["h"]):
                assert (x, y) not in cells, panel["title"]
                cells.add((x, y))


def test_provisioning_and_prometheus_config_agree_with_each_other_and_with_compose():
    prom = yaml.safe_load((OBS / "prometheus.yml").read_text(encoding="utf-8"))
    (job,) = prom["scrape_configs"]
    assert job["job_name"] == "recommendstore-api" and job["metrics_path"] == "/metrics"
    assert job["static_configs"][0]["targets"] == ["host.docker.internal:8000"]
    # the rules that name the job use the same name
    for rule in rules():
        assert label_values(rule["expr"], "job") <= {job["job_name"]}, rule["alert"]

    source = yaml.safe_load(
        (OBS / "grafana" / "provisioning" / "datasources" / "prometheus.yml").read_text("utf-8")
    )
    (datasource,) = source["datasources"]
    assert datasource["uid"] == "prometheus" and datasource["url"] == "http://prometheus:9090"
    provider = yaml.safe_load(
        (OBS / "grafana" / "provisioning" / "dashboards" / "dashboards.yml").read_text("utf-8")
    )
    dashboards_path = provider["providers"][0]["options"]["path"]

    compose = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    services = compose["services"]
    assert {name for name, s in services.items() if "observability" in s.get("profiles", [])} == {
        "prometheus", "grafana",
    }  # fmt: skip
    # pinned tags from PLAN.md section 12, never `latest`
    assert services["prometheus"]["image"] == "prom/prometheus:v3.17.0"
    assert services["grafana"]["image"] == "grafana/grafana:13.4.1"
    for name, service in services.items():
        assert service.get("profiles"), f"{name} would start with every profile"
        assert ":" in service["image"] and not service["image"].endswith(":latest"), name
    prometheus = services["prometheus"]
    mounts = {v.split(":")[1]: v.split(":")[0] for v in prometheus["volumes"]}
    assert mounts[prom["rule_files"][0]] == "../observability/alerts.yml"
    assert mounts["/etc/prometheus/prometheus.yml"] == "../observability/prometheus.yml"
    assert f"--config.file={'/etc/prometheus/prometheus.yml'}" in prometheus["command"]
    grafana_mounts = {v.split(":")[1]: v.split(":")[0] for v in services["grafana"]["volumes"]}
    assert grafana_mounts[dashboards_path] == "../observability/grafana/dashboards"
    assert grafana_mounts["/etc/grafana/provisioning"] == "../observability/grafana/provisioning"
    for mounted in (*mounts.values(), *grafana_mounts.values()):
        if mounted.startswith(".."):
            assert (COMPOSE.parent / mounted).exists(), mounted
    # loopback only: neither service is reachable from another machine
    for name in ("prometheus", "grafana"):
        assert all(port.startswith("127.0.0.1:") for port in services[name]["ports"]), name
    assert set(compose["volumes"]) >= {"promdata", "grafanadata"}
    # the core services still start with the core profile alone
    assert {name for name, s in services.items() if s["profiles"] == ["core"]} == {"postgres", "valkey"}
