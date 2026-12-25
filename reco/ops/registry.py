"""Champion and challenger as aliases in the MLflow model registry (PLAN.md 12.2).

What is registered. One registered model per surface, named `recommendstore.<surface>`. A version
of it is one policy configuration: the policy id and the hash of its configuration (the hash the
API stores with every logged decision, `PolicySpec.config_hash`). The aliases `champion` and
`challenger` point at versions. Moving an alias is the promotion; nothing is copied or retrained.

What the files still decide. `configs/policies.yaml` says what a policy *is*; the registry says
which one a surface serves. `configs/rollout.yaml` says *how* a challenger is exposed (shadow or
canary, the share, the rollback thresholds); the registry says *who* it is. A challenger the
rollout file says nothing about runs as a shadow, which shows it to nobody.

What is refused. An alias is applied only when its version's policy exists in the running code
with the same configuration hash. A registry that points at a policy the code does not have, or at
an older configuration of it, changes nothing for that surface: the file default serves and the
problem is reported. So does everything when the registry cannot be reached.

`resolve` is a pure function over plain data, so the rules are tested without MLflow. Only
`Registry` talks to MLflow, and it imports it on first use: the gateway never loads MLflow unless
`RECO_REGISTRY_URI` is set (the local MLOps profile).
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any

from reco.ops.rollout import Rollout, RolloutBook, fixed_order
from reco.serving.policy import SURFACES, PolicyBook, PolicySpec

PREFIX = "recommendstore."
CHAMPION, CHALLENGER = "champion", "challenger"
ALIASES = (CHAMPION, CHALLENGER)


def registered_name(surface: str) -> str:
    return PREFIX + surface


@dataclass(frozen=True)
class Entry:
    """One alias of one surface, as read from the registry."""

    surface: str
    alias: str
    version: int
    policy_id: str
    config_hash: str

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class Resolution:
    """What the registry changes in a running gateway, and what it could not."""

    defaults: dict[str, str]  # surface -> the champion to serve (file default where no alias applies)
    rollouts: RolloutBook  # the rollout definitions with the registry's challengers in place
    applied: list[dict[str, Any]] = field(default_factory=list)  # one row per alias that was read
    problems: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "defaults": dict(self.defaults),
            "challengers": {s: r.challenger for s, r in self.rollouts.rollouts.items() if r.mode != "off"},
            "applied": list(self.applied),
            "problems": list(self.problems),
        }


def _usable(entry: Entry, book: PolicyBook) -> str | None:
    """Why an alias cannot be applied, or None when it can."""
    policy = book.get(entry.policy_id)
    if policy is None:
        return f"names the policy {entry.policy_id}, which this code does not define"
    if policy.config_hash() != entry.config_hash:
        return (
            f"is version {entry.version} of {entry.policy_id} with configuration {entry.config_hash}, but "
            f"this code has {policy.config_hash()}: register the current configuration first"
        )
    return None


def _withheld(entry: Entry, book: PolicyBook) -> str | None:
    """Why moving a surface to this policy is refused under a deployment profile, or None. A profile
    that lists its models loads no others, so the policy would serve without the missing ones: a
    pipeline loses its ranker, a single-model policy answers through its fallback. A profile's own
    default may be such a policy (that is the profile's decision); an alias may not introduce one."""
    missing = book.withheld(entry.policy_id)
    if not missing:
        return None
    return (
        f"names the policy {entry.policy_id}, which uses {', '.join(missing)}: this deployment profile "
        "does not publish " + ("that model" if len(missing) == 1 else "those models")
    )


def resolve(
    entries: list[Entry],
    book: PolicyBook,
    file_defaults: dict[str, str],
    file_rollouts: RolloutBook,
) -> Resolution:
    """Lay the registry's aliases over what the two config files say.

    `file_defaults` and `file_rollouts` are the state read from the files, never an earlier
    resolution: a reload starts from the files again, so an alias that was removed stops applying.
    """
    defaults = dict(file_defaults)
    rollouts = dict(file_rollouts.rollouts)
    out = Resolution(defaults=defaults, rollouts=RolloutBook(queue_size=file_rollouts.queue_size))
    by_alias = {alias: [e for e in entries if e.alias == alias] for alias in ALIASES}

    for entry in by_alias[CHAMPION]:  # champions first: a challenger is judged against the final champion
        row = {**entry.to_json(), "state": "applied", "detail": ""}
        if entry.surface not in SURFACES:
            row.update(state="ignored", detail="unknown surface")
        elif (why := _usable(entry, book)) is not None:
            row.update(state="refused", detail=why)
            out.problems.append(f"{entry.surface}: the champion alias {why}")
        elif defaults.get(entry.surface) == entry.policy_id:
            row.update(state="same", detail="already the default in configs/policies.yaml")
        elif (why := _withheld(entry, book)) is not None:
            row.update(state="refused", detail=why)
            out.problems.append(f"{entry.surface}: the champion alias {why}")
        else:
            row["detail"] = f"replaces the file default {defaults.get(entry.surface)}"
            defaults[entry.surface] = entry.policy_id
        out.applied.append(row)

    for entry in by_alias[CHALLENGER]:
        row = {**entry.to_json(), "state": "applied", "detail": ""}
        if entry.surface not in SURFACES:
            row.update(state="ignored", detail="unknown surface")
        elif (why := _usable(entry, book)) is not None or (why := _withheld(entry, book)) is not None:
            row.update(state="refused", detail=why)
            out.problems.append(f"{entry.surface}: the challenger alias {why}")
        elif fixed_order(entry.surface):
            row.update(state="refused", detail="a bundle block or a listing has no shadow or canary")
            out.problems.append(f"{entry.surface}: a bundle block or a listing has no shadow or canary")
        elif defaults.get(entry.surface) == entry.policy_id:
            row.update(state="refused", detail="the challenger is the champion")
            out.problems.append(f"{entry.surface}: the challenger {entry.policy_id} is the champion")
        else:
            current = rollouts.get(entry.surface)
            if current is None:
                rollouts[entry.surface] = Rollout(
                    surface=entry.surface, challenger=entry.policy_id, mode="shadow"
                )
                row["detail"] = "no entry in configs/rollout.yaml: runs as a shadow"
            elif current.challenger == entry.policy_id:
                row.update(
                    state="same", detail=f"already the challenger in configs/rollout.yaml ({current.mode})"
                )
            else:
                rollouts[entry.surface] = dataclasses.replace(current, challenger=entry.policy_id)
                row["detail"] = f"replaces the file challenger {current.challenger} (mode {current.mode})"
        out.applied.append(row)

    # a champion moved by the registry can collide with a challenger the rollout file names
    for surface, rollout in list(rollouts.items()):
        if rollout.mode != "off" and defaults.get(surface) == rollout.challenger:
            del rollouts[surface]
            out.problems.append(
                f"{surface}: the rollout is dropped, its challenger {rollout.challenger} is now the champion"
            )
    out.rollouts.rollouts = rollouts
    out.rollouts.problems = list(file_rollouts.problems)
    return out


# ------------------------------------------------------------------ MLflow


def default_uri() -> str:
    """The registry lives in the same store as the tracked runs (reco/eval/tracking.py)."""
    from reco.eval.tracking import tracking_uri

    return tracking_uri()


class Registry:
    """The registry calls this project needs, over `mlflow.MlflowClient`."""

    def __init__(self, uri: str | None = None, client: Any | None = None) -> None:
        self.uri = uri or default_uri()
        if client is None:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            from mlflow import MlflowClient

            client = MlflowClient(tracking_uri=self.uri, registry_uri=self.uri)
        self.client = client

    # -------------------------------------------------------------- reading

    def _entry(self, surface: str, alias: str, version: Any) -> Entry:
        tags = dict(version.tags or {})
        return Entry(
            surface=surface,
            alias=alias,
            version=int(version.version),
            policy_id=str(tags.get("policy_id", "")),
            config_hash=str(tags.get("config_hash", "")),
        )

    def entries(self) -> list[Entry]:
        """Every champion and challenger alias of every surface that has one."""
        out: list[Entry] = []
        for model in self.client.search_registered_models(filter_string=f"name LIKE '{PREFIX}%'"):
            surface = model.name[len(PREFIX) :]
            for alias, number in sorted(dict(model.aliases or {}).items()):
                if alias in ALIASES:
                    version = self.client.get_model_version(model.name, str(number))
                    out.append(self._entry(surface, alias, version))
        return out

    def versions(self, surface: str) -> list[dict[str, Any]]:
        """Every registered version of a surface, newest first, with the aliases on it."""
        name = registered_name(surface)
        found = self.client.search_model_versions(f"name = '{name}'")
        if not found:
            return []
        # a version search does not carry the aliases; the registered model does
        pointing: dict[int, list[str]] = {}
        for alias, number in dict(self.client.get_registered_model(name).aliases or {}).items():
            pointing.setdefault(int(number), []).append(alias)
        rows = []
        for v in sorted(found, key=lambda v: -int(v.version)):
            tags = dict(v.tags or {})
            rows.append(
                {
                    "version": int(v.version),
                    "policy_id": tags.get("policy_id", ""),
                    "config_hash": tags.get("config_hash", ""),
                    "aliases": sorted(pointing.get(int(v.version), [])),
                    "created_ms": int(v.creation_timestamp or 0),
                    "note": tags.get("note", ""),
                }
            )
        return rows

    # -------------------------------------------------------------- writing

    def register(self, surface: str, policy: PolicySpec, note: str = "") -> int:
        """The version of `surface` that holds this exact configuration of `policy`, created when
        it does not exist yet. Registering twice gives the same version."""
        if surface not in SURFACES:
            raise KeyError(f"unknown surface {surface}")
        name, digest = registered_name(surface), policy.config_hash()
        if not self.client.search_registered_models(filter_string=f"name = '{name}'"):
            self.client.create_registered_model(
                name, tags={"surface": surface}, description=f"Policies that serve the surface {surface}."
            )
        for v in self.client.search_model_versions(f"name = '{name}'"):
            tags = dict(v.tags or {})
            if tags.get("policy_id") == policy.id and tags.get("config_hash") == digest:
                return int(v.version)
        tags = {
            "policy_id": policy.id,
            "config_hash": digest,
            "family": policy.family,
            "models": ",".join(policy.models),
            "trained_on": policy.trained_on,
        }
        if note:
            tags["note"] = note[:400]
        created = self.client.create_model_version(
            name,
            source=f"policy://{policy.id}/{digest}",  # a pointer: the configuration lives in configs/policies.yaml
            tags=tags,
            description=policy.description[:900],
        )
        return int(created.version)

    def set_alias(self, surface: str, alias: str, version: int) -> None:
        if alias not in ALIASES:
            raise ValueError(f"alias must be one of {ALIASES}")
        self.client.set_registered_model_alias(registered_name(surface), alias, str(version))

    def clear_alias(self, surface: str, alias: str) -> None:
        if alias not in ALIASES:
            raise ValueError(f"alias must be one of {ALIASES}")
        self.client.delete_registered_model_alias(registered_name(surface), alias)

    def promote(self, surface: str) -> tuple[Entry, Entry | None]:
        """Move `champion` to the challenger's version and remove `challenger`. Returns the new
        champion and the one it replaced."""
        current = {e.alias: e for e in self.entries() if e.surface == surface}
        challenger = current.get(CHALLENGER)
        if challenger is None:
            raise LookupError(f"{surface} has no challenger alias in the registry")
        self.set_alias(surface, CHAMPION, challenger.version)
        self.clear_alias(surface, CHALLENGER)
        return dataclasses.replace(challenger, alias=CHAMPION), current.get(CHAMPION)


def seed_champions(
    registry: Registry, book: PolicyBook, surfaces: list[str] | None = None
) -> list[dict[str, Any]]:
    """Register every surface's current default and point `champion` at it where no champion is
    set. An existing champion alias is never moved here: that is `promote`'s job."""
    have = {(e.surface, e.alias): e for e in registry.entries()}
    rows = []
    for surface in surfaces or list(SURFACES):
        policy = book.get(book.default_for(surface))
        assert policy is not None  # the policy book validates its defaults at load
        version = registry.register(surface, policy)
        existing = have.get((surface, CHAMPION))
        if existing is None:
            registry.set_alias(surface, CHAMPION, version)
            state = "champion set"
        elif existing.version == version:
            state = "unchanged"
        else:
            state = f"champion stays at version {existing.version} ({existing.policy_id})"
        rows.append({"surface": surface, "policy_id": policy.id, "version": version, "state": state})
    return rows


# ------------------------------------------------------------------ the Lab page


def lab_document(
    resolution: Resolution,
    file_defaults: dict[str, str],
    file_rollouts: RolloutBook,
    history: dict[str, list[dict[str, Any]]] | None = None,
    live: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The registry page of the Lab. `live` is the gateway's own status when the page is built by
    the running API; without it the page says what a gateway started now would do."""
    from reco.ops.labdoc import col, document

    surfaces = []
    for surface in SURFACES:
        champion = resolution.defaults.get(surface, "")
        rollout = resolution.rollouts.rollouts.get(surface)
        file_rollout = file_rollouts.rollouts.get(surface)
        from_registry = {
            r["alias"]
            for r in resolution.applied
            if r["surface"] == surface and r["state"] in ("applied", "same")
        }
        surfaces.append(
            {
                "surface": surface,
                "champion": champion,
                "champion_from": "registry" if CHAMPION in from_registry else "configs/policies.yaml",
                "challenger": rollout.challenger if rollout and rollout.mode != "off" else "none",
                "challenger_from": (
                    "none"
                    if not rollout or rollout.mode == "off"
                    else "registry"
                    if CHALLENGER in from_registry
                    else "configs/rollout.yaml"
                ),
                "mode": rollout.mode if rollout else "off",
                "file_default": file_defaults.get(surface, ""),
                "file_challenger": file_rollout.challenger if file_rollout else "none",
            }
        )
    aliases = [
        {**row, "version": f"v{row['version']}"}
        for row in sorted(resolution.applied, key=lambda r: (r["surface"], r["alias"]))
    ]
    count = {
        s: sum(r["state"] == s for r in resolution.applied) for s in ("applied", "same", "refused", "ignored")
    }
    if live is not None and not live.get("enabled"):
        summary = (
            "This gateway does not read the registry (RECO_REGISTRY_URI is not set): the two config files "
            "decide champion and challenger."
        )
    elif not resolution.applied:
        summary = "No alias is set in the registry: the two config files decide champion and challenger."
    else:
        summary = (
            f"{len(resolution.applied)} alias(es) in the registry: {count['applied']} change what the files say, "
            f"{count['same']} agree with them, {count['refused']} refused."
        )
    sections: list[dict[str, Any]] = [
        {
            "id": "surfaces",
            "title": "Champion and challenger per surface",
            "text": "The champion serves the surface. The challenger is scored in a shadow (logged, shown to "
            "nobody) or served to a small sticky share of visitors (a canary). The registry says who they "
            "are; configs/rollout.yaml says how the challenger is exposed.",
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        col("surface", "Surface"),
                        col("champion", "Champion"),
                        col("champion_from", "Named by"),
                        col("challenger", "Challenger"),
                        col("challenger_from", "Named by"),
                        col("mode", "Exposure"),
                    ],
                    "rows": surfaces,
                }
            ],
        },
        {
            "id": "aliases",
            "title": "Aliases read from the registry",
            "text": "An alias is applied only when its version holds a policy this code defines, with the same "
            "configuration hash. Anything else is refused and the file's choice serves.",
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        col("surface", "Surface"),
                        col("alias", "Alias"),
                        col("version", "Version"),
                        col("policy_id", "Policy"),
                        col("config_hash", "Configuration"),
                        col("state", "State"),
                        col("detail", "Detail"),
                    ],
                    "rows": aliases,
                }
            ]
            if aliases
            else [
                {
                    "type": "note",
                    "tone": "neutral",
                    "text": "No alias is set. `reco ops registry seed` registers every surface's default as its champion.",
                }
            ],
        },
    ]
    if resolution.problems:
        sections[1]["blocks"].append(
            {"type": "note", "tone": "warning", "text": " ".join(f"{p}." for p in resolution.problems)}
        )
    if history:
        rows = [
            {
                "surface": surface,
                "version": f"v{v['version']}",
                "policy_id": v["policy_id"],
                "config_hash": v["config_hash"],
                "aliases": ", ".join(v["aliases"]) or "none",
                "note": v["note"],
            }
            for surface, versions in history.items()
            for v in versions
        ]
        sections.append(
            {
                "id": "versions",
                "title": "Registered versions",
                "text": "A version is one configuration of one policy. Registering the same configuration again "
                "gives the same version; changing the policy in configs/policies.yaml gives a new one.",
                "blocks": [
                    {
                        "type": "table",
                        "columns": [
                            col("surface", "Surface"),
                            col("version", "Version"),
                            col("policy_id", "Policy"),
                            col("config_hash", "Configuration"),
                            col("aliases", "Aliases"),
                            col("note", "Note"),
                        ],
                        "rows": rows,
                    }
                ],
            }
        )
    badges = []
    if live is not None:
        tone = {"applied": "success", "unchanged": "success", "unavailable": "warning"}.get(
            str(live.get("state")), "neutral"
        )
        badges.append({"label": f"gateway: {live.get('state', 'off')}", "tone": tone})
        if live.get("resolved_at"):
            badges.append({"label": f"resolved {live['resolved_at']}", "tone": "neutral"})
    data = {"title": "Model registry", "summary": summary, "badges": badges, "sections": sections}
    return document("registry", data)
