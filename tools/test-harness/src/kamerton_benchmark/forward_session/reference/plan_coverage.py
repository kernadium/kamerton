"""Committed network profile specs and batch-1 run-plan coverage checks for reference answers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from kamerton_canonical.errors import CanonicalReferenceError

from ...definition import NETWORK_PROFILE_GLOB
from ...jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    sha256_bytes,
)
from ...models import PLAN_SCHEMA
from ...preview.preview_routes import PLANS_DIRECTORY
from ...training_timing.training_profiles import PROFILE_DIRECTORY
from ..distinct_examples import DISTINCT_EXAMPLE_COUNT
from ..reference_answer import execution_numeric_mode
from ..settings import SETTINGS_SCHEMA, load_session_settings
from ..workload_profile import (
    load_workload_profile,
    profile_examples_digest,
    profile_initialization_digest,
)

RULE_DIRECTORY: Final = "REF_ANSWER_DIRECTORY"
RULE_DUPLICATE: Final = "REF_ANSWER_DUPLICATE"
RULE_FOLDER_DIGEST: Final = "REF_ANSWER_FOLDER_DIGEST"
RULE_FORMAT: Final = "REF_ANSWER_FORMAT"
RULE_IDENTITY: Final = "REF_ANSWER_IDENTITY"
RULE_MISSING: Final = "REF_ANSWER_MISSING"
RULE_PLAN_INVALID: Final = "REF_ANSWER_PLAN_INVALID"
RULE_IDS: Final[frozenset[str]] = frozenset(
    {
        RULE_DIRECTORY,
        RULE_DUPLICATE,
        RULE_FOLDER_DIGEST,
        RULE_FORMAT,
        RULE_IDENTITY,
        RULE_MISSING,
        RULE_PLAN_INVALID,
    }
)


def finding_guidance(rule_id: str) -> str:
    """Actionable explanation and rebuild command for committed reference-answer findings."""
    if rule_id == RULE_PLAN_INVALID:
        return (
            "Why: committed network profiles and forward-session settings plans define batch-1 "
            "coverage; machine-bound prepared plans, malformed JSON, and symlinks cannot be "
            "committed. "
            "Fix: keep only valid network profiles under benchmarks/profiles/ and settings plans "
            f"({SETTINGS_SCHEMA}) under benchmarks/plans/, removing any prepared plan, malformed "
            "JSON, or symlink."
        )
    return (
        "Why: batch-1 reference checks bind the live canonical reference source, pinned profile, "
        "PRNG-001 cross-checked weights, and distinct-example stream; stale, unverified, or "
        "missing committed answers cause lookup misses or unverified verdicts. "
        "Fix: delete stale or duplicate folders under both build/benchmark/reference-answers/ "
        "and benchmarks/reference-answers/ before running "
        "`./kamerton bench reference-answer --plan <prepared-batch-gt-1-plan.json> "
        "--cross-check-initialization` on a batch>1 prepared plan per network, copy the "
        "generated folder from build/benchmark/reference-answers/ into "
        "benchmarks/reference-answers/, and rerun the source-tree audit "
        "(`./kamerton check --comparison-ref <ref>`) before committing."
    )


@dataclass(frozen=True, slots=True)
class StoredAnswerFinding:
    """One staleness, integrity, or coverage failure in committed reference answers."""

    rule_id: str
    subject: str
    message: str
    guidance: str | None = None

    def render(self) -> str:
        detail = self.guidance if self.guidance is not None else finding_guidance(self.rule_id)
        return f"{self.rule_id} {self.subject}: {self.message}. {detail}"


@dataclass(slots=True)
class FindingLog:
    """Mutable collector for ordered audit findings."""

    items: list[StoredAnswerFinding] = field(default_factory=list)

    def add(self, rule_id: str, subject: str, message: str) -> None:
        self.items.append(StoredAnswerFinding(rule_id, subject, message))


@dataclass(frozen=True, slots=True)
class NetworkSpec:
    """Committed benchmark network metadata and live distinct-example input digests."""

    network_id: str
    model_key: str
    model_configuration: JsonObject
    initialization_input: JsonObject
    examples: JsonObject
    batch1_profile_paths: tuple[str, ...]


def canonical_key(document: JsonObject) -> str:
    """Stable RFC 8785 SHA-256 lookup key for a canonical JSON object."""
    return sha256_bytes(canonical_json_bytes(document))


def symlink_ancestor_or_path(root: Path, relative: Path) -> Path | None:
    """Return the first symlink component along relative under root, or None."""
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return current.relative_to(root)
    return None


def load_network_specs(root: Path, log: FindingLog) -> dict[str, NetworkSpec]:
    """Load committed network profiles and derive live seed and distinct-example digests."""
    linked = symlink_ancestor_or_path(root, PROFILE_DIRECTORY)
    if linked is not None:
        log.add(RULE_PLAN_INVALID, linked.as_posix(), "committed profile path traverses a symlink")
        return {}
    profiles_dir = root / PROFILE_DIRECTORY
    if profiles_dir.exists() and not profiles_dir.is_dir():
        log.add(RULE_PLAN_INVALID, PROFILE_DIRECTORY.as_posix(), "not a regular folder")
        return {}
    if not profiles_dir.is_dir():
        log.add(
            RULE_PLAN_INVALID,
            PROFILE_DIRECTORY.as_posix(),
            "committed network profiles folder is missing",
        )
        return {}
    specs: dict[str, NetworkSpec] = {}
    batch1_paths: dict[str, list[str]] = {}
    for profile_path in sorted(profiles_dir.glob(NETWORK_PROFILE_GLOB)):
        relative = profile_path.relative_to(root).as_posix()
        if profile_path.is_symlink():
            log.add(RULE_PLAN_INVALID, relative, "committed profile tree cannot contain symlinks")
            continue
        _collect_network_profile(root, relative, specs, batch1_paths, log)
    return {
        network_id: NetworkSpec(
            network_id=spec.network_id,
            model_key=spec.model_key,
            model_configuration=spec.model_configuration,
            initialization_input=spec.initialization_input,
            examples=spec.examples,
            batch1_profile_paths=tuple(sorted(batch1_paths.get(network_id, ()))),
        )
        for network_id, spec in sorted(specs.items())
    }


def _collect_network_profile(
    root: Path,
    relative: str,
    specs: dict[str, NetworkSpec],
    batch1_paths: dict[str, list[str]],
    log: FindingLog,
) -> None:
    try:
        profile = load_workload_profile(root, Path(relative))
        model_cfg = profile.model_configuration
        model_key = canonical_key(model_cfg)
        existing = specs.get(profile.network_id)
        if existing is None:
            specs[profile.network_id] = NetworkSpec(
                network_id=profile.network_id,
                model_key=model_key,
                model_configuration=model_cfg,
                initialization_input=profile_initialization_digest(profile),
                examples=profile_examples_digest(profile),
                batch1_profile_paths=(),
            )
        elif existing.model_key != model_key:
            log.add(
                RULE_PLAN_INVALID,
                relative,
                f"model_configuration conflicts with earlier profile for {profile.network_id}",
            )
            return
    except (BenchmarkError, CanonicalReferenceError, KeyError, OSError, ValueError) as error:
        log.add(RULE_PLAN_INVALID, relative, str(error))
        return
    if profile.batch_size == 1:
        batch1_paths.setdefault(profile.network_id, []).append(relative)


@dataclass(frozen=True, slots=True)
class PlanCoverageContext:
    """Committed networks and verified live distinct-example answers available to run plans."""

    root: Path
    networks_by_id: dict[str, NetworkSpec]
    valid_examples: dict[tuple[str, str], str]


def _collect_plan_file(
    context: PlanCoverageContext,
    plan_path: Path,
    settings_plans_by_mode: dict[str, list[str]],
    log: FindingLog,
) -> None:
    relative = plan_path.relative_to(context.root).as_posix()
    try:
        document = load_json(plan_path, "benchmark plan")
    except (BenchmarkError, OSError, ValueError) as error:
        log.add(RULE_PLAN_INVALID, relative, str(error))
        return
    schema = document.get("schema")
    if schema == SETTINGS_SCHEMA:
        try:
            loaded = load_session_settings(context.root, Path(relative))
            mode = execution_numeric_mode(loaded.execution)
        except (BenchmarkError, CanonicalReferenceError, KeyError, OSError, ValueError) as error:
            log.add(RULE_PLAN_INVALID, relative, str(error))
            return
        settings_plans_by_mode.setdefault(mode, []).append(relative)
    elif schema == PLAN_SCHEMA:
        log.add(
            RULE_PLAN_INVALID,
            relative,
            "prepared run plans are machine-bound and cannot be committed under benchmarks/plans",
        )
    else:
        log.add(RULE_PLAN_INVALID, relative, f"unrecognized plan schema {schema!r}")


def audit_batch1_run_plans(context: PlanCoverageContext, log: FindingLog) -> None:
    """Require a valid live distinct-example answer for every batch-1 run plan network."""
    linked = symlink_ancestor_or_path(context.root, PLANS_DIRECTORY)
    if linked is not None:
        log.add(RULE_PLAN_INVALID, linked.as_posix(), "committed plan path traverses a symlink")
        return
    plans_dir = context.root / PLANS_DIRECTORY
    if plans_dir.exists() and not plans_dir.is_dir():
        log.add(RULE_PLAN_INVALID, PLANS_DIRECTORY.as_posix(), "not a regular folder")
        return
    if not plans_dir.is_dir():
        log.add(
            RULE_PLAN_INVALID,
            PLANS_DIRECTORY.as_posix(),
            "committed benchmark plans folder is missing",
        )
        return
    settings_plans_by_mode: dict[str, list[str]] = {}
    for entry in sorted(plans_dir.rglob("*")):
        relative = entry.relative_to(context.root)
        entry_link = symlink_ancestor_or_path(context.root, relative)
        if entry_link is not None:
            log.add(
                RULE_PLAN_INVALID,
                entry_link.as_posix(),
                "committed plan tree cannot contain symlinks",
            )
        elif entry.is_file() and entry.suffix == ".json":
            _collect_plan_file(context, entry, settings_plans_by_mode, log)
    batch1_networks = [
        spec
        for spec in sorted(context.networks_by_id.values(), key=lambda item: item.network_id)
        if spec.batch1_profile_paths
    ]
    for mode, plan_paths in sorted(settings_plans_by_mode.items()):
        plan_summary = (
            plan_paths[0]
            if len(plan_paths) == 1
            else f"{plan_paths[0]} (+{len(plan_paths) - 1} more)"
        )
        log.items.extend(
            StoredAnswerFinding(
                RULE_MISSING,
                spec.batch1_profile_paths[0],
                f"no live-matching stored {DISTINCT_EXAMPLE_COUNT}-example answer for batch-1 "
                f"forward network {spec.network_id!r} (numeric_mode={mode!r}, plan={plan_summary})",
            )
            for spec in batch1_networks
            if (spec.network_id, mode) not in context.valid_examples
        )


__all__ = [
    "RULE_DIRECTORY",
    "RULE_DUPLICATE",
    "RULE_FOLDER_DIGEST",
    "RULE_FORMAT",
    "RULE_IDENTITY",
    "RULE_IDS",
    "RULE_MISSING",
    "RULE_PLAN_INVALID",
    "FindingLog",
    "NetworkSpec",
    "PlanCoverageContext",
    "StoredAnswerFinding",
    "audit_batch1_run_plans",
    "canonical_key",
    "finding_guidance",
    "load_network_specs",
    "symlink_ancestor_or_path",
]
