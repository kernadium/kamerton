"""Plain development state references genuine ordinary logs and authenticated coverage parts."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

from ..coverage_core import coverage_gate
from ..coverage_evidence import coverage_part_replay, coverage_raw_reuse
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..coverage_execution.coverage_execution_commands import default_coverage_paths
from ..development import development_selection
from ..development.development_runtime import RuntimeIdentity, runtime_identity
from ..development.selection_explanation import FALLBACK_ALL_FAMILIES, format_selection_reason
from ..gate_execution import component_baselines_from_log
from ..gate_registry import QualityComponent, RegistryError, load_json_object
from . import refactoring
from .judgment import judge_language
from .model import Language


def ordinary_components(
    components: Sequence[QualityComponent], *, root: Path | None = None
) -> tuple[QualityComponent, ...]:
    """Whole-repository duplication is a separately reported global, executed once."""
    rows = tuple(
        replace(row, gates={key: value for key, value in row.gates.items() if key != "duplication"})
        for row in components
    )
    return (
        refactoring.ordinary_components(root, rows)
        if root is not None and (root / refactoring.POLICY_PATH).exists()
        else rows
    )


def part_document(part: coverage_raw_reuse.CoveragePart) -> Mapping[str, object]:
    return asdict(part)


def read_part(value: object) -> coverage_raw_reuse.CoveragePart:
    if not isinstance(value, dict):
        raise RegistryError("language coverage part is absent")
    required = frozenset(coverage_raw_reuse.CoveragePart.__dataclass_fields__)
    if value.keys() != required:
        raise RegistryError("language coverage part fields differ")
    mapping_fields = ("attempt", "input_digests", "artifacts", "projection", "records")
    if any(not isinstance(value[key], dict) for key in mapping_fields):
        raise RegistryError("language coverage part mapping is invalid")
    if not isinstance(value["commands"], list) or not isinstance(value["command_ids"], list):
        raise RegistryError("language coverage command census is invalid")
    return coverage_raw_reuse.CoveragePart(
        str(value["part_id"]),
        cast(Mapping[str, str], value["attempt"]),
        cast(Mapping[str, str], value["input_digests"]),
        tuple(cast(list[Mapping[str, object]], value["commands"])),
        cast(Mapping[str, str], value["artifacts"]),
        cast(Mapping[str, object], value["projection"]),
        str(value["projection_sha256"]),
        tuple(cast(list[str], value["command_ids"])),
        cast(Mapping[str, str], value["records"]),
    )


def load_state(path: Path | None) -> Mapping[str, object]:
    if path is None or (not path.exists() and not path.is_symlink()):
        return {}
    try:
        if path.is_symlink() or not path.is_file():
            raise RegistryError("language state is not a regular file")
        return load_json_object(path)
    except (RegistryError, OSError) as error:
        return {"state_refusal": str(error)}


def write_state(path: Path | None, passes: Mapping[str, object]) -> None:
    if path is None:
        return
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise RegistryError("language state is not a regular file")
    coverage_gate.write_canonical_json(path, {"language_passes": dict(passes)})


def _record(entry: Mapping[str, object], name: str) -> Path:
    value = entry.get(name)
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise RegistryError("language producer record is absent")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or path.is_symlink()
        or not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest() != value["sha256"]
    ):
        raise RegistryError("language producer record changed")
    return path


def record_identity(path: Path) -> Mapping[str, str]:
    if path.is_symlink() or not path.is_file():
        raise RegistryError("language producer record is not regular")
    return {
        "path": path.resolve().as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def inputs(
    root: Path,
    components: Sequence[QualityComponent],
    language: Language,
    runtime: RuntimeIdentity,
    *,
    coverage: bool = True,
) -> Mapping[str, str]:
    if not coverage:
        return development_selection.component_input_digests(
            root, components, language.component_ids, runtime
        )
    return coverage_part_replay.collector_inputs(root, components, language.component_ids, runtime)


def _producer(
    root: Path, language: Language, entry: Mapping[str, object]
) -> tuple[Mapping[str, object], RuntimeIdentity]:
    producer = load_json_object(_record(entry, "producer"))
    before, after = (
        runtime_identity(producer.get("before")),
        runtime_identity(producer.get("after")),
    )
    if not before.observed() or before != after:
        raise RegistryError("language producer runtime changed or is unavailable")
    identity = producer.get("source_commit"), producer.get("source_tree")
    if any(not isinstance(value, str) for value in identity):
        raise RegistryError("language producer source is absent")
    commit, tree = cast(tuple[str, str], identity)
    actual = development_selection._git(root, "rev-parse", commit + "^{tree}")[0].strip()
    if actual != tree or producer.get("language") != language.language_id:
        raise RegistryError("language original source tree or owner differs")
    log = _record(entry, "ordinary_log")
    parts = entry.get("coverage_parts")
    if not isinstance(parts, list):
        raise RegistryError("language coverage proof census is absent")
    if (
        producer.get("ordinary_log") != entry.get("ordinary_log")
        or producer.get("input_digests") != entry.get("input_digests")
        or producer.get("coverage_status") != entry.get("coverage_status")
        or producer.get("enforced_rust_engines") != entry.get("enforced_rust_engines")
        or producer.get("part_ids") != [read_part(part).part_id for part in parts]
        or producer.get("parts_sha256")
        != coverage_gate.sha256_bytes(coverage_gate.canonical_json_bytes(parts))
    ):
        raise RegistryError("language producer log, inputs or parts binding differs")
    passed = component_baselines_from_log(
        root,
        ordinary_components(language.components, root=root),
        log,
        hashlib.sha256(log.read_bytes()).hexdigest(),
        (before, after),
    )
    if set(passed) != language.component_ids:
        raise RegistryError("language ordinary command census is incomplete or failed")
    return producer, before


def _coverage_scope(root: Path) -> CoverageScope:
    if not (root / refactoring.POLICY_PATH).exists():
        return FULL_COVERAGE_SCOPE
    return refactoring.load(root).coverage_scope


def _ordinary_only(root: Path, language: Language, entry: Mapping[str, object]) -> bool:
    ordinary_only = entry.get("coverage_status") == refactoring.SUSPENDED
    if (root / refactoring.POLICY_PATH).exists():
        policy = refactoring.load(root)
        suspended = not policy.enabled(language.language_id)
        if suspended != ordinary_only:
            raise RegistryError("language coverage mode changed; a fresh matching pass is required")
        if language.language_id == "rust" and not suspended:
            expected_partial = list(policy.enforced_rust_engines) if policy.rust_partial else None
            if entry.get("enforced_rust_engines") != expected_partial:
                raise RegistryError(
                    "language coverage mode changed; a fresh matching pass is required"
                )
    return ordinary_only


def _stored_parts(
    entry: Mapping[str, object], ordinary_only: bool
) -> tuple[coverage_raw_reuse.CoveragePart, ...]:
    stored = entry.get("coverage_parts")
    if not isinstance(stored, list):
        raise RegistryError("language coverage proof census is absent")
    parts = tuple(read_part(value) for value in stored)
    if ordinary_only and parts:
        raise RegistryError("suspended coverage cannot retain covered parts")
    return parts


def _validate_covered_parts(
    root: Path,
    language: Language,
    parts: tuple[coverage_raw_reuse.CoveragePart, ...],
    producer: Mapping[str, object],
    runtime: RuntimeIdentity,
) -> None:
    if language.part_id is not None and language.part_id not in {part.part_id for part in parts}:
        raise RegistryError("language owning collector is missing")
    scope = _coverage_scope(root)
    for part in parts:
        expected = coverage_part_replay.part_inputs(part, root, identity=runtime, scope=scope)
        coverage_raw_reuse.validate_part(part, expected, root=root, scope=scope)
    if any(
        part.part_id == language.part_id
        and part.attempt["source_commit"] != producer["source_commit"]
        for part in parts
    ):
        raise RegistryError("language ordinary and owning coverage producers differ")
    decision = coverage_gate.load_coverage_decision(default_coverage_paths(root))
    judgment = judge_language(root, language, parts, decision, scope=scope)
    if judgment.get("status") not in {"passed", "not_measured"}:
        raise RegistryError("language current coverage floors do not pass")


def validate_pass(
    root: Path,
    components: Sequence[QualityComponent],
    language: Language,
    entry: object,
    runtime: RuntimeIdentity,
) -> tuple[coverage_raw_reuse.CoveragePart, ...]:
    if not isinstance(entry, dict) or entry.get("status") != "passed":
        raise RegistryError("language has no complete successful pass")
    ordinary_only = _ordinary_only(root, language, entry)
    producer, before = _producer(root, language, entry)
    if not before.reusable(language.component_ids) or not runtime.reusable(language.component_ids):
        raise RegistryError(
            "language recorded runtime versions are unavailable: "
            + "; ".join((*before.unbound_inputs, *runtime.unbound_inputs))
        )
    selection = development_selection.select_components(
        root,
        components,
        dict.fromkeys(language.component_ids, str(producer["source_commit"])),
        (before, runtime),
        instrumented=not ordinary_only,
    )
    if selection.run & language.component_ids:
        raise RegistryError("language source or runtime inputs changed since its genuine producer")
    if entry.get("input_digests") != inputs(
        root, components, language, runtime, coverage=not ordinary_only
    ):
        raise RegistryError("language consumed inputs changed")
    parts = _stored_parts(entry, ordinary_only)
    if ordinary_only:
        return ()
    _validate_covered_parts(root, language, parts, producer, runtime)
    return parts


def select_passes(
    root: Path,
    languages: Sequence[Language],
    state: Mapping[str, object],
    runtime: RuntimeIdentity,
) -> tuple[Mapping[str, Mapping[str, object]], Mapping[str, str]]:
    """Recompute the existing input closure for development-only pass candidates."""
    if state.get("state_refusal"):
        return {}, dict.fromkeys(
            (row.language_id for row in languages), str(state["state_refusal"])
        )
    components = tuple(component for language in languages for component in language.components)
    stored = state.get("language_passes", {})
    if not isinstance(stored, dict):
        return {}, dict.fromkeys(
            (row.language_id for row in languages), "language pass state is invalid"
        )
    kept: dict[str, Mapping[str, object]] = {}
    refusals: dict[str, str] = {}
    for language in languages:
        candidate = stored.get(language.language_id)
        try:
            validate_pass(root, components, language, candidate, runtime)
        except Exception as error:
            refusals[language.language_id] = str(error)
        else:
            kept[language.language_id] = cast(Mapping[str, object], candidate)
    return kept, refusals


@dataclass(frozen=True, slots=True)
class SelectionOutcome:
    kept: Mapping[str, Mapping[str, object]]
    refusals: Mapping[str, str]
    reason: str


def _owned_selection_triggers(
    selected: development_selection.Selection, component_ids: frozenset[str]
) -> tuple[str, ...]:
    if selected.requires_full or FALLBACK_ALL_FAMILIES in selected.triggers:
        return selected.triggers
    owned = sorted(
        {
            trigger
            for component_id in component_ids
            for trigger in selected.component_triggers.get(component_id, ())
        }
    )
    return tuple(owned) if owned else (FALLBACK_ALL_FAMILIES,)


def _language_selection_triggers(
    root: Path,
    components: Sequence[QualityComponent],
    language: Language,
    candidate_refusal: tuple[object, str],
    runtime: RuntimeIdentity,
) -> tuple[str, ...]:
    candidate, refusal = candidate_refusal
    if not isinstance(candidate, dict) or candidate.get("status") != "passed":
        return ("state:no-prior-pass",)
    try:
        ordinary_only = _ordinary_only(root, language, candidate)
        producer, before = _producer(root, language, candidate)
        if not before.reusable(language.component_ids) or not runtime.reusable(
            language.component_ids
        ):
            return (FALLBACK_ALL_FAMILIES, "runtime:unrecordable")
        selected = development_selection.select_components(
            root,
            components,
            dict.fromkeys(language.component_ids, str(producer["source_commit"])),
            (before, runtime),
            instrumented=not ordinary_only,
        )
        if selected.run & language.component_ids:
            return _owned_selection_triggers(selected, language.component_ids)
    except Exception:
        return ("state:refused",)
    return ("inputs:changed",) if "consumed inputs changed" in refusal else ("state:refused",)


def select_passes_explained(
    root: Path,
    languages: Sequence[Language],
    state: Mapping[str, object],
    runtime: RuntimeIdentity,
) -> SelectionOutcome:
    """Select retained language passes and compute one single-line explanation."""
    kept, refusals = select_passes(root, languages, state, runtime)
    run_units = tuple(row.language_id for row in languages if row.language_id not in kept)
    kept_units = tuple(row.language_id for row in languages if row.language_id in kept)
    if not run_units:
        reason = format_selection_reason(run_units, kept_units, ("unchanged",))
        return SelectionOutcome(kept, refusals, reason)
    if state.get("state_refusal") or not isinstance(state.get("language_passes", {}), dict):
        reason = format_selection_reason(
            run_units, kept_units, (FALLBACK_ALL_FAMILIES, "state:invalid")
        )
        return SelectionOutcome(kept, refusals, reason)
    stored = cast(Mapping[str, object], state.get("language_passes", {}))
    components = tuple(component for language in languages for component in language.components)
    triggers: set[str] = set()
    for language in languages:
        if language.language_id in kept:
            continue
        triggers.update(
            _language_selection_triggers(
                root,
                components,
                language,
                (stored.get(language.language_id), refusals.get(language.language_id, "")),
                runtime,
            )
        )
    if not kept_units and triggers == {"state:no-prior-pass"}:
        triggers.add(FALLBACK_ALL_FAMILIES)
    return SelectionOutcome(
        kept, refusals, format_selection_reason(run_units, kept_units, triggers)
    )
