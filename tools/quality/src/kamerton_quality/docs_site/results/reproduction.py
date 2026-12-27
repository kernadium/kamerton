"""Release reproduction text from reviewed command templates, never captured process argv."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
)
from kamerton_benchmark.publication.public_rows.output_check import PYTORCH_ENGINE_IDS
from kamerton_benchmark.publication.public_rows.validation import (
    KNOWN_DEFECT_DESCRIPTIONS,
    REQUIRED_DEFECT_IDS_BY_ROUTE,
    V010_PUBLIC_COMMIT,
    V010_PUBLIC_TREE,
)

from .reproduction_templates import _TEMPLATES, template_anchor, template_markdown

_MAIN_CODE = "https://github.com/kernadium/kamerton"


@dataclass(frozen=True, slots=True)
class ReleasedCode:
    revision: str
    tree: str
    read_file: Callable[[str], bytes | None]
    contains_scope: Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class Reproduction:
    route: str
    template: str | None = None
    source_revision: str | None = None
    source_tree: str | None = None
    source_url: str | None = None
    machine: str | None = None
    runtime: str | None = None
    defects_reviewed: bool = False
    source_matches_pin: bool = False
    known_defects: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return all(
            (
                self.template,
                self.source_revision,
                self.source_tree,
                self.source_url,
                self.machine,
                self.runtime,
                self.defects_reviewed,
            )
        )

    def record(self) -> dict[str, object]:
        section = None if self.template is None else template_anchor(self.template)
        return {
            "route": self.route,
            "template": self.template,
            "command_section": section,
            "source_revision": self.source_revision,
            "source_tree": self.source_tree,
            "source_url": self.source_url,
            "machine": self.machine,
            "runtime": self.runtime,
            "defects_reviewed": self.defects_reviewed,
            "known_defects": list(self.known_defects),
            "metadata_complete": self.complete,
        }

    def markdown(self) -> str:
        command = (
            "Command not recorded"
            if self.template is None
            else f"[`{self.route}`](#{template_anchor(self.template)})"
        )
        if self.source_url is not None:
            code = f"[Code]({self.source_url})"
        elif self.source_matches_pin:
            code = "Code link unavailable"
        elif self.source_revision is not None:
            code = "Code revision recorded (not pinned to release source)"
        else:
            code = "Code revision not recorded"
        tree_text = (
            f"Git tree `{self.source_tree}`"
            if self.source_tree is not None
            else "Git tree not recorded"
        )
        if not self.defects_reviewed:
            defects_text = "Defects not reviewed"
        elif self.known_defects:
            defects_text = "Known defects: " + ", ".join(
                _DISPLAY_DEFECT_DESCRIPTIONS.get(code, KNOWN_DEFECT_DESCRIPTIONS[code])
                for code in self.known_defects
            )
        else:
            defects_text = "No known defects reported"
        return "; ".join(
            (
                command,
                code,
                tree_text,
                self.machine or "Power mode not recorded",
                self.runtime or "Runtime not recorded",
                defects_text,
            )
        )


_ALL_ROUTE_OWNED_DEFECT_IDS = frozenset(
    defect_id for ids in REQUIRED_DEFECT_IDS_BY_ROUTE.values() for defect_id in ids
)
_DISPLAY_DEFECT_DESCRIPTIONS: dict[str, str] = {
    "julia_reactant_gpu_xla_tuning_off_gfx1151": (
        "Julia Reactant runs XLA with tuning switched off on gfx1151"
    ),
    "mojo_cpu_unpacked_8byte_slots": (
        "Outside packed matrix-multiply operands, the Mojo processor route keeps unpacked tensor "
        "views, decoded parameters, and returned outputs and losses in 8-byte slots, while "
        "working compute buffers and optimizer state keep each value at its own size"
    ),
    "mojo_gpu_not_qualified_tf32_enabled": (
        "Mojo on the GPU is not qualified and keeps use_tf32=True for gfx1151 compilation "
        "(no TF32 hardware path exists on AMD RDNA 3.5)"
    ),
}


__all__ = ["ReleasedCode", "Reproduction", "reproduction", "template_anchor", "template_markdown"]


def _normalised_scope(code: ReleasedCode, engine_id: str) -> str | None:
    if engine_id in PYTORCH_ENGINE_IDS:
        return _comparison_scope(code, engine_id)
    raw = code.read_file("spec/engines.json")
    if raw is None:
        return None
    engines = parse_json_bytes(raw, "release engine registry")
    for value in require_array(engines["engines"], "engine registry"):
        entry = require_object(value, "engine registry row")
        if entry["engine_id"] != engine_id:
            continue
        documentation = require_object(entry["documentation"], "engine documentation")
        readme = Path(require_string(documentation["reproduction"], "reproduction path"))
        if readme.is_absolute() or ".." in readme.parts or readme.parts[:1] != ("src",):
            return None
        if code.read_file(readme.as_posix()) is not None:
            return readme.parent.as_posix()
    return None


def _comparison_scope(code: ReleasedCode, engine_id: str) -> str | None:
    raw = code.read_file("spec/python-package-layout.json")
    if raw is None:
        return None
    document = parse_json_bytes(raw, "release Python package layout")
    for value in require_array(document.get("comparison_anchors"), "comparison anchors"):
        entry = require_object(value, "comparison anchor")
        if entry["anchor_id"] != engine_id:
            continue
        package = require_object(entry["package"], "comparison anchor package")
        scope = Path(require_string(package["production_root"], "comparison anchor source root"))
        if scope.is_absolute() or ".." in scope.parts or scope.parts[:1] != ("src",):
            return None
        if code.contains_scope(scope.as_posix()):
            return scope.as_posix()
    return None


def _recorded_object_id(context: JsonObject, field: str, label: str) -> str | None:
    entry = require_object(context[field], f"public {label}")
    return (
        require_string(entry["value"], f"public {label}") if entry["status"] == "recorded" else None
    )


def _matching_released_code(
    released_code: ReleasedCode | None,
    earlier_released_code: ReleasedCode | None,
    recorded_revision: str | None,
    recorded_tree: str | None,
    *,
    strict_reused_v010_only: bool = False,
) -> ReleasedCode | None:
    if released_code is None:
        return None
    if strict_reused_v010_only:
        exact_v010 = (
            earlier_released_code is not None
            and earlier_released_code.revision == V010_PUBLIC_COMMIT
            and earlier_released_code.tree == V010_PUBLIC_TREE
            and recorded_revision == V010_PUBLIC_COMMIT
            and recorded_tree == V010_PUBLIC_TREE
        )
        return earlier_released_code if exact_v010 else None
    if recorded_revision == released_code.revision:
        return (
            released_code if recorded_tree is None or recorded_tree == released_code.tree else None
        )
    if earlier_released_code is not None and recorded_revision == earlier_released_code.revision:
        return earlier_released_code if recorded_tree == earlier_released_code.tree else None
    return (
        released_code if recorded_tree is not None and recorded_tree == released_code.tree else None
    )


def _released_code_url(matched_code: ReleasedCode | None, engine_id: str) -> str | None:
    if matched_code is None:
        return None
    try:
        scope = _normalised_scope(matched_code, engine_id)
    except BenchmarkError, KeyError, ValueError:
        return None
    if scope is None:
        return None
    return f"{_MAIN_CODE}/tree/{matched_code.revision}/{quote(scope, safe='/')}"


def reproduction(
    document: JsonObject,
    *,
    route: str,
    released_code: ReleasedCode | None,
    earlier_released_code: ReleasedCode | None = None,
    strict_reused_v010_only: bool = False,
) -> Reproduction:
    """Consume only context the public row validator already admitted."""
    if earlier_released_code is not None and released_code is None:
        raise ValueError("earlier public source commit requires a pinned public source commit")
    if document.get("run_context") is None:
        return Reproduction(route)
    context = require_object(document["run_context"], "public run context")
    command = require_object(context["command"], "public command")
    machine = require_object(context["machine"], "public machine fields")
    runtime = require_object(context["runtime"], "public runtime fields")
    defects = require_object(context["known_defects"], "public defect review")
    template_id = command["template_id"]
    template = template_id if isinstance(template_id, str) and template_id in _TEMPLATES else None
    recorded_revision = _recorded_object_id(context, "source_revision", "source revision")
    recorded_tree = _recorded_object_id(context, "source_tree", "source tree")
    matched_code = _matching_released_code(
        released_code,
        earlier_released_code,
        recorded_revision,
        recorded_tree,
        strict_reused_v010_only=strict_reused_v010_only,
    )
    matches_pin = matched_code is not None
    route_doc = require_object(document["route"], "public route")
    engine_id = require_string(route_doc["engine_id"], "public route engine_id")
    target = require_string(route_doc["target"], "public route target")
    route_name = require_string(route_doc["name"], "public route name")
    code_url = _released_code_url(matched_code, engine_id)
    machine_label = (
        f"{str(machine['class']).capitalize()}, power mode: {machine['power_mode']}"
        if (machine["status"] == "recorded")
        else None
    )
    runtime_label = None
    if runtime["status"] == "recorded":
        runtime_label = f"{route_name} {runtime['version']} ({runtime['mode']})"
    elif runtime["status"] == "not_applicable" and engine_id not in PYTORCH_ENGINE_IDS:
        runtime_label = "Separate framework runtime not applicable"
    raw_defect_ids = defects.get("ids")
    route_defect_ids = frozenset(REQUIRED_DEFECT_IDS_BY_ROUTE.get((engine_id, target), ()))
    known_defects = (
        tuple(
            str(item)
            for item in raw_defect_ids
            if str(item) in route_defect_ids or str(item) not in _ALL_ROUTE_OWNED_DEFECT_IDS
        )
        if defects["status"] == "reviewed" and isinstance(raw_defect_ids, list)
        else ()
    )
    return Reproduction(
        route,
        template,
        recorded_revision,
        recorded_tree,
        code_url,
        machine_label,
        runtime_label,
        defects["status"] == "reviewed",
        matches_pin,
        known_defects,
    )
