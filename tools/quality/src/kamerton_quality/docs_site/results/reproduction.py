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
    COMMAND_TEMPLATE_BY_POINT,
    KNOWN_DEFECT_DESCRIPTIONS,
)

from ..render import heading_slug

_MAIN_CODE = "https://github.com/kernadium/kamerton"
_FORWARD = COMMAND_TEMPLATE_BY_POINT[("forward", "diagnostic_network_2_batch1_existing_2a_streams")]
_FORWARD_LARGE = COMMAND_TEMPLATE_BY_POINT[
    ("forward", "diagnostic_network_2_batch16384_existing_2a_streams")
]
_TRAIN_POINT = "network_2_batch16384_adamw32"
_TRAIN = COMMAND_TEMPLATE_BY_POINT[("ordinary_train_session_completed_work_v1", _TRAIN_POINT)]
_GPU_SETUP = (
    "set -eu\n"
    "set --\n"
    'if [ -n "${GPU_DEVICE_PATH:-}" ]; then set -- --gpu-device-path "$GPU_DEVICE_PATH"; fi\n'
)
_APPLY_ROUTE = '--route "$ROUTE" --lock "$MACHINE_LOCK" "$@"'
_FORWARD_SETUP = (
    _GPU_SETUP
    + "mkdir -p build/benchmark\n"
    + "workspace=$(mktemp -d build/benchmark/preview-forward.XXXXXX)\n"
)
_FORWARD_STORAGE = (
    '--tuning-store "$(pwd -P)/$workspace/tuning" --state-root "$workspace/state" --json'
)
_TRAIN_STATE = '"$workspace/state"'
_SELECT_PLAN_PY = (
    "import hashlib, json, sys; from pathlib import Path; "
    "idx = json.loads(Path(sys.argv[1]).read_bytes()); "
    "plans = Path(sys.argv[4]).resolve(); "
    "pts = [p for r in idx['routes'] if r.get('route_id') == sys.argv[2] "
    "for p in r.get('points', []) if p.get('point_id') == sys.argv[3]]; "
    "(len(pts) == 1 and pts[0].get('status') == 'admitted') "
    "or sys.exit('training point not admitted'); "
    "ref = pts[0]['plan']; raw = ref['path']; "
    "(isinstance(raw, str) and chr(10) not in raw) or sys.exit('invalid plan path'); "
    "p = Path(raw); "
    "(not p.is_absolute() and '..' not in p.parts and not p.is_symlink() "
    "and p.is_file() and p.resolve().is_relative_to(plans)) "
    "or sys.exit('invalid plan path'); "
    "(hashlib.sha256(p.read_bytes()).hexdigest() == ref['sha256']) "
    "or sys.exit('plan sha256 mismatch'); "
    "print(raw)"
)
_READ_LIST_REV_PY = (
    "import json, sys; from pathlib import Path; "
    "e = json.loads(Path(sys.argv[1]).read_bytes()); "
    "d = e.get('data') if isinstance(e, dict) else None; "
    "r = d.get('revision') if isinstance(d, dict) else None; "
    "(isinstance(e, dict) and e.get('status') == 'success' and isinstance(d, dict) "
    "and d.get('kind') == 'queue_list' and type(r) is int and r >= 0) "
    "or sys.exit('bad queue list'); "
    "print(r)"
)
_READ_ADD_FIELD_PY = (
    "import json, sys; from pathlib import Path; "
    "e = json.loads(Path(sys.argv[1]).read_bytes()); "
    "d = e.get('data') if isinstance(e, dict) else None; "
    "k = sys.argv[2]; v = d.get(k) if isinstance(d, dict) else None; "
    "(isinstance(e, dict) and e.get('status') == 'success' and isinstance(d, dict) "
    "and d.get('kind') == 'queue_add') or sys.exit('bad queue add'); "
    "((isinstance(v, str) and bool(v) and chr(10) not in v) if k == 'job_id' "
    "else (type(v) is int and v >= 0)) or sys.exit('bad queue add field'); "
    "print(v)"
)
_TEMPLATES = {
    _FORWARD: (
        "Reproduce Network 2 forward at batch 1",
        _FORWARD_SETUP
        + (
            f"./kamerton bench run-routes {_APPLY_ROUTE} "
            "--workload-profile benchmarks/profiles/network-2-batch1.json "
            f"{_FORWARD_STORAGE}"
        ),
        "",
    ),
    _FORWARD_LARGE: (
        "Reproduce Network 2 forward at batch 16,384",
        _FORWARD_SETUP
        + (
            f"./kamerton bench run-routes {_APPLY_ROUTE} "
            "--workload-profile benchmarks/profiles/network-2-batch16384.json "
            f"{_FORWARD_STORAGE}"
        ),
        "",
    ),
    _TRAIN: (
        "Reproduce Network 2 AdamW32 training at batch 16,384",
        _GPU_SETUP
        + (
            "py=.venv/bin/python\n"
            'if [ ! -x "$py" ]; then py=python3; fi\n'
            "mkdir -p build/benchmark\n"
            "workspace=$(mktemp -d build/benchmark/preview-train.XXXXXX)\n"
            f"./kamerton bench prepare-training-plans {_APPLY_ROUTE} --observe-runtime "
            '--output-directory "$workspace/plans" '
            f'--state-root {_TRAIN_STATE} --json > "$workspace/prepare.json"\n'
            f'PLAN_PATH=$("$py" -I -c "{_SELECT_PLAN_PY}" '
            f'"$workspace/plans/training-plans.json" "$ROUTE" "{_TRAIN_POINT}" '
            '"$workspace/plans")\n'
            f"./kamerton bench queue list --state-root {_TRAIN_STATE} --json "
            '> "$workspace/queue-list.json"\n'
            f'QUEUE_REVISION=$("$py" -I -c "{_READ_LIST_REV_PY}" "$workspace/queue-list.json")\n'
            './kamerton bench queue add --plan "$PLAN_PATH" --expected-revision "$QUEUE_REVISION" '
            f'--client-request-id "preview-add-$ROUTE" --state-root {_TRAIN_STATE} --json '
            '> "$workspace/queue-add.json"\n'
            f'JOB_ID=$("$py" -I -c "{_READ_ADD_FIELD_PY}" "$workspace/queue-add.json" job_id)\n'
            f'RESULTING_REVISION=$("$py" -I -c "{_READ_ADD_FIELD_PY}" '
            '"$workspace/queue-add.json" resulting_revision)\n'
            './kamerton bench run --job-id "$JOB_ID" --expected-revision "$RESULTING_REVISION" '
            f'--client-request-id "preview-run-$ROUTE" --state-root {_TRAIN_STATE} --json'
        ),
        (
            "Each invocation creates a fresh workspace and keeps prior workspaces. "
            "The script reads `$workspace/plans/training-plans.json`, selects only point "
            f"`{_TRAIN_POINT}` for `$ROUTE`, verifies its plan SHA-256, derives `PLAN_PATH`, "
            "`QUEUE_REVISION`, `JOB_ID`, and `RESULTING_REVISION` from the fresh JSON replies, "
            "and stops immediately if the point was not admitted or any command fails."
        ),
    ),
}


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
                KNOWN_DEFECT_DESCRIPTIONS[code] for code in self.known_defects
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


def template_anchor(identity: str) -> str:
    return heading_slug(_TEMPLATES[identity][0])


def template_markdown(identities: set[str]) -> list[str]:
    if not identities:
        return []
    lines = [
        "Export `ROUTE` as the route shown in the table and `MACHINE_LOCK` as the shared "
        "absolute machine lock path. Export `GPU_DEVICE_PATH` only for GPU routes, as the "
        "verified local device directory. Run from the linked source revision.",
        "",
        "For a GPU route, save the command block as `reproduce.sh`. Export "
        "`KAMERTON_GPU_AUTHORITY` as the absolute path of the existing GPU lock shared "
        "by all jobs on this device. It must be a different file from `MACHINE_LOCK`. "
        'Run `flock --exclusive "$KAMERTON_GPU_AUTHORITY" sh ./reproduce.sh` so the '
        "benchmark inherits the held lock. If your scheduler already gives the script "
        "that exclusive lock descriptor, run the script directly; do not lock it twice. "
        "CPU routes do not need this GPU lock.",
        "",
    ]
    for identity, (heading, command, instructions) in _TEMPLATES.items():
        if identity in identities:
            lines.extend((f"## {heading}", ""))
            if instructions:
                lines.extend((instructions, ""))
            lines.extend(("```sh", command, "```", ""))
    return lines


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
) -> ReleasedCode | None:
    if released_code is None:
        return None
    if recorded_revision == released_code.revision:
        return (
            released_code if recorded_tree is None or recorded_tree == released_code.tree else None
        )
    if earlier_released_code is not None and recorded_revision == earlier_released_code.revision:
        return earlier_released_code if recorded_tree == earlier_released_code.tree else None
    if recorded_tree is not None and recorded_tree == released_code.tree:
        return released_code
    return None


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
        released_code, earlier_released_code, recorded_revision, recorded_tree
    )
    matches_pin = matched_code is not None
    route_doc = require_object(document["route"], "public route")
    engine_id = str(route_doc["engine_id"])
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
    known_defects = (
        tuple(str(item) for item in raw_defect_ids)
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
