"""The stored answers a prepared plan binds: where they live and which of them its case uses."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    parse_json_bytes,
    require_array,
    require_object,
    require_string,
)
from ..runtime.route_inputs import authenticated_reference
from .artifacts import file_record
from .store import FileStore

if TYPE_CHECKING:
    from ..forward_session.settings import SessionSettings

_ANSWER_LOCATOR = Path("spec/canonical-reference-status.json")
_ANSWERS = Path("docs/evidence/goldens/v1")


def answers_root(root: Path) -> Path:
    """The repository-shaped folder holding the stored answers: KAMERTON_ANSWERS_ROOT when it is
    set, the checkout otherwise. The canonical placement rule decides, and refuses a missing or
    unsafe location rather than falling back to another answer set."""
    placement = importlib.import_module("kamerton_canonical.runner.current_answers.placement")
    directory = cast(Path, placement.answer_directory(root, _ANSWERS.as_posix()))
    return directory.parents[len(_ANSWERS.parts) - 1]


def retained_answer(
    root: Path, store: FileStore, directory: Path, name: str, reference: JsonObject
) -> JsonObject:
    """Copy one authenticated stored answer into the plan's own folder, so that every later read
    of the workload stays inside the checkout, wherever the answers are stored."""
    store.create_once_bytes(
        store.root / name, authenticated_reference(answers_root(root), reference)
    )
    return file_record(root, root / directory / name)


def case_artifacts(root: Path, settings: SessionSettings) -> dict[str, JsonObject]:
    """Select the settings' one stored-answer case and authenticate the parts the plan binds."""
    roles = stored_case_artifacts(
        root,
        require_string(settings.case["roster_id"], "roster"),
        require_string(settings.case["numeric_mode"], "numeric mode"),
    )
    answers = answers_root(root)
    for role in ("logical_input", "logical_target", "apply01_freeze_selection"):
        authenticated_reference(answers, roles[role])
    return roles


def stored_case_artifacts(
    root: Path, roster: str, numeric_mode: str, *, expected_suite_sha256: str | None = None
) -> dict[str, JsonObject]:
    """Authenticate a single case and expose its role references, without choosing a workload."""
    identity = importlib.import_module("kamerton_canonical.runner.protocol.artifact_identity")
    answers = answers_root(root)
    locator = load_json(root / _ANSWER_LOCATOR, "stored-answer locator")
    suite_reference = require_object(locator["suite_manifest"], "suite manifest")
    if expected_suite_sha256 is not None and suite_reference.get("sha256") != expected_suite_sha256:
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "stored case belongs to a different suite")
    suite = parse_json_bytes(authenticated_reference(answers, suite_reference), "suite manifest")
    rows = [require_object(row, "suite case") for row in require_array(suite["cases"], "cases")]
    selected = [
        row
        for row in rows
        if (row.get("roster_id"), row.get("numeric_mode")) == (roster, numeric_mode)
    ]
    if len(selected) != 1:
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "the workload case is absent or ambiguous")
    case = _answer_reference(require_object(selected[0]["manifest"], "case manifest"))
    payload = authenticated_reference(answers, case)
    manifest = identity.decode_case_manifest(
        payload, expected_byte_count=case["byte_count"], expected_sha256=case["sha256"]
    )
    if (manifest.roster_id, manifest.numeric_mode) != (roster, numeric_mode):
        raise BenchmarkError("BENCH_SESSION_SETTINGS", "case manifest differs from its suite row")
    roles = {
        require_string(require_object(row, "artifact")["role"], "role"): _answer_reference(
            require_object(row, "artifact")
        )
        for row in require_array(parse_json_bytes(payload, "case")["artifacts"], "artifacts")
    }
    return {**roles, "case": case}


def _answer_reference(reference: JsonObject) -> JsonObject:
    return {
        "path": (_ANSWERS / require_string(reference["path"], "answer path")).as_posix(),
        "byte_count": int(str(reference["byte_count"])),
        "sha256": require_string(reference["sha256"], "answer digest"),
    }
