"""Verify committed forward reference answers against live identity and batch-1 run plans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.data_type import NumericMode, require_numeric_mode
from kamerton_canonical.errors import CanonicalReferenceError

from ...jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_object,
    require_sha256,
    require_string,
)
from ..distinct_examples import DISTINCT_EXAMPLE_COUNT
from ..reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    NUMERICS_DECISION,
    answer_file,
    answer_folder,
    model_from_configuration,
    output_tensor_dtype,
    reference_profile,
    validate_answer_payload,
    weights_budget,
)
from ..reference_examples import EXAMPLES_SCHEMA, network_examples_identity
from ..reference_weights import file_digest
from .answer_files import cross_check_defect
from .plan_coverage import (
    RULE_DIRECTORY,
    RULE_DUPLICATE,
    RULE_FOLDER_DIGEST,
    RULE_FORMAT,
    RULE_IDENTITY,
    RULE_IDS,
    FindingLog,
    NetworkSpec,
    PlanCoverageContext,
    StoredAnswerFinding,
    audit_batch1_run_plans,
    canonical_key,
    load_network_specs,
    symlink_ancestor_or_path,
)
from .source import CANONICAL_PACKAGE, reference_source_at

_CANONICAL_SOURCE_SUBJECT: Final = CANONICAL_PACKAGE.as_posix()
_LIVE_SOURCE_GUIDANCE: Final = (
    "Why: committed reference answers are verified against the live canonical reference source "
    "closure; without it, answer freshness cannot be established. "
    "Fix: restore canonical-reference/src/kamerton_canonical and run with "
    "canonical-reference/src on PYTHONPATH."
)
_LIVE_PROFILE_GUIDANCE: Final = (
    "Why: committed reference answers bind the pinned NUMERICS-001 generation profile from "
    "spec/decisions/NUMERICS-001.json and the canonical suite authority. "
    "Fix: restore spec/decisions/NUMERICS-001.json and ensure canonical-reference/src and "
    "canonical-reference (witnesses) are on PYTHONPATH."
)


@dataclass(frozen=True, slots=True)
class _LiveContext:
    """Live canonical reference metadata and committed network specifications."""

    root: Path
    reference_source: JsonObject
    reference_profile: JsonObject
    networks_by_model: dict[str, NetworkSpec]


@dataclass(frozen=True, slots=True)
class _ValidatedExamples:
    """Parsed identity facts needed to validate stored answer payloads and coverage."""

    numeric_mode: NumericMode
    model: ModelConfiguration
    network: NetworkSpec | None


def _format_source(value: JsonValue) -> str:
    if not isinstance(value, dict):
        return repr(value)
    return f"file_count={value.get('file_count')!r}, sha256={str(value.get('sha256', ''))[:12]!r}"


def _format_profile(value: JsonValue) -> str:
    return (
        str(value.get("canonical_numerics_id", value)) if isinstance(value, dict) else repr(value)
    )


def _format_identity_mismatch(
    key: str, actual: JsonValue, expected: JsonValue, network_id: str | None
) -> str:
    if key == "reference_source":
        return (
            f"stored reference_source ({_format_source(actual)}) differs from live "
            f"reference_source ({_format_source(expected)})"
        )
    if key == "reference_profile":
        return (
            f"stored reference_profile ({_format_profile(actual)}) differs from live "
            f"reference_profile ({_format_profile(expected)})"
        )
    if key == "initialization_input":
        return f"initialization_input differs from committed {network_id} seed"
    if key == "examples":
        return (
            f"examples digest differs from live {DISTINCT_EXAMPLE_COUNT}-example stream "
            f"for {network_id}"
        )
    if key == "example_count":
        return f"example_count {actual!r} differs from {expected}"
    return f"identity.{key} ({actual!r}) differs from live expected value ({expected!r})"


def _check_live_provenance(
    subject: str, identity: JsonObject, live: _LiveContext, log: FindingLog
) -> None:
    if identity.get("reference_source") != live.reference_source:
        log.add(
            RULE_IDENTITY,
            subject,
            _format_identity_mismatch(
                "reference_source", identity.get("reference_source"), live.reference_source, None
            ),
        )
    if identity.get("reference_profile") != live.reference_profile:
        log.add(
            RULE_IDENTITY,
            subject,
            _format_identity_mismatch(
                "reference_profile", identity.get("reference_profile"), live.reference_profile, None
            ),
        )


def _check_cross_check(
    subject: str, document: JsonObject, identity: JsonObject, log: FindingLog
) -> None:
    defect = cross_check_defect(document, identity)
    if defect is not None:
        log.add(RULE_IDENTITY, subject, defect)


def _report_identity_differences(
    subject: str,
    actual: JsonObject,
    expected: JsonObject,
    network_id: str,
    log: FindingLog,
) -> None:
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        details = [
            *([f"missing {', '.join(missing)}"] if missing else ()),
            *([f"unexpected {', '.join(extra)}"] if extra else ()),
        ]
        log.add(RULE_IDENTITY, subject, "stored identity fields differ: " + "; ".join(details))
    for key in sorted(set(expected) & set(actual)):
        if actual[key] != expected[key]:
            log.add(
                RULE_IDENTITY,
                subject,
                _format_identity_mismatch(key, actual[key], expected[key], network_id),
            )


def _validate_identity(
    subject: str,
    document: JsonObject,
    identity: JsonObject,
    live: _LiveContext,
    log: FindingLog,
) -> _ValidatedExamples | None:
    identity_schema = identity.get("schema")
    if identity_schema != EXAMPLES_SCHEMA:
        _check_live_provenance(subject, identity, live, log)
        log.add(
            RULE_IDENTITY,
            subject,
            f"unsupported committed answer identity schema {identity_schema!r}; "
            f"expected {EXAMPLES_SCHEMA!r}",
        )
        return None
    try:
        numeric_mode = require_numeric_mode(identity["numeric_mode"])
        model_cfg = require_object(identity["model_configuration"], "model configuration")
        model = model_from_configuration(model_cfg)
        expected_bytes = weights_budget(model).maximum_file_byte_count
        weights = file_digest(identity["weights"])
        require_sha256(weights["sha256"], "weights digest", error_code="BENCH_REFERENCE_ANSWER")
        parameters = file_digest(document["parameters"])
    except (BenchmarkError, CanonicalReferenceError, KeyError, ValueError) as error:
        _check_live_provenance(subject, identity, live, log)
        log.add(RULE_IDENTITY, subject, str(error))
        return None
    if parameters != weights:
        log.add(RULE_IDENTITY, subject, "top-level parameters digest differs from identity.weights")
    if weights["byte_count"] != expected_bytes:
        log.add(
            RULE_IDENTITY,
            subject,
            f"weights byte_count {weights['byte_count']} differs from inventory {expected_bytes}",
        )
    network = live.networks_by_model.get(canonical_key(model_cfg))
    if network is None:
        _check_live_provenance(subject, identity, live, log)
        log.add(RULE_IDENTITY, subject, "model_configuration matches no committed network profile")
        return _ValidatedExamples(numeric_mode, model, None)
    expected = network_examples_identity(
        {
            "model_configuration": network.model_configuration,
            "numeric_mode": numeric_mode,
            "initialization_input": network.initialization_input,
            "weights": weights,
            "reference_profile": live.reference_profile,
            "reference_source": live.reference_source,
        },
        examples=network.examples,
    )
    if identity != expected:
        _report_identity_differences(subject, identity, expected, network.network_id, log)
    return _ValidatedExamples(numeric_mode, model, network)


def _validate_answer_files(
    subject: str,
    folder: Path,
    document: JsonObject,
    validated: _ValidatedExamples,
    log: FindingLog,
) -> None:
    expected_dtype = output_tensor_dtype(validated.numeric_mode)
    expected_shape = (DISTINCT_EXAMPLE_COUNT, validated.model.output_width)
    try:
        output, _asset, _refusal = validate_answer_payload(folder, document)
        if (output.dtype, output.shape) != (expected_dtype, expected_shape):
            log.add(
                RULE_FORMAT,
                subject,
                f"output tensor layout differs from expected {expected_dtype} {expected_shape}",
            )
        attestation = require_object(document.get("runtime_attestation"), "runtime attestation")
        answer_file(folder, attestation, None)
        output_record = require_object(document["output"], "output file")
        expected_names = {
            ANSWER_FILE,
            require_string(output_record["path"], "output path"),
            require_string(attestation["path"], "attestation path"),
        }
        tolerance_asset = document.get("tolerance_asset")
        if tolerance_asset is not None:
            asset_obj = require_object(tolerance_asset, "tolerance asset")
            expected_names.add(require_string(asset_obj["path"], "tolerance asset path"))
    except (BenchmarkError, CanonicalReferenceError, KeyError, OSError, ValueError) as error:
        log.add(RULE_FORMAT, subject, str(error))
        return
    actual_entries = sorted(folder.iterdir())
    if any(entry.is_symlink() or not entry.is_file() for entry in actual_entries):
        log.add(RULE_FORMAT, subject, "folder contains a symlink or non-regular entry")
    elif {entry.name for entry in actual_entries} != expected_names:
        log.add(RULE_FORMAT, subject, "folder file set differs from files in answer.json")


def _check_folder_and_document(
    subject: str,
    folder_name: str,
    document: JsonObject,
    identity: JsonObject,
    log: FindingLog,
) -> None:
    expected_folder = answer_folder(identity).name
    if folder_name != expected_folder:
        log.add(
            RULE_FOLDER_DIGEST,
            subject,
            f"folder name {folder_name!r} differs from recomputed identity digest "
            f"{expected_folder!r}",
        )
    stored_source = identity.get("reference_source")
    if document.get("reference_source") != stored_source:
        log.add(
            RULE_IDENTITY,
            subject,
            f"top-level reference_source ({_format_source(document.get('reference_source'))}) "
            f"differs from identity.reference_source ({_format_source(stored_source)})",
        )
    _check_cross_check(subject, document, identity, log)


def _audit_answer_folder(
    live: _LiveContext, folder: Path
) -> tuple[list[StoredAnswerFinding], tuple[str, str] | None]:
    subject = folder.relative_to(live.root).as_posix()
    answer_path = folder / ANSWER_FILE
    if answer_path.is_symlink() or not answer_path.is_file():
        return [StoredAnswerFinding(RULE_FORMAT, subject, f"missing regular {ANSWER_FILE}")], None
    try:
        document = load_json(answer_path, "reference answer", canonical=True)
        if document.get("schema") != ANSWER_SCHEMA:
            return [
                StoredAnswerFinding(
                    RULE_FORMAT,
                    subject,
                    f"answer schema {document.get('schema')!r} differs from {ANSWER_SCHEMA!r}",
                )
            ], None
        identity = require_object(document.get("identity"), "answer identity")
    except (BenchmarkError, OSError, ValueError) as error:
        return [StoredAnswerFinding(RULE_FORMAT, subject, str(error))], None
    log = FindingLog()
    _check_folder_and_document(subject, folder.name, document, identity, log)
    validated = _validate_identity(subject, document, identity, live, log)
    if validated is not None:
        _validate_answer_files(subject, folder, document, validated, log)
    valid_key = (
        (validated.network.network_id, validated.numeric_mode)
        if not log.items and validated is not None and validated.network is not None
        else None
    )
    return log.items, valid_key


def _audit_committed_answers(live: _LiveContext, log: FindingLog) -> dict[tuple[str, str], str]:
    linked = symlink_ancestor_or_path(live.root, COMMITTED_ANSWER_DIRECTORY)
    if linked is not None:
        log.add(
            RULE_DIRECTORY,
            linked.as_posix(),
            "committed reference-answers path traverses a symlink",
        )
        return {}
    answers_dir = live.root / COMMITTED_ANSWER_DIRECTORY
    if answers_dir.exists() and not answers_dir.is_dir():
        log.add(
            RULE_DIRECTORY,
            COMMITTED_ANSWER_DIRECTORY.as_posix(),
            "committed reference-answers path is not a regular directory",
        )
        return {}
    if not answers_dir.is_dir():
        return {}
    valid_examples: dict[tuple[str, str], str] = {}
    for entry in sorted(answers_dir.iterdir()):
        relative = entry.relative_to(live.root).as_posix()
        if entry.is_symlink() or not entry.is_dir():
            log.add(RULE_DIRECTORY, relative, "expected a regular answer directory")
            continue
        folder_findings, valid_key = _audit_answer_folder(live, entry)
        log.items.extend(folder_findings)
        if valid_key is None:
            continue
        previous = valid_examples.get(valid_key)
        if previous is not None:
            network_id, numeric_mode = valid_key
            log.add(
                RULE_DUPLICATE,
                relative,
                f"duplicate live {DISTINCT_EXAMPLE_COUNT}-example answer for network "
                f"{network_id!r} (numeric_mode={numeric_mode!r}); already stored in {previous!r}",
            )
        else:
            valid_examples[valid_key] = entry.name
    return valid_examples


def audit_committed_reference_answers(root: Path) -> tuple[StoredAnswerFinding, ...]:
    """Audit all committed reference answers and batch-1 run plans under repository ``root``."""
    resolved_root = root.resolve(strict=True)
    log = FindingLog()
    try:
        live_source = reference_source_at(resolved_root)
    except (
        BenchmarkError,
        CanonicalReferenceError,
        ImportError,
        OSError,
        SyntaxError,
        ValueError,
    ) as error:
        return (
            StoredAnswerFinding(
                RULE_IDENTITY,
                _CANONICAL_SOURCE_SUBJECT,
                f"cannot derive live canonical reference source: {error}",
                guidance=_LIVE_SOURCE_GUIDANCE,
            ),
        )
    try:
        live_profile = reference_profile(resolved_root)
    except (BenchmarkError, CanonicalReferenceError, ImportError, OSError, ValueError) as error:
        return (
            StoredAnswerFinding(
                RULE_IDENTITY,
                NUMERICS_DECISION.as_posix(),
                f"cannot derive live canonical reference profile: {error}",
                guidance=_LIVE_PROFILE_GUIDANCE,
            ),
        )
    networks_by_id = load_network_specs(resolved_root, log)
    networks_by_model = {spec.model_key: spec for spec in networks_by_id.values()}
    live = _LiveContext(
        root=resolved_root,
        reference_source=live_source,
        reference_profile=live_profile,
        networks_by_model=networks_by_model,
    )
    valid_examples = _audit_committed_answers(live, log)
    audit_batch1_run_plans(PlanCoverageContext(resolved_root, networks_by_id, valid_examples), log)
    return tuple(log.items)


__all__ = [
    "RULE_IDS",
    "StoredAnswerFinding",
    "audit_committed_reference_answers",
]
