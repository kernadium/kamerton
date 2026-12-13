"""Positive control and firing mutations for the committed reference-answer checker."""

from __future__ import annotations

import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from kamerton_benchmark.definition import NETWORK_PROFILE_GLOB
from kamerton_benchmark.forward_session.distinct_examples import DISTINCT_EXAMPLE_COUNT
from kamerton_benchmark.forward_session.reference.answer_files import matched_cross_check
from kamerton_benchmark.forward_session.reference.committed_answers import (
    audit_committed_reference_answers,
)
from kamerton_benchmark.forward_session.reference.plan_coverage import (
    RULE_DIRECTORY,
    RULE_DUPLICATE,
    RULE_FOLDER_DIGEST,
    RULE_FORMAT,
    RULE_IDENTITY,
    RULE_IDS,
    RULE_MISSING,
    RULE_PLAN_INVALID,
    FindingLog,
    load_network_specs,
)
from kamerton_benchmark.forward_session.reference.source import (
    CANONICAL_PACKAGE,
    FORWARD_SESSION_PACKAGE,
    reference_source_at,
)
from kamerton_benchmark.forward_session.reference_answer import (
    ANSWER_FILE,
    ANSWER_SCHEMA,
    COMMITTED_ANSWER_DIRECTORY,
    NUMERICS_DECISION,
    OUTPUT_NAME,
    answer_folder,
    reference_profile,
    weights_budget,
)
from kamerton_benchmark.forward_session.reference_examples import network_examples_identity
from kamerton_benchmark.forward_session.settings import MEASUREMENT_SETTINGS_PATH
from kamerton_benchmark.forward_session.workload_profile import load_workload_profile
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, sha256_bytes
from kamerton_benchmark.models import PLAN_SCHEMA
from kamerton_benchmark.preview.preview_routes import PLANS_DIRECTORY
from kamerton_benchmark.training_timing.training_profiles import PROFILE_DIRECTORY
from kamerton_canonical.data_type.bfloat16 import bfloat16_bits_from_float64
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

CONTROL_ID = "REF_ANSWER_CONTROL"
MUTATION_IDS = RULE_IDS

_DECISION_INPUTS = (
    NUMERICS_DECISION,
    Path("spec/decisions/MEAS-001.json"),
    Path("spec/decisions/SCEN-001.json"),
    MEASUREMENT_SETTINGS_PATH,
)
_MINIMUM_BATCH1_PROFILES = 2


@dataclass(frozen=True, slots=True)
class AnswerFixtureOptions:
    """Parameters and optional overrides for writing a synthetic committed reference answer."""

    weights_seed_hex: str
    numeric_mode: str = "bf16"
    cross_checked: bool = True
    identity_overrides: JsonObject | None = None
    document_overrides: JsonObject | None = None
    folder_override: str | None = None
    drop_document_fields: tuple[str, ...] = ()
    output_payload: bytes | None = None


def _bf16_payload() -> bytes:
    words = np.asarray([bfloat16_bits_from_float64(1.0)] * DISTINCT_EXAMPLE_COUNT, dtype="<u2")
    return encode_tensorpack(
        (
            TensorRecord(
                name=OUTPUT_NAME,
                dtype=TensorDType.BF16,
                shape=(DISTINCT_EXAMPLE_COUNT, 1),
                payload=words.tobytes(),
            ),
        )
    )


def _fixture_cross_check(
    identity: JsonObject, fallback_weights: JsonObject, *, cross_checked: bool
) -> JsonObject | None:
    if not cross_checked:
        return None
    candidate = identity.get("weights")
    source = candidate if isinstance(candidate, dict) else {}
    byte_count = source.get("byte_count")
    digest = source.get("sha256")
    if (
        not isinstance(byte_count, int)
        or isinstance(byte_count, bool)
        or not isinstance(digest, str)
    ):
        byte_count = int(str(fallback_weights["byte_count"]))
        digest = str(fallback_weights["sha256"])
    return matched_cross_check(byte_count, digest, 1)


def write_committed_answer_fixture(
    root: Path, profile_relative: Path, options: AnswerFixtureOptions
) -> Path:
    """Write one synthetic committed distinct-example answer folder under root."""
    profile = load_workload_profile(root, profile_relative)
    spec = load_network_specs(root, FindingLog())[profile.network_id]
    weights_digest: JsonObject = {
        "byte_count": weights_budget(
            profile.definition.graph_configuration
        ).maximum_file_byte_count,
        "sha256": options.weights_seed_hex,
    }
    live_source = reference_source_at(root)
    identity = network_examples_identity(
        {
            "model_configuration": spec.model_configuration,
            "numeric_mode": options.numeric_mode,
            "initialization_input": spec.initialization_input,
            "weights": weights_digest,
            "reference_profile": reference_profile(root),
            "reference_source": live_source,
        },
        examples=spec.examples,
    )
    if options.identity_overrides:
        identity.update(options.identity_overrides)
    output_bytes = options.output_payload if options.output_payload is not None else _bf16_payload()
    output_sha = sha256_bytes(output_bytes)
    attestation_bytes = canonical_json_bytes({"status": "attested"})
    attestation_sha = sha256_bytes(attestation_bytes)
    document: JsonObject = {
        "schema": ANSWER_SCHEMA,
        "identity": identity,
        "parameters": weights_digest,
        "output": {
            "path": f"{output_sha}.tpk",
            "byte_count": len(output_bytes),
            "sha256": output_sha,
        },
        "tolerance_asset": None,
        "reference_source": live_source,
        "runtime_attestation": {
            "path": f"{attestation_sha}.json",
            "byte_count": len(attestation_bytes),
            "sha256": attestation_sha,
        },
        "initialization_cross_check": _fixture_cross_check(
            identity, weights_digest, cross_checked=options.cross_checked
        ),
    }
    if options.document_overrides:
        document.update(options.document_overrides)
    for field_name in options.drop_document_fields:
        document.pop(field_name, None)
    folder_name = options.folder_override or answer_folder(identity).name
    folder = root / COMMITTED_ANSWER_DIRECTORY / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{output_sha}.tpk").write_bytes(output_bytes)
    (folder / f"{attestation_sha}.json").write_bytes(attestation_bytes)
    (folder / ANSWER_FILE).write_bytes(canonical_json_bytes(document))
    return folder


def _discover_fixture_inputs(repository_root: Path) -> tuple[Path, tuple[Path, ...]]:
    plans = [
        path.relative_to(repository_root)
        for path in sorted((repository_root / PLANS_DIRECTORY).glob("*.json"))
        if path.is_file()
    ]
    if not plans:
        raise ValueError(f"no committed settings plan found under {PLANS_DIRECTORY}")
    profiles = tuple(
        path.relative_to(repository_root)
        for path in sorted((repository_root / PROFILE_DIRECTORY).glob(NETWORK_PROFILE_GLOB))
        if path.is_file()
        and load_workload_profile(repository_root, path.relative_to(repository_root)).batch_size
        == 1
    )
    if len(profiles) < _MINIMUM_BATCH1_PROFILES:
        raise ValueError(f"expected at least two batch-1 profiles under {PROFILE_DIRECTORY}")
    return plans[0], profiles


def stage_reference_source_fixture(repository_root: Path, fixture_root: Path) -> None:
    """Give a synthetic checkout its own canonical package and producer source evidence."""
    shutil.copytree(
        repository_root / CANONICAL_PACKAGE,
        fixture_root / CANONICAL_PACKAGE,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for path in ("reference/source.py", "reference_answer.py", "reference_examples.py"):
        _copy_fixture_input(repository_root, fixture_root, FORWARD_SESSION_PACKAGE / path)


def _copy_fixture_input(repository_root: Path, fixture_root: Path, relative: Path) -> None:
    target = fixture_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(repository_root / relative, target)


def stage_clean_fixture(
    repository_root: Path,
    fixture_root: Path,
    inputs: tuple[Path, tuple[Path, ...]],
) -> list[Path]:
    """Stage the common positive fixture with explicit plan and network profile inputs."""
    plan_relative, profiles = inputs
    stage_reference_source_fixture(repository_root, fixture_root)
    for relative in (*_DECISION_INPUTS, plan_relative, *profiles):
        _copy_fixture_input(repository_root, fixture_root, relative)
    return [
        write_committed_answer_fixture(
            fixture_root, profile_relative, AnswerFixtureOptions(f"{index:064x}")
        )
        for index, profile_relative in enumerate(profiles, start=1)
    ]


def _apply_mutation(
    root: Path, profiles: tuple[Path, ...], folders: list[Path], mutation_id: str
) -> None:
    if mutation_id == RULE_DIRECTORY:
        (root / COMMITTED_ANSWER_DIRECTORY / "stray.txt").write_text("stray\n", encoding="utf-8")
    elif mutation_id == RULE_DUPLICATE:
        write_committed_answer_fixture(root, profiles[0], AnswerFixtureOptions("a" * 64))
    elif mutation_id == RULE_FOLDER_DIGEST:
        write_committed_answer_fixture(
            root, profiles[0], AnswerFixtureOptions("b" * 64, folder_override="deadbeef" * 4)
        )
    elif mutation_id == RULE_FORMAT:
        corrupted = root / COMMITTED_ANSWER_DIRECTORY / ("c" * 32)
        corrupted.mkdir(parents=True)
        (corrupted / ANSWER_FILE).write_text("{broken", encoding="utf-8")
    elif mutation_id == RULE_IDENTITY:
        write_committed_answer_fixture(
            root, profiles[0], AnswerFixtureOptions("d" * 64, cross_checked=False)
        )
    elif mutation_id == RULE_MISSING:
        shutil.rmtree(folders[1])
    elif mutation_id == RULE_PLAN_INVALID:
        prepared = root / PLANS_DIRECTORY / "prepared.json"
        prepared.write_bytes(
            canonical_json_bytes({"schema": PLAN_SCHEMA, "plan_id": "prepared", "cells": []})
        )


def run_control(repository_root: Path) -> str:
    """Require a known-good committed reference-answer repository fixture to pass cleanly."""
    with tempfile.TemporaryDirectory(prefix="kamerton-ref-answers-control-") as temporary:
        fixture = Path(temporary) / "repository"
        repository_root = repository_root.resolve(strict=True)
        stage_clean_fixture(repository_root, fixture, _discover_fixture_inputs(repository_root))
        findings = audit_committed_reference_answers(fixture)
    if findings:
        raise ValueError(f"reference-answers clean control failed: {findings[0].render()}")
    return CONTROL_ID


def run_mutation(repository_root: Path, mutation_id: str, fixture_root: Path) -> str:
    """Apply one seeded reference-answer defect and require exactly its rule to fire."""
    if mutation_id not in MUTATION_IDS:
        return "NOT_REJECTED"
    root = fixture_root / "repository"
    repository_root = repository_root.resolve(strict=True)
    inputs = _discover_fixture_inputs(repository_root)
    folders = stage_clean_fixture(repository_root, root, inputs)
    _, profiles = inputs
    _apply_mutation(root, profiles, folders, mutation_id)
    observed = {finding.rule_id for finding in audit_committed_reference_answers(root)}
    return mutation_id if observed == {mutation_id} else "NOT_REJECTED"


__all__ = [
    "CONTROL_ID",
    "MUTATION_IDS",
    "AnswerFixtureOptions",
    "run_control",
    "run_mutation",
    "stage_clean_fixture",
    "stage_reference_source_fixture",
    "write_committed_answer_fixture",
]


if __name__ == "__main__":
    print(run_control(Path(sys.argv[1])))
