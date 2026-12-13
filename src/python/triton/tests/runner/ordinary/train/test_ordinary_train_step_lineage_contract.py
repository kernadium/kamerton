"""Authenticated-but-incompatible initial-state joins must fail before any native call."""

import json
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785

from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training import ordinary_train_step
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.train.ordinary_train_step_test_support import (
    put_payload,
    training_document,
)


def _replace_json(
    directory: Path, references: dict[str, dict[str, str]], role: str, updates: dict[str, object]
) -> None:
    document = json.loads((directory / references[role]["path"]).read_bytes())
    document.update(updates)
    references[role].update(put_payload(directory, role, rfc8785.dumps(cast(Any, document))))


def _payload_join(reference: dict[str, str]) -> dict[str, str]:
    return {key: reference[key] for key in ("byte_count", "sha256")}


def _mutate(directory: Path, document: dict[str, object], mutation: str) -> tuple[str, int]:
    references = {item["name"]: item for item in cast(list[dict[str, str]], document["inputs"])}
    if mutation in ("model", "initial_parameter", "initial_state", "seed"):
        key = {
            "model": "model_sha256",
            "initial_parameter": "parameter_tensorpack",
            "initial_state": "initial_state_tensorpack_or_null",
            "seed": "parameter_seed",
        }[mutation]
        value: object = "00" * 32 if mutation == "model" else None
        if mutation == "seed":
            value = "0"
        if mutation == "initial_parameter":
            value = {**references["parameters"], "name": "initial_parameters", "sha256": "00" * 32}
        _replace_json(directory, references, "initialization_record", {key: value})
        _replace_json(
            directory,
            references,
            "neuron_reset_ledger",
            {
                "initialization_event_identity_sha256": references["initialization_record"][
                    "sha256"
                ],
            },
        )
    elif mutation == "ledger":
        _replace_json(
            directory,
            references,
            "neuron_reset_ledger",
            {"initialization_event_identity_sha256": "00" * 32},
        )
    elif mutation == "generation":
        _replace_json(
            directory, references, "optimizer_state", {"parameter_generation_id": "00" * 32}
        )
    elif mutation in ("later_update", "noninitial_moment"):
        reference = references["optimizer_state_tensorpack"]
        records = list(
            read_tensor_pack(
                (directory / reference["path"]).read_bytes(),
                reference["sha256"],
                FORWARD_RESOURCE_BUDGET,
            ).records
        )
        name = "optimizer_state.update_count" if mutation == "later_update" else records[0].name
        index = next(index for index, record in enumerate(records) if record.name == name)
        record = records[index]
        payload = (
            struct.pack("<Q", 1)
            if mutation == "later_update"
            else struct.pack("<f", 0.125) * record.element_count
        )
        records[index] = replace(record, payload=payload)
        reference.update(
            put_payload(
                directory, "optimizer_state_tensorpack", encode(records, FORWARD_RESOURCE_BUDGET)
            )
        )
    else:
        configuration = cast(dict[str, object], document["configuration"])
        optimizer = cast(dict[str, object], configuration["optimizer_configuration"])
        optimizer["beta_one"] = 0.5
    _replace_json(
        directory,
        references,
        "optimizer_state",
        {
            "neuron_reset_generation_ledger": _payload_join(references["neuron_reset_ledger"]),
            "state_tensorpack": _payload_join(references["optimizer_state_tensorpack"]),
        },
    )
    if mutation == "seed":
        return "io_or_format_error", 4
    return "usage_or_configuration_error", 2


class WhenTrainingAuthenticatesInitialStateJoins:
    @pytest.mark.parametrize(
        "mutation",
        [
            "model",
            "initial_parameter",
            "initial_state",
            "seed",
            "ledger",
            "generation",
            "later_update",
            "noninitial_moment",
            "incompatible_beta",
        ],
        ids=[
            "model",
            "parameter",
            "initial_state",
            "seed",
            "ledger",
            "generation",
            "later_update",
            "moment",
            "beta",
        ],
    )
    def should_refuse_rehashed_semantic_mismatches_before_numerical_work(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: valid outer artifact hashes, but one incompatible closed inner binding
        document = training_document(tmp_path)
        status, code = _mutate(tmp_path, document, mutation)

        def forbid() -> None:
            pytest.fail("invalid lineage reached source/provider observation")

        monkeypatch.setattr(ordinary_train_step, "producer_facts", forbid)
        # When: independently authenticated outer bytes are joined before numerical work
        report = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: no producer observation or numerical output exists
        assert (report.status, report.exit_code) == (status, code), report.error
        assert report.outputs == ()
