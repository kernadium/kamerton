"""Exact reset-history, overflow and fresh-state refusals before native execution."""

import json
import struct
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785

from kamerton_triton.configuration import LossIdentity, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.training import (
    ordinary_apply_optimizer,
    ordinary_train,
    ordinary_train_step,
)
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import apply_document, replace_payload
from tests.runner.ordinary.forward.ordinary_forward_test_support import request_document
from tests.runner.ordinary.train.ordinary_train_sequence_test_support import sequence_from_step
from tests.runner.ordinary.train.ordinary_train_step_test_support import (
    complete_training_document,
    training_document,
)


def _forbid(*_args: object, **_kwargs: object) -> None:
    pytest.fail("invalid persisted input reached native execution")


def _verb_execution(
    monkeypatch: pytest.MonkeyPatch, verb: str, document: dict[str, Any], tmp_path: Path
) -> tuple[Callable[..., Any], Path]:
    """Forbid every native path and return the ordinary entry point for the verb with its output."""

    monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
    monkeypatch.setattr(ordinary_train_step, "execute_native_training", _forbid)
    monkeypatch.setattr(ordinary_train, "execute_training_sequence", _forbid)
    execute = {
        "apply-optimizer": ordinary_apply_optimizer.execute_ordinary_apply_optimizer,
        "train-step": ordinary_train_step.execute_ordinary_train_step,
        "train": ordinary_train.execute_ordinary_train,
    }[verb]
    return execute, tmp_path / document["output_directory"]


def _rewrite_state(directory: Path, document: dict[str, Any], mutation: str) -> None:
    references = {item["name"]: item for item in document["inputs"]}
    reference = references["optimizer_state_tensorpack"]
    records = list(
        read_tensor_pack(
            (directory / reference["path"]).read_bytes(),
            reference["sha256"],
            FORWARD_RESOURCE_BUDGET,
        ).records
    )
    if mutation == "overflow":
        index = next(
            index
            for index, item in enumerate(records)
            if item.name == "optimizer_state.update_count"
        )
        payload = struct.pack("<Q", (1 << 64) - 1)
    else:
        index = next(
            index
            for index, item in enumerate(records)
            if item.name.endswith(".first_moment.moment_code")
        )
        payload = bytes((128 if mutation == "q8-code" else 255,)) * records[index].element_count
        if mutation == "q8-nonfresh":
            scale_name = records[index].name.removesuffix("moment_code") + "moment_scale"
            scale_index = next(
                index for index, item in enumerate(records) if item.name == scale_name
            )
            records[scale_index] = replace(
                records[scale_index],
                payload=struct.pack("<f", 1.0) * records[scale_index].element_count,
            )
    records[index] = replace(records[index], payload=payload)
    replace_payload(directory, reference, encode(records, FORWARD_RESOURCE_BUDGET))
    descriptor = references["optimizer_state"]
    value = json.loads((directory / descriptor["path"]).read_bytes())
    value["state_tensorpack"] = {key: reference[key] for key in ("byte_count", "sha256")}
    replace_payload(directory, descriptor, rfc8785.dumps(value))


class WhenOrdinaryUpdatesRejectInvalidValues:
    @pytest.mark.parametrize(
        "verb", ("apply-optimizer", "train-step", "train"), ids=("apply", "train-step", "train")
    )
    @pytest.mark.parametrize(
        "mutation",
        ("overflow", "q8-code", "q8-nonfresh"),
        ids=("uint64-overflow", "q8-code128", "canonical-q8-not-fresh"),
    )
    def should_refuse_authenticated_invalid_state_before_native_work(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str, mutation: str
    ) -> None:
        # Given: correctly rehashed state containing an overflowing counter or forbidden fresh code.
        document = (
            apply_document(
                tmp_path,
                monkeypatch,
                variant=OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                width=64 if mutation.startswith("q8-") else None,
            )
            if verb == "apply-optimizer"
            else cast(
                dict[str, Any],
                complete_training_document(
                    tmp_path,
                    request_document(
                        tmp_path,
                        loss=LossIdentity.MEAN_SQUARED_ERROR,
                        width=64 if mutation.startswith("q8-") else None,
                    ),
                    OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                ),
            )
        )
        _rewrite_state(tmp_path, document, mutation)
        if verb == "train":
            document = sequence_from_step(document)
        execute, output = _verb_execution(monkeypatch, verb, document, tmp_path)
        # When: the ordinary boundary validates the persisted state.
        report = execute(json.dumps(document).encode(), tmp_path, output / "report.json")
        # Then: the exact value refusal occurs before any output artifact.
        assert report.exit_code == (4 if mutation == "q8-code" else 2), report.error
        assert report.outputs == ()
        assert report.error is not None
        assert (
            report.error.message
            == {
                "overflow": "optimizer update_count would overflow UINT64",
                "q8-code": "blocks.00000000.down_projection.weight.first_moment.moment_code "
                "zero-scale block must use its canonical zero code",
                "q8-nonfresh": "initial optimizer state differs from its exact native "
                "initial patterns",
            }[mutation]
        )
        assert list(output.iterdir()) == [output / "report.json"]

    @pytest.mark.parametrize(
        "case",
        ((True, True, 4), (True, False, 2), (False, True, 2)),
        ids=("malformed-event", "missing-event", "unrelated-event"),
    )
    @pytest.mark.parametrize("verb", ("train-step", "train"), ids=("train-step", "train"))
    def should_require_authentic_event_exactly_for_nonempty_history(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        case: tuple[bool, bool, int],
        verb: str,
    ) -> None:
        # Given: a ledger/event presence combination with correctly authenticated outer bytes.
        history, event, code = case
        document = cast(dict[str, Any], training_document(tmp_path))
        references = {item["name"]: item for item in document["inputs"]}
        if history:
            ledger = references["neuron_reset_ledger"]
            value = json.loads((tmp_path / ledger["path"]).read_bytes())
            value["neuron_reset_generation_entries"] = [
                {"block_number": "0", "intermediate_index": "0", "neuron_reset_generation": 1}
            ]
            replace_payload(tmp_path, ledger, rfc8785.dumps(value))
            descriptor = references["optimizer_state"]
            value = json.loads((tmp_path / descriptor["path"]).read_bytes())
            value["neuron_reset_generation_ledger"] = {
                key: ledger[key] for key in ("byte_count", "sha256")
            }
            replace_payload(tmp_path, descriptor, rfc8785.dumps(value))
        if event:
            reference = dict(
                references["freeze_selection"], name="last_reset_event", path="reset.json"
            )
            replace_payload(tmp_path, reference, b"{}")
            document["inputs"].append(reference)
        if verb == "train":
            document = sequence_from_step(document)
        monkeypatch.setattr(ordinary_train_step, "execute_native_training", _forbid)
        monkeypatch.setattr(ordinary_train, "execute_training_sequence", _forbid)
        execute = (
            ordinary_train.execute_ordinary_train
            if verb == "train"
            else ordinary_train_step.execute_ordinary_train_step
        )
        output = tmp_path / document["output_directory"]
        # When: state admission checks event/ledger equivalence and the closed event bytes.
        report = execute(json.dumps(document).encode(), tmp_path, output / "report.json")
        # Then: malformed persisted bytes are exit four; incompatible presence is exit two.
        assert report.exit_code == code, report.error
        assert report.outputs == ()
        assert report.error is not None
        if code == 4:
            assert report.error.reached_route is None
            assert report.error.message == "neuron reset event fields are incomplete or unknown"
        else:
            assert (
                report.error.message
                == "last_reset_event is required exactly when reset history is nonempty"
            )
        assert list(output.iterdir()) == [output / "report.json"]

    @pytest.mark.parametrize(
        "verb", ("apply-optimizer", "train-step", "train"), ids=("apply", "train-step", "train")
    )
    @pytest.mark.parametrize(
        "case",
        (
            (
                b'{"frozen_cohort_ordinals":["999999"]}',
                2,
                "freeze cohort ordinal must be less than the cohort count",
            ),
            (
                b'{"frozen_cohort_ordinals":["00"]}',
                2,
                "freeze cohort ordinals must be canonical unsigned-decimal strings",
            ),
            (
                b'{"frozen_cohort_ordinals":[]} ',
                4,
                "freeze selection bytes must be canonical RFC 8785 JSON",
            ),
            (b"\xff", 4, "freeze selection JSON must be strict UTF-8"),
            (b"[]", 2, "freeze_selection must be a JSON object"),
            (b"{}", 2, "freeze_selection fields are incomplete or unknown"),
            (b'{"unknown":[]}', 2, "freeze_selection fields are incomplete or unknown"),
            (
                b'{"frozen_cohort_ordinals":null}',
                2,
                "frozen_cohort_ordinals must be a JSON string array",
            ),
            (
                b'{"frozen_cohort_ordinals":[0]}',
                2,
                "frozen_cohort_ordinals must be a JSON string array",
            ),
            (
                b'{"frozen_cohort_ordinals":[],"frozen_cohort_ordinals":[]}',
                2,
                "duplicate JSON field: frozen_cohort_ordinals",
            ),
            (b"{", 4, "freeze selection payload must be valid JSON"),
        ),
        ids=(
            "out-of-range",
            "malformed-selection",
            "noncanonical-bytes",
            "unreadable-bytes",
            "root",
            "missing",
            "unknown",
            "nonarray",
            "nonstring",
            "duplicate",
            "json",
        ),
    )
    def should_distinguish_selection_values_from_persisted_format_failures(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verb: str,
        case: tuple[bytes, int, str],
    ) -> None:
        # Given: an authenticated selection with one semantic or representation defect.
        payload, code, message = case
        document = (
            apply_document(tmp_path, monkeypatch)
            if verb == "apply-optimizer"
            else cast(dict[str, Any], training_document(tmp_path))
        )
        if verb == "train":
            document = sequence_from_step(document)
        reference = next(item for item in document["inputs"] if item["name"] == "freeze_selection")
        replace_payload(tmp_path, reference, payload)
        execute, output = _verb_execution(monkeypatch, verb, document, tmp_path)
        # When: the designated decoder exposes its typed refusal.
        report = execute(json.dumps(document).encode(), tmp_path, output / "report.json")
        # Then: exact typed class mapping and no artifact publication are observed.
        assert report.exit_code == code, report.error
        assert report.error is not None and report.error.message == message
        assert report.outputs == ()
        assert list(output.iterdir()) == [output / "report.json"]
