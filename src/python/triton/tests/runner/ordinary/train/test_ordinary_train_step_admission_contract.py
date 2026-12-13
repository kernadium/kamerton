"""Host-only initial training authority and explicit scope refusals."""

import hashlib
import json
from pathlib import Path
from typing import cast

import pytest
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_triton.configuration import LossIdentity, NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_publication import ForwardPublication
from kamerton_triton.runner._transaction_identity import source_transaction_identity
from kamerton_triton.runner.training import ordinary_train_step
from kamerton_triton.runner.training._train_admission import admit_train_step
from kamerton_triton.runner.training._train_inputs import (
    TrainingInputs,
    authenticate_training_inputs,
)
from kamerton_triton.runner.training.ordinary_train_step import execute_ordinary_train_step
from tests.runner.ordinary.train.ordinary_train_step_test_support import training_document


def _authenticate(document: dict[str, object], directory: Path) -> TrainingInputs:
    request = parse_request(json.dumps(document).encode())
    publication = ForwardPublication(
        request.output_directory, directory, directory / "outputs/report.json"
    )
    admission = admit_train_step(request, directory, publication)
    return authenticate_training_inputs(request, admission, directory)


def _forbid_native(*_args: object, **_kwargs: object) -> None:
    pytest.fail("invalid host authority reached producer or native execution")


@pytest.mark.parametrize("loss", list(LossIdentity), ids=["mse", "ce"])
@pytest.mark.parametrize(
    "dtype", [NumericDataType.FP32, NumericDataType.BF16], ids=["fp32", "bf16"]
)
@pytest.mark.parametrize("variant", list(OptimizerVariant), ids=["adamw32", "hybrid_q8"])
class WhenInitialTrainingAuthorityIsComplete:
    def should_authenticate_original_source_bits_seed_and_independent_target_compatibility(
        self,
        tmp_path: Path,
        loss: LossIdentity,
        dtype: NumericDataType,
        variant: OptimizerVariant,
    ) -> None:
        # Given: explicit current structural artifacts, not a numerical initialization proof
        document = training_document(tmp_path, loss=loss, dtype=dtype, variant=variant)
        original = _authenticate(document, tmp_path)
        configuration = cast(dict[str, object], document["configuration"])
        optimizer = cast(dict[str, object], configuration["optimizer_configuration"])
        optimizer["learning_rate"] = 0.125

        # When: only the target's compatible non-state setting changes
        changed = _authenticate(document, tmp_path)

        # Then: the original authenticated bytes and explicit seed are not rewritten
        assert changed == original
        assert changed.initialization.parameter_seed == "0x000000000000007b"


class WhenTrainingRejectsUnauthenticatedArtifactBytes:
    @pytest.mark.parametrize(
        "role",
        [
            "parameters",
            "input",
            "target",
            "optimizer_state_tensorpack",
            "optimizer_state",
            "neuron_reset_ledger",
            "initialization_record",
            "freeze_selection",
        ],
        ids=[
            "parameters",
            "input",
            "target",
            "state_pack",
            "descriptor",
            "ledger",
            "initialization",
            "freeze",
        ],
    )
    def should_refuse_every_original_digest_before_device_or_producer_access(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        role: str,
    ) -> None:
        # Given: one original input reference carries the wrong complete digest
        document = training_document(tmp_path)
        references = cast(list[dict[str, str]], document["inputs"])
        next(item for item in references if item["name"] == role)["sha256"] = "00" * 32
        monkeypatch.setattr(ordinary_train_step, "producer_facts", _forbid_native)
        monkeypatch.setattr(ordinary_train_step, "execute_native_training", _forbid_native)
        # When: host preflight authenticates all eight artifacts
        report = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: no source observation, native call or output publication occurred
        assert report.status == "io_or_format_error" and report.exit_code == 4
        assert report.outputs == ()
        assert list((tmp_path / "outputs").iterdir()) == [tmp_path / "outputs/report.json"]


class WhenTrainingScopeHasNotBeenActivated:
    def should_reject_an_unregistered_cache_output_without_inventing_a_deferred_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the PROTOCOL-001 train step declares seven outputs, no optional activation cache.
        document = training_document(tmp_path)
        outputs = cast(list[dict[str, str]], document["expected_outputs"])
        outputs.append(dict(outputs[0], name="activation_cache", path="outputs/cache.tpk"))
        monkeypatch.setattr(ordinary_train_step, "producer_facts", _forbid_native)
        monkeypatch.setattr(ordinary_train_step, "execute_native_training", _forbid_native)
        # When: ordinary output role admission checks the closed implemented contract.
        report = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: an unknown output is usage, not a fictitious not-yet-implemented capability.
        assert report.exit_code == 2 and report.outputs == (), report.error
        assert report.error is not None
        assert (
            report.error.message
            == "train-step requires its eight inputs and seven output declarations"
        )
        assert report.error.reached_route is None

    @pytest.mark.parametrize(
        "role",
        ["diagnostic_capture_selection"],
        ids=["diagnostic"],
    )
    def should_explicitly_refuse_optional_authority_before_native_execution(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        role: str,
    ) -> None:
        # Given: an unactivated authority role added to an otherwise complete request
        document = training_document(tmp_path)
        references = cast(list[dict[str, str]], document["inputs"])
        references.append({**references[-1], "name": role})
        monkeypatch.setattr(ordinary_train_step, "producer_facts", _forbid_native)
        # When: closed role admission runs before artifact access
        report = execute_ordinary_train_step(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )
        # Then: the reached route is explicitly unimplemented, never a successful fallback
        assert report.status == "failed" and report.exit_code == 1
        assert report.error is not None and report.error.reason_code == "operation_not_implemented"
        assert report.outputs == ()


class WhenTrainingTransactionIdentityIsPhaseStable:
    def should_ignore_paths_and_request_ids_but_not_original_input_target_bits(
        self, tmp_path: Path
    ) -> None:
        # Given: authenticated content identities for the original input and target
        document = training_document(tmp_path)
        request = parse_request(json.dumps(document).encode())
        source = {item.name: item for item in request.inputs}
        identity = source_transaction_identity(source["input"], source["target"])
        references = cast(list[dict[str, str]], document["inputs"])
        document["request_id"] = "relocated"
        for item in references:
            item["path"] = "relocated/" + item["path"]
        # When: request identity and relocation change independently of payload identity
        relocated = parse_request(json.dumps(document).encode())
        moved = {item.name: item for item in relocated.inputs}
        # Then: relocation is stable while changed original target bytes are not
        assert source_transaction_identity(moved["input"], moved["target"]) == identity
        next(item for item in references if item["name"] == "target")["sha256"] = hashlib.sha256(
            b"different original bytes"
        ).hexdigest()
        changed = {item.name: item for item in parse_request(json.dumps(document).encode()).inputs}
        assert source_transaction_identity(changed["input"], changed["target"]) != identity
