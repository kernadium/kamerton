"""Exact ordinary-init roles, lineage, known answers and failure atomicity on host doubles."""

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, cast

import pytest

from kamerton_triton.configuration import NumericDataType, OptimizerVariant
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.ordinary_init import execute_ordinary_init
from kamerton_triton.tensorpack import read_tensor_pack
from tests.random_number_generation.parameter_initialization_test_support import (
    CROSS_LANGUAGE_BITS,
    CROSS_LANGUAGE_GENERATION_ID,
)
from tests.runner.ordinary.init.ordinary_init_test_support import (
    init_document,
    install_init_host_boundary,
)


class WhenOrdinaryInitializationUsesHostStorage:
    @pytest.mark.parametrize(
        "dtype",
        [
            pytest.param(NumericDataType.FP32, id="fp32"),
            pytest.param(NumericDataType.BF16, id="bf16"),
        ],
    )
    @pytest.mark.parametrize(
        "variant",
        [
            pytest.param(None, id="graph-only"),
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid"),
        ],
    )
    def should_publish_exact_initialized_roles_and_acyclic_lineage(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        dtype: NumericDataType,
        variant: OptimizerVariant | None,
    ) -> None:
        # Given: a seed-zero known answer and real engine math behind explicit host storage
        document = init_document(tmp_path, variant=variant, dtype=dtype)
        operations = install_init_host_boundary(monkeypatch)

        # When: init constructs every artifact privately and publishes its report last
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: exact bytes, roles, generation and ledger/descriptor links agree
        assert report.status == "success", report.error
        references = {item.name: item for item in report.outputs}
        payloads = {name: (tmp_path / item.path).read_bytes() for name, item in references.items()}
        assert len(references) == (2 if variant is None else 5)
        for name, reference in references.items():
            assert str(len(payloads[name])) == reference.byte_count
            assert hashlib.sha256(payloads[name]).hexdigest() == reference.sha256
        parameters = read_tensor_pack(
            payloads["initial_parameters"],
            references["initial_parameters"].sha256,
            FORWARD_RESOURCE_BUDGET,
        )
        assert {
            item.name: tuple(value[0] for value in struct.iter_unpack("<I", item.payload))
            for item in parameters.records
        } == CROSS_LANGUAGE_BITS
        lineage = json.loads(payloads["initialization_record"])
        assert lineage["parameter_generation_id"] == CROSS_LANGUAGE_GENERATION_ID
        assert lineage["parameter_seed"] == "0x0000000000000000"
        if variant is None:
            assert lineage["initial_state_tensorpack_or_null"] is None
            assert not operations.requests
        else:
            state = json.loads(payloads["initial_optimizer_state"])
            ledger = json.loads(payloads["initial_neuron_reset_ledger"])
            assert (
                ledger["initialization_event_identity_sha256"]
                == references["initialization_record"].sha256
            )
            assert state["parameter_generation_id"] == CROSS_LANGUAGE_GENERATION_ID
            assert (
                state["state_tensorpack"]["sha256"]
                == references["initial_optimizer_state_tensorpack"].sha256
            )
            assert (
                state["neuron_reset_generation_ledger"]["sha256"]
                == references["initial_neuron_reset_ledger"].sha256
            )
            records = read_tensor_pack(
                payloads["initial_optimizer_state_tensorpack"],
                references["initial_optimizer_state_tensorpack"].sha256,
                FORWARD_RESOURCE_BUDGET,
            )
            assert records.find("optimizer_state.update_count").payload == bytes(8)
            assert operations.requests


class WhenOrdinaryInitializationInputIsInvalid:
    @pytest.mark.parametrize(
        "seed",
        [
            pytest.param(b'{"parameter_seed":"0x0000000000000000"}\n', id="noncanonical"),
            pytest.param(b'{"parameter_seed":"0x0000000000000000","extra":true}', id="unknown"),
            pytest.param(
                b'{"parameter_seed":"0x0000000000000000","parameter_seed":"0x0000000000000001"}',
                id="duplicate",
            ),
            pytest.param(b'{"parameter_seed":"0x10000000000000000"}', id="overflow"),
        ],
    )
    def should_refuse_before_native_allocation(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        seed: bytes,
    ) -> None:
        # Given: an authenticated but malformed seed artifact
        document = init_document(tmp_path, seed_payload=seed)
        operations = install_init_host_boundary(monkeypatch)

        # When: the ordinary initialization decoder authenticates it
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: a format-error report is the sole published output
        assert report.exit_code == 4 and not report.outputs
        assert not operations.requests
        assert {item.name for item in (tmp_path / "outputs").iterdir()} == {"report.json"}

    def should_reject_missing_training_output_before_execution(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a training-init declaration missing its state descriptor
        document = init_document(tmp_path, variant=OptimizerVariant.ADAMW32)
        cast(list[object], document["expected_outputs"]).pop()
        operations = install_init_host_boundary(monkeypatch)

        # When: exact branch admission runs
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: no optimizer allocation and no partial successful artifact exist
        assert report.exit_code == 2 and not report.outputs
        assert not operations.requests


class WhenOrdinaryInitializationPublicationFails:
    @pytest.mark.parametrize(
        "link_number",
        [
            pytest.param(1, id="parameters"),
            pytest.param(2, id="lineage"),
            pytest.param(3, id="state"),
            pytest.param(4, id="ledger"),
            pytest.param(5, id="descriptor"),
            pytest.param(6, id="report"),
        ],
    )
    def should_rollback_every_owned_output_before_failure_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        link_number: int,
    ) -> None:
        # Given: one failing link among the five artifacts and final report
        document = init_document(tmp_path, variant=OptimizerVariant.ADAMW32)
        install_init_host_boundary(monkeypatch)
        original = os.link
        calls = 0

        def fail_link(source: object, destination: object, **kwargs: object) -> None:
            nonlocal calls
            calls += 1
            if calls == link_number:
                raise OSError("injected init publication failure")
            original(cast(str, source), cast(str, destination), **cast(dict[str, Any], kwargs))

        monkeypatch.setattr(os, "link", fail_link)

        # When: publication reaches the injected failing link
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: prior links are rolled back and only the failure report is retained
        assert report.exit_code == 4 and not report.outputs
        assert {item.name for item in (tmp_path / "outputs").iterdir()} == {"report.json"}
