"""Reset-history refusal and complete finite gradient admission happen before native upload."""

import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference

from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._transaction_identity import payload_inventory_reader
from kamerton_triton.runner.training import ordinary_apply_optimizer
from kamerton_triton.runner.training.ordinary_apply_optimizer import (
    execute_ordinary_apply_optimizer,
)
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import (
    apply_document,
    producer_document,
    replace_payload,
    replace_producer,
)


def _forbid(*_args: object, **_kwargs: object) -> object:
    pytest.fail("invalid input reached native apply")


class WhenApplyChecksCompleteMaterial:
    @pytest.mark.parametrize(
        "mutation",
        ["nonfinite", "missing", "wrong_name", "wrong_shape"],
        ids=("nonfinite", "missing", "name", "shape"),
    )
    def should_refuse_rehashed_invalid_gradient_inventory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: an authenticated report which references a structurally altered gradient
        document = apply_document(tmp_path, monkeypatch)
        reference = next(item for item in document["inputs"] if item["name"] == "gradient_snapshot")
        records = list(
            read_tensor_pack(
                (tmp_path / reference["path"]).read_bytes(),
                reference["sha256"],
                FORWARD_RESOURCE_BUDGET,
            ).records
        )
        if mutation == "missing":
            records.pop()
        elif mutation == "wrong_name":
            records[0] = replace(records[0], name="wrong")
        elif mutation == "wrong_shape":
            records[0] = replace(records[0], shape=(records[0].element_count,))
        else:
            records[0] = replace(
                records[0], payload=struct.pack("<I", 0x7F800000) * records[0].element_count
            )
        payload = encode(records, FORWARD_RESOURCE_BUDGET)
        replace_payload(tmp_path, reference, payload)
        producer = producer_document(tmp_path, document)
        producer["outputs"] = [
            reference if item["name"] == "gradient_snapshot" else item
            for item in producer["outputs"]
        ]
        producer["provenance"]["snapshots"][0]["payload_inventory_identity"] = (
            payload_inventory_reader.read(RequestArtifactReference(**reference), payload)
        )
        replace_producer(tmp_path, document, producer)
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        # When: the complete FP32 inventory and every word are checked
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: nonfinite is strict exit3; structural mismatch is usage exit2
        assert report.exit_code == (3 if mutation == "nonfinite" else 2), report.error
        assert report.outputs == ()

    @pytest.mark.parametrize(
        "history,event,expected",
        [(False, True, 2), (True, False, 2), (True, True, 4)],
        ids=("extra-event", "missing-event", "malformed-event"),
    )
    def should_refuse_reset_history_without_discarding_it(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        history: bool,
        event: bool,
        expected: int,
    ) -> None:
        # Given: a valid ledger shape and explicitly conditional last-reset artifact
        document = apply_document(tmp_path, monkeypatch)
        references = {item["name"]: item for item in document["inputs"]}
        if history:
            reference = references["neuron_reset_ledger"]
            ledger = json.loads((tmp_path / reference["path"]).read_bytes())
            ledger["neuron_reset_generation_entries"] = [
                {"block_number": "0", "intermediate_index": "0", "neuron_reset_generation": 1}
            ]
            replace_payload(tmp_path, reference, rfc8785.dumps(ledger))
            state = references["optimizer_state"]
            descriptor = json.loads((tmp_path / state["path"]).read_bytes())
            descriptor["neuron_reset_generation_ledger"] = {
                key: reference[key] for key in ("byte_count", "sha256")
            }
            replace_payload(tmp_path, state, rfc8785.dumps(descriptor))
        if event:
            reference = dict(
                references["gradient_snapshot_report"],
                name="last_reset_event",
                path="last_reset.json",
            )
            replace_payload(tmp_path, reference, b"{}")
            document["inputs"].append(reference)
        monkeypatch.setattr(ordinary_apply_optimizer, "execute_apply", _forbid)
        # When: the adapter checks event presence and then its persisted representation.
        report = execute_ordinary_apply_optimizer(
            json.dumps(document).encode(), tmp_path, tmp_path / "applied/report.json"
        )
        # Then: inconsistent presence is invalid; malformed event bytes are exit four.
        assert report.exit_code == expected, report.error
        assert report.outputs == ()
        assert report.error is not None
        assert report.error.reached_route is None
        assert report.error.message == (
            "neuron reset event fields are incomplete or unknown"
            if expected == 4
            else "last_reset_event is required exactly when reset history is nonempty"
        )
