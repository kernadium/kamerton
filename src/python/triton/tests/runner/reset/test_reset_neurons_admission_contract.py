"""Given/When/Then admission, selection-leaf and lineage outcomes of Triton ``reset-neurons``.

Every row fails before device selection (a spy fails the test if native reset is reached):
closed-envelope and role errors are usage (exit 2); reset_selection grammar and noncanonical bytes
are I/O/format (exit 4) while its closed structure, order and bounds are usage (exit 2); later
state answers operation_not_implemented for reset-neurons.later_state (exit 1).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, Never, cast

import pytest
import rfc8785

from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner.reset import reset_neurons
from kamerton_triton.runner.reset.reset_neurons import execute_reset_neurons
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.train.ordinary_train_step_test_support import put_payload
from tests.runner.reset.reset_neurons_test_support import encoded, put_selection, reset_document

type _Document = dict[str, object]
type _References = dict[str, dict[str, str]]

_LEDGER_ENTRY: Final = {
    "block_number": "0",
    "intermediate_index": "1",
    "neuron_reset_generation": 1,
}


def _references(document: _Document) -> _References:
    return {item["name"]: item for item in cast(list[dict[str, str]], document["inputs"])}


def _answer(
    directory: Path, document: _Document, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, int, str | None]:
    def unreachable(*_arguments: object) -> Never:
        pytest.fail("a refused reset reached native device work")

    monkeypatch.setattr(reset_neurons, "execute_native_reset", unreachable)
    report = execute_reset_neurons(encoded(document), directory, directory / "outputs/report.json")
    assert report.outputs == ()
    route = None if report.error is None else report.error.reached_route
    return report.status, report.exit_code, route


def _rewrite_json(
    directory: Path, references: _References, role: str, updates: dict[str, object]
) -> None:
    document = json.loads((directory / references[role]["path"]).read_bytes())
    document.update(updates)
    references[role].update(put_payload(directory, role, rfc8785.dumps(cast(Any, document))))


def _rebind_descriptor(directory: Path, references: _References) -> None:
    _rewrite_json(
        directory,
        references,
        "optimizer_state",
        {
            role: {key: references[source][key] for key in ("byte_count", "sha256")}
            for role, source in (
                ("neuron_reset_generation_ledger", "neuron_reset_ledger"),
                ("state_tensorpack", "optimizer_state_tensorpack"),
            )
        },
    )


def _later_update(directory: Path, references: _References) -> None:
    reference = references["optimizer_state_tensorpack"]
    records = list(
        read_tensor_pack(
            (directory / reference["path"]).read_bytes(),
            reference["sha256"],
            FORWARD_RESOURCE_BUDGET,
        ).records
    )
    index = next(
        index for index, item in enumerate(records) if item.name == "optimizer_state.update_count"
    )
    records[index] = replace(records[index], payload=struct.pack("<Q", 1))
    reference.update(
        put_payload(
            directory, "optimizer_state_tensorpack", encode(records, FORWARD_RESOURCE_BUDGET)
        )
    )


class WhenTheResetEnvelopeOrRolesAreInvalid:
    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            pytest.param({"contract_id": "kamerton:engine_protocol:2.0"}, 2, id="contract"),
            pytest.param({"configuration": []}, 2, id="configuration_not_object"),
            pytest.param({"request_id": ""}, 2, id="empty_request_identity"),
        ],
    )
    def should_answer_usage_before_any_artifact_is_read(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        change: dict[str, object],
        expected: int,
    ) -> None:
        # Given: a complete reset envelope with one invalid envelope-level value
        document = {**reset_document(tmp_path), **change}

        # When: the route admits it
        status, code, route = _answer(tmp_path, document, monkeypatch)

        # Then: this is caller usage without an unimplemented-route claim
        assert (status, code, route) == ("usage_or_configuration_error", expected, None)

    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("workload_present", id="workload_present"),
            pytest.param("optimizer_absent", id="optimizer_absent"),
            pytest.param("unknown_input_role", id="unknown_input_role"),
            pytest.param("selection_absent", id="selection_absent"),
            pytest.param("event_output_absent", id="event_output_absent"),
            pytest.param("selection_media_type", id="selection_media_type"),
        ],
    )
    def should_answer_usage_when_the_reset_configuration_or_roles_differ(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: a complete reset envelope with one configuration section or role changed
        document = reset_document(tmp_path)
        configuration = cast(_Document, document["configuration"])
        inputs = cast(list[dict[str, str]], document["inputs"])
        if mutation == "workload_present":
            configuration["workload_configuration"] = {"batch_size": 2, "loss_identity": None}
        elif mutation == "optimizer_absent":
            configuration["optimizer_configuration"] = None
        elif mutation == "unknown_input_role":
            inputs.append({**inputs[-1], "name": "input"})
        elif mutation == "selection_absent":
            inputs.pop()
        elif mutation == "event_output_absent":
            cast(list[object], document["expected_outputs"]).pop()
        else:
            inputs[-1]["media_type"] = "text/plain"

        # When: the route admits it
        status, code, route = _answer(tmp_path, document, monkeypatch)

        # Then: caller usage (exit 2) before any state artifact is authenticated
        assert (status, code, route) == ("usage_or_configuration_error", 2, None)


class WhenTheRequestCarriesInvalidOrHeldLaterState:
    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("parameter_state_report", id="parameter_state_report"),
            pytest.param("last_reset_event", id="last_reset_event"),
            pytest.param("later_update", id="later_update_count"),
            pytest.param("nonempty_ledger", id="nonempty_ledger"),
        ],
    )
    def should_distinguish_invalid_later_authority_from_held_reset_history(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: a reset that names or carries state beyond the authenticated initial state
        document = reset_document(tmp_path)
        references = _references(document)
        inputs = cast(list[dict[str, str]], document["inputs"])
        if mutation in ("parameter_state_report", "last_reset_event"):
            payload = rfc8785.dumps({"later": "state"})
            (tmp_path / f"{mutation}.json").write_bytes(payload)
            inputs.append(
                {
                    **inputs[-1],
                    "name": mutation,
                    "path": f"{mutation}.json",
                    "byte_count": str(len(payload)),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        else:
            if mutation == "later_update":
                _later_update(tmp_path, references)
            else:
                _rewrite_json(
                    tmp_path,
                    references,
                    "neuron_reset_ledger",
                    {"neuron_reset_generation_entries": [_LEDGER_ENTRY]},
                )
            _rebind_descriptor(tmp_path, references)

        # When: the route admits and authenticates it
        status, code, route = _answer(tmp_path, document, monkeypatch)

        # Then: malformed reports are format errors; missing authority or event is usage.
        expected = 4 if mutation == "parameter_state_report" else 2
        assert (status, code, route) == (
            "io_or_format_error" if expected == 4 else "usage_or_configuration_error",
            expected,
            None,
        )


class WhenTheInitialLineageIsInconsistent:
    @pytest.mark.parametrize(
        ("role", "updates"),
        [
            pytest.param(
                "neuron_reset_ledger",
                {"initialization_event_identity_sha256": "00" * 32},
                id="ledger_lineage",
            ),
            pytest.param(
                "optimizer_state",
                {"parameter_generation_id": "00" * 32},
                id="descriptor_generation",
            ),
        ],
    )
    def should_answer_usage_before_numerical_work(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        role: str,
        updates: dict[str, object],
    ) -> None:
        # Given: authenticated outer bytes with one inconsistent inner lineage binding
        document = reset_document(tmp_path)
        references = _references(document)
        _rewrite_json(tmp_path, references, role, updates)
        _rebind_descriptor(tmp_path, references)

        # When: the route joins the complete initial state
        status, code, route = _answer(tmp_path, document, monkeypatch)

        # Then: the join failure is usage (exit 2) and nothing numerical ran
        assert (status, code, route) == ("usage_or_configuration_error", 2, None)


# The train-step fixture model has block_count 2 and intermediate_width 5.


class WhenTheResetSelectionLeafIsInvalid:
    @pytest.mark.parametrize(
        ("payload", "expected", "expected_message"),
        [
            pytest.param(b'{"selected_coordinates": []}', 4, None, id="noncanonical_whitespace"),
            pytest.param(b'{"selected_coordinates":[', 4, None, id="invalid_json"),
            pytest.param(
                b'{"selected_coordinates":[],"selected_coordinates":[]}',
                4,
                None,
                id="duplicate_key",
            ),
            pytest.param(b'\xef\xbb\xbf{"selected_coordinates":[]}', 4, None, id="byte_order_mark"),
            pytest.param(b'{"selected_coordinates":[NaN]}', 4, None, id="non_finite_token"),
            pytest.param(b'{"selected_coordinates":[]}', 2, None, id="empty"),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"2"},'
                b'{"block_number":"0","intermediate_index":"1"}]}',
                2,
                "reset coordinates must be ascending and unique",
                id="unsorted",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"1"},'
                b'{"block_number":"0","intermediate_index":"1"}]}',
                2,
                "reset coordinates must be ascending and unique",
                id="duplicate_coordinate",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"2","intermediate_index":"0"}]}',
                2,
                "reset coordinate is outside the authenticated model",
                id="block_outside_model",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"2","intermediate_index":"01"}]}',
                2,
                "reset coordinate is outside the authenticated model",
                id="block_outside_and_index_malformed",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"5"}]}',
                2,
                "reset coordinate is outside the authenticated model",
                id="intermediate_outside_model",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"'
                + b"1" * 5000
                + b'","intermediate_index":"0"}]}',
                2,
                "reset coordinate is outside the authenticated model",
                id="block_beyond_integer_conversion",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"0","intermediate_index":"01"}]}',
                2,
                "reset coordinate must be a canonical unsigned decimal string",
                id="noncanonical_decimal",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":0,"intermediate_index":"1"}]}',
                2,
                None,
                id="number_not_string",
            ),
            pytest.param(
                b'{"selected_coordinates":[{"block_number":"0","extra":"1","intermediate_index":"1"}]}',
                2,
                None,
                id="extra_coordinate_field",
            ),
            pytest.param(
                b'{"expected_result":[],"selected_coordinates":[]}', 2, None, id="extra_leaf_field"
            ),
        ],
    )
    def should_answer_the_leaf_failure_class_before_state_authentication(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        payload: bytes,
        expected: int,
        expected_message: str | None,
    ) -> None:
        # Given: an authenticated reset_selection artifact whose bytes break one leaf rule
        document = reset_document(tmp_path)
        inputs = cast(list[dict[str, str]], document["inputs"])
        inputs[-1] = put_selection(tmp_path, payload)

        def unreachable(*_arguments: object) -> Never:
            pytest.fail("a refused reset reached native device work")

        monkeypatch.setattr(reset_neurons, "execute_native_reset", unreachable)

        # When: the route decodes the request-local selection
        report = execute_reset_neurons(
            encoded(document), tmp_path, tmp_path / "outputs/report.json"
        )
        route = None if report.error is None else report.error.reached_route

        # Then: grammar/noncanonical bytes are exit 4, structure/order/bounds are exit 2
        expected_status = "io_or_format_error" if expected == 4 else "usage_or_configuration_error"
        assert report.outputs == ()
        assert (report.status, report.exit_code, route) == (expected_status, expected, None)
        if expected_message is not None:
            assert report.error is not None and report.error.message == expected_message


def _run_process(
    directory: Path, command_verb: str, document: _Document
) -> subprocess.CompletedProcess[bytes]:
    (directory / "request.json").write_bytes(encoded(document))
    hidden = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            command_verb,
            "--request",
            str(directory / "request.json"),
            "--report",
            str(directory / "outputs/report.json"),
        ],
        env={**os.environ, **hidden, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        timeout=120,
        check=False,
    )


class WhenTheProcessEntryCannotSelectTheResetRoute:
    @pytest.mark.parametrize(
        ("command_verb", "request_verb"),
        [
            pytest.param("reset-neurons", "forward", id="request_verb_differs"),
        ],
    )
    def should_answer_usage_without_any_report(
        self, tmp_path: Path, command_verb: str, request_verb: str
    ) -> None:
        # Given: a request whose verb contradicts the command
        document = {**reset_document(tmp_path), "verb": request_verb}

        # When: the process entry parses its shell-free argument vector and envelope
        result = _run_process(tmp_path, command_verb, document)

        # Then: this is caller usage (exit 2), never the registered operation's report
        assert result.returncode == 2 and result.stdout == b""
        assert not (tmp_path / "outputs/report.json").exists()

    def should_refuse_an_occupied_report_and_keep_the_first_bytes(self, tmp_path: Path) -> None:
        # Given: one committed reset outcome report (this CPU host has no route device: exit 1)
        document = reset_document(tmp_path)
        assert _run_process(tmp_path, "reset-neurons", document).returncode == 1
        first = (tmp_path / "outputs/report.json").read_bytes()

        # When: the identical invocation targets the occupied create-once destination
        repeated = _run_process(tmp_path, "reset-neurons", document)

        # Then: the publisher answers I/O (exit 4) and the first report stays byte-identical
        assert repeated.returncode == 4 and repeated.stdout == b""
        assert (tmp_path / "outputs/report.json").read_bytes() == first
