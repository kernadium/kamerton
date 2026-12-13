"""Cache metadata and request-route failures are classified before any native upload."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference

from kamerton_triton._internal import forward_runtime
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.runner._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from kamerton_triton.runner._transaction_identity import payload_inventory_reader
from kamerton_triton.tensorpack import encode, read_tensor_pack
from tests.runner.ordinary.apply.ordinary_apply_test_support import replace_payload
from tests.runner.ordinary.cache.ordinary_cache_test_support import (
    assert_cache_refused,
    cache_consumer_document,
    forbid_cache_device,
    rewrite_cache_report,
)


@pytest.mark.parametrize(
    "verb", ("backward-from-cache", "dump-activations"), ids=("backward", "dump")
)
class WhenCacheMetadataIsPersisted:
    @pytest.mark.parametrize(
        "mutation",
        ("missing", "dtype", "shape", "configuration", "inventory"),
        ids=("missing", "dtype", "shape", "configuration", "inventory"),
    )
    def should_refuse_malformed_metadata_with_authenticated_container_bytes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        verb: str,
        mutation: str,
    ) -> None:
        # Given: the original producer report authenticates a malformed metadata or tensor record.
        request = cache_consumer_document(tmp_path, monkeypatch, verb=verb)
        reference = next(item for item in request["inputs"] if item["name"] == "activation_cache")
        records = list(
            read_tensor_pack(
                (tmp_path / reference["path"]).read_bytes(),
                reference["sha256"],
                FORWARD_RESOURCE_BUDGET,
            ).records
        )
        index = next(
            index
            for index, item in enumerate(records)
            if item.name == "activation_cache.configuration"
        )
        metadata = records[index]
        if mutation == "missing":
            records.pop(index)
        elif mutation == "dtype":
            records[index] = replace(
                metadata, element_data_type=ElementDataType.FP32, shape=(1,), payload=b"\0" * 4
            )
        elif mutation == "shape":
            records[index] = replace(metadata, shape=(1, len(metadata.payload)))
        elif mutation == "configuration":
            records[index] = replace(metadata, shape=(2,), payload=b"{}")
        else:
            records[-1] = replace(records[-1], name="unknown")
        payload = encode(tuple(records), FORWARD_RESOURCE_BUDGET)
        replace_payload(tmp_path, reference, payload)
        report = json.loads((tmp_path / "outputs/report.json").read_bytes())
        output = next(item for item in report["outputs"] if item["name"] == "activation_cache")
        output.update(byte_count=reference["byte_count"], sha256=reference["sha256"])
        report["provenance"]["snapshots"][0]["payload_inventory_identity"] = (
            payload_inventory_reader.read(RequestArtifactReference(**reference), payload)
        )
        rewrite_cache_report(tmp_path, request, report)
        monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
        # When: the native record schema is inspected after container authentication.
        # Then: malformed persisted cache bytes produce only an exit-four report.
        assert_cache_refused(tmp_path, request, 4)


class WhenCacheRequestRoutesAreClosed:
    @pytest.mark.parametrize(
        ("mutation", "exit_code"),
        [
            pytest.param("workload", 2, id="nonnull-workload"),
            pytest.param("roles", 2, id="extra-role"),
            pytest.param("execution", 2, id="request-config-execution"),
            pytest.param("resolved", 1, id="unimplemented-resolved-route"),
            pytest.param("embedded", 2, id="embedded-execution"),
        ],
    )
    def should_refuse_incompatible_dump_requests(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
        exit_code: int,
    ) -> None:
        # Given: a dump request violating one closed workload, role or execution identity.
        request = cache_consumer_document(tmp_path, monkeypatch, verb="dump-activations")
        if mutation == "workload":
            request["configuration"]["workload_configuration"] = {
                "batch_size": "2",
                "loss_identity": "mean_squared_error",
            }
        elif mutation == "roles":
            request["inputs"].append(dict(request["inputs"][0], name="parameters"))
        elif mutation == "execution":
            request["requested_execution"]["device_id"] = "different"
        elif mutation == "resolved":
            request["requested_execution"]["engine_id"] = "other"
            request["configuration"]["execution_configuration"]["engine_id"] = "other"
        else:
            # Keep the differing profile registered so this reaches the embedded-cache join.
            request["configuration"]["execution_configuration"]["configuration_id"] = (
                "initialization_test"
            )
            request["requested_execution"]["configuration_id"] = "initialization_test"
            report = json.loads((tmp_path / "outputs/report.json").read_bytes())
            for name in ("requested_execution", "resolved_execution"):
                report[name]["configuration_id"] = "initialization_test"
                report["provenance"]["snapshots"][0]["execution_identities"][name][
                    "configuration_id"
                ] = "initialization_test"
            rewrite_cache_report(tmp_path, request, report)
        monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
        # When: request and embedded producer configuration are independently joined.
        # Then: invalid or unimplemented routes never upload or republish cache bytes.
        assert_cache_refused(tmp_path, request, exit_code)

    def should_keep_diagnostic_capture_explicitly_unimplemented(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a cache backward request additionally asks for the held diagnostic route.
        request = cache_consumer_document(tmp_path, monkeypatch)
        request["inputs"].append(dict(request["inputs"][0], name="diagnostic_capture_selection"))
        monkeypatch.setattr(forward_runtime, "create_device_anchor", forbid_cache_device)
        # When: route admission precedes producer loading.
        # Then: a report-only unimplemented outcome preserves the explicit feature gap.
        assert_cache_refused(tmp_path, request, 1)
