"""Source-declared retained profiles are finite; workload contents are not route selectors."""

import hashlib
import json
import struct
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
from kamerton_canonical.runner.protocol.request_records import parse_request

from kamerton_triton._internal import capability_runtime
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.runner._ordinary_admission import admit_graph_route
from kamerton_triton.runner._registered_routes import REGISTERED_EXECUTION_ROUTES
from kamerton_triton.runner.capabilities.ordinary_capabilities import execute_capabilities
from kamerton_triton.runner.graph.ordinary_forward import execute_ordinary_forward
from kamerton_triton.tensorpack import TensorRecord
from tests.runner.capabilities.capability_test_support import capabilities_request
from tests.runner.ordinary.forward.ordinary_forward_test_support import (
    install_native_boundary,
    put_artifact,
    request_document,
)


class WhenTheDeclaredProfilesAreAdmitted:
    @pytest.mark.parametrize(
        "configuration_id",
        (
            pytest.param("diagnostic_q8_test", id="diagnostic-q8"),
            pytest.param("diagnostic_test", id="diagnostic"),
            pytest.param("graph_forward_test", id="graph"),
            pytest.param("initialization_test", id="initialization"),
            pytest.param("optimizer_state_test", id="optimizer"),
            pytest.param("scen001_adamw32_mse_biasless_fp32", id="scenario"),
        ),
    )
    @pytest.mark.parametrize(
        "dtype",
        (pytest.param("bf16", id="bf16"), pytest.param("fp32", id="fp32")),
    )
    def should_preserve_every_retained_profile_and_both_modes_when_workload_data_changes(
        self, tmp_path: Path, configuration_id: str, dtype: str
    ) -> None:
        # Given: a retained profile with an independent batch and model workload
        document = cast(dict[str, Any], request_document(tmp_path))
        route = replace(
            REGISTERED_EXECUTION_ROUTES[0],
            configuration_id=configuration_id,
            compute_dtype=dtype,
            storage_dtype=dtype,
        )
        document["requested_execution"] = asdict(route)
        document["configuration"]["execution_configuration"] = asdict(route)
        document["configuration"]["workload_configuration"]["batch_size"] = 3
        document["inputs"][1] = put_artifact(
            tmp_path,
            "input",
            (TensorRecord("input", ElementDataType.FP32, (3, 3), struct.pack("<f", 0.25) * 9),),
        )
        request = parse_request(json.dumps(document).encode())

        # When: the real ordinary graph admission resolves the configuration
        configuration = admit_graph_route(request, "forward", loss_required=False)

        # Then: the source-declared profile is admitted without constraining the workload
        assert configuration.require_workload().batch_size == 3
        assert route in REGISTERED_EXECUTION_ROUTES
        assert configuration.execution_configuration.configuration_id == route.configuration_id
        assert configuration.execution_configuration.compute_data_type.value == route.compute_dtype


class WhenAnUnregisteredIdentifierIsRequested:
    @pytest.mark.parametrize("verb", ["forward", "capabilities"], ids=["forward", "capabilities"])
    @pytest.mark.parametrize(
        "field",
        ["configuration_id", "materialization_permission"],
        ids=["unknown-profile", "unknown-permission"],
    )
    def should_report_usage_before_device_work_when_an_identifier_is_unknown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verb: str, field: str
    ) -> None:
        # Given: a request with mutually matching but unregistered execution identifiers
        document = cast(
            dict[str, Any],
            request_document(tmp_path) if verb == "forward" else capabilities_request(tmp_path),
        )
        document["requested_execution"][field] = "not_registered"
        if verb == "forward":
            document["configuration"]["execution_configuration"][field] = "not_registered"
        calls = install_native_boundary(monkeypatch)

        def forbidden_device_selection() -> None:
            raise AssertionError("unregistered identifiers must not select a capability device")

        monkeypatch.setattr(
            capability_runtime, "select_route_device_anchor", forbidden_device_selection
        )
        payload = json.dumps(document).encode()

        # When: ordinary admission receives the request through its report-first boundary
        report = (
            execute_ordinary_forward(payload, tmp_path, tmp_path / "outputs/report.json")
            if verb == "forward"
            else execute_capabilities(
                payload,
                tmp_path,
                tmp_path / "outputs/report.json",
                request_file_name="request.json",
            )
        )

        # Then: the exact unknown-identifier error publishes no success artifact or device result
        wire = json.loads((tmp_path / "outputs/report.json").read_bytes())
        assert (report.status, report.exit_code) == ("usage_or_configuration_error", 2)
        assert wire["error"]["message"] == f"execution {field} is not registered by python_triton"
        assert report.request_sha256 == hashlib.sha256(rfc8785.dumps(document)).hexdigest()
        assert report.outputs == () and calls == []
