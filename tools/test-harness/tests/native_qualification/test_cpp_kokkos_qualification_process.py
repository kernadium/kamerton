"""Host-only Kokkos capture/admission controls, never physical GPU evidence."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from native_graph_qualification_transport import CaseCaptureSelection, ProducerBinding

from native_qualification.cpp_kokkos_qualification_process import (
    authenticate_kokkos_route,
    capture_case1b,
    invoke_ordinary,
)
from native_qualification.test_cpp_hip_qualification_process import (
    COMMIT,
    KOKKOS_EXECUTION,
    TREE,
    process,
)


@pytest.mark.parametrize(
    "compute_dtype", [pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16")]
)
def test_should_refuse_undeclared_fields_and_unknown_ids_when_kokkos_profiles_are_admitted(
    compute_dtype: str,
) -> None:
    # Given: the two existing numeric profiles, without a repeatability selector.
    execution = KOKKOS_EXECUTION | {
        "configuration_id": f"cpp_kokkos_rocm_gfx1151_{compute_dtype}",
        "compute_dtype": compute_dtype,
        "storage_dtype": compute_dtype,
    }
    # When: actual capture admission reads the complete profile.
    # Then: actual capture admission accepts each complete eleven-field route.
    authenticate_kokkos_route(execution)
    for field in execution:
        missing = dict(execution)
        del missing[field]
        with pytest.raises(ValueError, match="declared route"):
            authenticate_kokkos_route(missing)
    for field in ("execution_mode", "repeatability"):
        with pytest.raises(ValueError, match="declared route"):
            authenticate_kokkos_route(execution | {field: "repeatable"})
    # An unknown suffixed configuration ID is refused.
    with pytest.raises(ValueError, match="declared route"):
        authenticate_kokkos_route(
            execution | {"configuration_id": f"cpp_kokkos_rocm_gfx1151_{compute_dtype}_unknown"}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("registered", False, id="unregistered"),
        pytest.param("engine_id", "cpp_hip", id="wrong-engine"),
        pytest.param("family_id", "cpp_hip", id="wrong-family"),
        pytest.param("projection_id", "rust", id="wrong-language"),
    ],
)
def test_should_reject_producer_when_registration_or_implementation_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: JsonValue
) -> None:
    # Given: a successful synthetic process with one contradictory producer field.
    implementation: JsonObject = {
        "engine_id": "cpp_kokkos",
        "family_id": "cpp_kokkos",
        "projection_id": "cpp",
        "registered": True,
    }
    implementation[field] = value
    report: JsonObject = {
        "provenance": {
            "snapshots": [
                {
                    "producer_identity": {
                        "implementation": implementation,
                        "source": {"commit": COMMIT, "tree": TREE},
                        "build_artifacts": {"files": [{"sha256": "3" * 64}]},
                    }
                }
            ]
        }
    }
    monkeypatch.setattr(
        "native_graph_qualification_transport.run_direct_child", lambda *_: process()
    )
    monkeypatch.setattr(
        "native_qualification.cpp_kokkos_qualification_process.authenticate_report",
        lambda *_: report,
    )
    # When: the adapter authenticates the successful child with a contradictory producer.
    with pytest.raises(ValueError, match=r"producer engine|registration differs"):
        invoke_ordinary(
            tmp_path,
            Path("/host-control/kamerton-engine-cpp_kokkos"),
            {"verb": "forward"},
            ProducerBinding(COMMIT, TREE, "3" * 64),
        )
    # Then: registration refusal retains the process record but publishes no capture.
    assert (tmp_path / "process.json").is_file()
    assert not (tmp_path / "capture.json").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("backend_id", "rocm_hip", id="wrong-backend"),
        pytest.param("provider_id", "hipblaslt", id="foreign-provider"),
        pytest.param("configuration_id", "cpp_hip_rocm_gfx1151_bf16", id="foreign-config"),
        pytest.param("execution_mode", "unknown_mode_a", id="undeclared-selector"),
        pytest.param("compute_dtype", "fp32", id="optional-fp32-not-bf16"),
    ],
)
def test_should_refuse_capture_when_declared_bf16_route_changes(
    tmp_path: Path, field: str, value: str
) -> None:
    # Given: one altered route field and no physical process authority.
    selection = CaseCaptureSelection(tmp_path, tmp_path, {}, KOKKOS_EXECUTION | {field: value})
    # When: capture selection checks the changed route against its declared BF16 authority.
    with pytest.raises(ValueError, match=r"declared route|case1b must use BF16"):
        capture_case1b(
            tmp_path,
            executable=tmp_path / "kamerton-engine-cpp_kokkos",
            selection=selection,
            expected_binding=ProducerBinding(COMMIT, TREE, "3" * 64),
        )
    # Then: route refusal precedes source loading and child launch, leaving no artifacts.
    assert not any(tmp_path.iterdir())
