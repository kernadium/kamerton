"""Canonical host bytes exercise the cpp_kokkos join, never supply GPU/optimizer PASS."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
)
from native_graph_qualification_transport import (
    ProducerBinding,
    retain_file,
)

from native_qualification.cpp_kokkos_optimizer_qualification import (
    OptimizerCapture,
    compare_optimizer_capture,
    load_kokkos_optimizer_capture,
)
from native_qualification.cpp_kokkos_optimizer_test_support import (
    host_index,
    host_members,
    host_selection,
    load_host_index,
)
from native_qualification.cpp_kokkos_qualification_process import authenticate_kokkos_route
from native_qualification.test_cpp_hip_qualification_process import COMMIT, KOKKOS_EXECUTION, TREE


@pytest.mark.parametrize(
    "member",
    [
        pytest.param("parameters", id="parameters"),
        pytest.param("descriptor", id="descriptor"),
        pytest.param("state", id="state"),
        pytest.param("ledger", id="ledger"),
    ],
)
def test_should_refuse_missing_member_when_optimizer_capture_is_incomplete(
    tmp_path: Path, native_graph_fixture_root: Path, member: str
) -> None:
    # Given: authenticated retained controls with one required physical member omitted.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    require_object(require_array(document["runs"], "runs")[0], "run").pop(member)
    # When: the loader authenticates the incomplete observation.
    with pytest.raises(ValueError, match="member closure") as refusal:
        load_host_index(tmp_path, document)
    # Then: it refuses rather than fabricate the missing member.
    assert refusal.match("member closure")


@pytest.mark.parametrize(
    "member",
    [
        pytest.param("parameters", id="parameters"),
        pytest.param("descriptor", id="descriptor"),
        pytest.param("state", id="state"),
        pytest.param("ledger", id="ledger"),
    ],
)
def test_should_refuse_changed_bytes_when_outer_capture_binding_is_unchanged(
    tmp_path: Path, native_graph_fixture_root: Path, member: str
) -> None:
    # Given: one physical file changed after its descriptor was retained.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    path = tmp_path / "run1" / member
    payload = path.read_bytes()
    path.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    # When: the loader checks the original retained descriptor.
    with pytest.raises(ValueError, match="digest differs") as refusal:
        load_host_index(tmp_path, document)
    # Then: unchanged custody fails before the numerical judge runs.
    assert refusal.match("digest differs")


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("registered", False, id="unregistered"),
        pytest.param("engine_id", "cpp_hip", id="borrowed-hip"),
        pytest.param("family_id", "cpp_hip", id="wrong-family"),
        pytest.param("projection_id", "rust", id="borrowed-rust"),
    ],
)
def test_should_refuse_foreign_producer_when_optimizer_stores_are_byte_identical(
    tmp_path: Path, native_graph_fixture_root: Path, field: str, value: JsonValue
) -> None:
    # Given: identical controls with a foreign/unregistered implementation claim.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    producer = require_object(document["producer"], "producer")
    require_object(producer["implementation"], "implementation")[field] = value
    # When: the loader authenticates the producer claim.
    with pytest.raises(ValueError, match=r"producer engine|registration differs") as refusal:
        load_host_index(tmp_path, document)
    # Then: own registration/engine identity is mandatory, not inferred from bytes.
    assert refusal.match(r"producer engine|registration differs")


@pytest.mark.parametrize(
    "field",
    [pytest.param("commit", id="commit"), pytest.param("tree", id="tree")],
)
def test_should_refuse_changed_source_when_optimizer_producer_is_foreign(
    tmp_path: Path, native_graph_fixture_root: Path, field: str
) -> None:
    # Given: a foreign source identity in an otherwise identical host capture.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    source = require_object(require_object(document["producer"], "producer")["source"], "source")
    source[field] = "0" * 40
    # When: the loader authenticates the changed source claim.
    with pytest.raises(ValueError, match="source identity") as refusal:
        load_host_index(tmp_path, document)
    # Then: retained bytes do not upgrade the foreign producer.
    assert refusal.match("source identity")


def test_should_refuse_absent_selected_digest_when_native_build_authority_is_missing(
    tmp_path: Path,
) -> None:
    # Given: no externally selected native executable digest.
    # When: the loader is asked to authenticate an optimizer capture.
    with pytest.raises(ValueError, match="build binding is absent") as refusal:
        load_kokkos_optimizer_capture(
            tmp_path,
            expected_index_sha256="0" * 64,
            expected_binding=ProducerBinding(COMMIT, TREE),
            expected_execution=KOKKOS_EXECUTION,
        )
    # Then: missing build authority refuses before even reading the capture index.
    assert refusal.match("build binding is absent")


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("target_id", "cpu", id="foreign-target"),
        pytest.param("materialization_permission", "allow", id="materialization"),
        pytest.param("backend_id", "rocm_hip", id="foreign-backend"),
        pytest.param("provider_id", "hipblaslt", id="foreign-provider"),
        pytest.param("configuration_id", "foreign", id="foreign-configuration"),
        pytest.param("device_id", "gfx1100", id="foreign-device"),
        pytest.param("execution_mode", "performance", id="foreign-execution-mode"),
        pytest.param("accumulation_dtype", "bf16", id="foreign-accumulation"),
        pytest.param("master_dtype", "bf16", id="foreign-master"),
    ],
)
def test_should_refuse_foreign_admission_when_optimizer_capture_changes_declared_route(
    tmp_path: Path, native_graph_fixture_root: Path, field: str, value: str
) -> None:
    # Given: producer-bound host controls with one inadmissible route selection.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    execution = require_object(document["execution"], "execution")
    execution[field] = value
    reference = retain_file(tmp_path, "capture.json", canonical_json_bytes(document))
    # When: the loader authenticates the changed route selection.
    with pytest.raises(ValueError, match=r"declared route|materialization permission") as refusal:
        load_kokkos_optimizer_capture(
            tmp_path,
            expected_index_sha256=str(reference["sha256"]),
            expected_binding=ProducerBinding(COMMIT, TREE, "3" * 64),
            expected_execution=execution,
        )
    # Then: matching the observed claim alone cannot admit the foreign route.
    assert refusal.match(r"declared route|materialization permission")


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("engine_id", "cpp_hip", id="engine"),
        pytest.param("compute_dtype", "fp64", id="compute-dtype"),
    ],
)
def test_should_refuse_route_when_engine_or_compute_dtype_is_not_declared(
    field: str, value: str
) -> None:
    # Given: the route checker receives an undeclared engine or compute dtype.
    execution = KOKKOS_EXECUTION.copy()
    execution[field] = value
    # When: the shared Kokkos route owner checks the selection directly.
    with pytest.raises(ValueError, match="declared route") as refusal:
        authenticate_kokkos_route(execution)
    # Then: these conditions reject without relying on the earlier producer/index guards.
    assert refusal.match("declared route")


@pytest.mark.parametrize(
    "kind,phase,message",
    [
        pytest.param("graph", "apply01", "capture kind differs", id="graph-kind"),
        pytest.param("optimizer", "phase01", "capture phase differs", id="nonapply-phase"),
    ],
)
def test_should_refuse_capture_when_kind_or_apply_phase_is_foreign(
    tmp_path: Path,
    native_graph_fixture_root: Path,
    kind: str,
    phase: str,
    message: str,
) -> None:
    # Given: complete host custody but an unsupported optimizer comparison kind/phase.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    document.update(capture_kind=kind, phase_id=phase)
    # When: the optimizer loader authenticates the complete index.
    with pytest.raises(ValueError, match=message) as refusal:
        load_host_index(tmp_path, document)
    # Then: neither field may select another comparison path.
    assert refusal.match(message)


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("case_manifest", id="missing-case-manifest"),
        pytest.param("phase_id", id="missing-phase-id"),
        pytest.param("runtime_identity", id="unexpected-runtime-identity"),
    ],
)
@pytest.mark.parametrize(
    "kind", [pytest.param("graph", id="graph"), pytest.param("optimizer", id="optimizer")]
)
def test_should_refuse_index_when_required_selection_field_is_missing(
    tmp_path: Path,
    native_graph_fixture_root: Path,
    field: str,
    kind: str,
) -> None:
    # Given: either capture kind with a required external-selection field missing or unexpected.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    document["capture_kind"] = kind
    if field == "runtime_identity":
        document[field] = {}
    else:
        document.pop(field)
    # When: the shared index loader checks its exact field closure.
    with pytest.raises(ValueError, match="index fields differ") as refusal:
        load_host_index(tmp_path, document)
    # Then: selection authority is mandatory for both capture kinds.
    assert refusal.match("index fields differ")


def test_should_refuse_interpreted_binding_when_optimizer_requires_native_authority(
    tmp_path: Path,
) -> None:
    # Given: a runtime identity, even with an executable digest, is not a native Kokkos build.
    binding = ProducerBinding(COMMIT, TREE, "3" * 64, runtime_identity={})
    # When: native optimizer custody receives the interpreted binding.
    with pytest.raises(ValueError, match="build binding is absent") as refusal:
        load_kokkos_optimizer_capture(
            tmp_path,
            expected_index_sha256="0" * 64,
            expected_binding=binding,
            expected_execution=KOKKOS_EXECUTION,
        )
    # Then: it rejects before consulting any candidate index.
    assert refusal.match("build binding is absent")


@pytest.mark.parametrize(
    "count", [pytest.param(0, id="zero"), pytest.param(1, id="one"), pytest.param(3, id="three")]
)
def test_should_refuse_run_count_when_optimizer_capture_is_not_a_two_run_observation(
    tmp_path: Path,
    native_graph_fixture_root: Path,
    count: int,
) -> None:
    # Given: complete members but not exactly two independent observation descriptors.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    first = require_array(document["runs"], "runs")[0]
    document["runs"] = [first] * count
    # When: shared capture custody checks the run denominator.
    with pytest.raises(ValueError, match="two actual own-route runs") as refusal:
        load_host_index(tmp_path, document)
    # Then: it does not truncate, duplicate or manufacture an observation.
    assert refusal.match("two actual own-route runs")


@pytest.mark.parametrize(
    "files,message",
    [
        pytest.param([], "producer executable identity is absent", id="missing-files"),
        pytest.param(
            [{"sha256": "0" * 64}], "producer executable identity differs", id="foreign-digest"
        ),
        pytest.param(
            [{"sha256": "3" * 64}, {"sha256": "3" * 64}],
            "producer executable identity differs",
            id="multiple-files",
        ),
    ],
)
def test_should_refuse_artifact_binding_when_native_executable_files_do_not_match(
    tmp_path: Path,
    native_graph_fixture_root: Path,
    files: list[JsonValue],
    message: str,
) -> None:
    # Given: a real selected digest but absent, foreign or ambiguous executable artifact claims.
    document = host_index(tmp_path, host_selection(native_graph_fixture_root))
    producer = require_object(document["producer"], "producer")
    require_object(producer["build_artifacts"], "artifacts")["files"] = files
    # When: neutral custody checks the actual artifact claim against the selected digest.
    with pytest.raises(ValueError, match=message) as refusal:
        load_host_index(tmp_path, document)
    # Then: this reaches the executable-file guards, not the earlier missing-selection guard.
    assert refusal.match(message)


@pytest.mark.parametrize(
    "stage", [pytest.param("load", id="capture-load"), pytest.param("compare", id="comparison")]
)
def test_should_refuse_nonrepeat_when_optimizer_observations_are_individually_authenticated(
    tmp_path: Path,
    native_graph_fixture_root: Path,
    stage: str,
) -> None:
    # Given: two authenticated but unequal complete member sets.
    selection = host_selection(native_graph_fixture_root)
    document = host_index(tmp_path, selection)
    runs = require_array(document["runs"], "runs")
    require_object(runs[1], "run")["ledger"] = retain_file(
        tmp_path, "different-ledger", b"different"
    )
    capture = OptimizerCapture(
        document,
        (host_members(selection), host_members(selection) | {"ledger": b"different"}),
        "0" * 64,
    )
    # When: either entry point is asked to bind the two observations.
    with pytest.raises(ValueError, match="not repeatable") as refusal:
        if stage == "load":
            load_host_index(tmp_path, document)
        else:
            compare_optimizer_capture(capture, selection)
    # Then: reporting repeat failure cannot masquerade as an admissible capture.
    assert refusal.match("not repeatable")
