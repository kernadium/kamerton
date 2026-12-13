"""Host custody/role-closure controls, not a synthetic GPU qualification run."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from kamerton_benchmark.runtime.interpreted_runtime import capture_runtime_identity
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from native_graph_qualification_comparison import native_forward_name, select_forward
from native_graph_qualification_transport import (
    OBSERVATION_SCOPE,
    GraphCapture,
    ProducerBinding,
    load_graph_capture,
)
from registered_runtimes.test_interpreted_runtime import runtime_control

EXECUTION: JsonObject = {
    "engine_id": "cpp_hip",
    "backend_id": "rocm_hip",
    "compute_dtype": "bf16",
    "storage_dtype": "bf16",
}
COMMIT = "1" * 40
TREE = "2" * 40


def index(directory: Path) -> JsonObject:
    runs: list[JsonValue] = []
    for ordinal in (1, 2):
        row: JsonObject = {}
        for member in ("activation_cache", "backward", "gradients"):
            payload = ("host-only-transport-control-" + member).encode()
            path = f"run{ordinal}-{member}.tp"
            (directory / path).write_bytes(payload)
            row[member] = {
                "path": path,
                "byte_count": str(len(payload)),
                "sha256": sha256_bytes(payload),
            }
        runs.append(row)
    return {
        "capture_kind": "graph",
        "case_manifest": {},
        "phase_id": "phase01",
        "execution": EXECUTION.copy(),
        "observation_scope": OBSERVATION_SCOPE,
        "producer": {
            "implementation": {"engine_id": "cpp_hip"},
            "source": {"commit": COMMIT, "tree": TREE},
            "build_artifacts": {"files": [{"path": "host-control", "sha256": "3" * 64}]},
        },
        "runs": runs,
    }


def load(directory: Path, document: JsonObject) -> GraphCapture:
    payload = canonical_json_bytes(document)
    (directory / "capture.json").write_bytes(payload)
    return load_graph_capture(
        directory,
        expected_index_sha256=sha256_bytes(payload),
        expected_binding=ProducerBinding(COMMIT, TREE),
        expected_execution=EXECUTION,
    )


def test_should_bind_two_actual_byte_sets_when_custody_is_unchanged(tmp_path: Path) -> None:
    # Given: synthetic bytes labelled solely as a host transport control.
    document = index(tmp_path)
    # When: the transport authenticates independently retained run members.
    actual = load(tmp_path, document)
    # Then: equality describes custody only, never a numerical or GPU PASS.
    assert actual.runs[0] == actual.runs[1]
    assert set(actual.runs[0]) == {"activation_cache", "backward", "gradients"}


@pytest.mark.parametrize(
    "field,value,message",
    [
        pytest.param("capture_kind", "optimizer", "capture kind differs", id="wrong-capture-kind"),
        pytest.param("phase_id", "apply04", "capture phase differs", id="wrong-phase"),
        pytest.param(
            "observation_scope", "timing", "observation scope differs", id="wrong-observation-scope"
        ),
        pytest.param("execution", {}, "capture execution differs", id="missing-execution"),
        pytest.param("runs", [], "two actual own-route runs", id="missing-runs"),
    ],
)
def test_should_refuse_capture_when_required_authority_changes(
    tmp_path: Path,
    field: str,
    value: JsonValue,
    message: str,
) -> None:
    # Given: one identity contradicting the externally selected observation.
    document = index(tmp_path)
    document[field] = value
    # When: the unchanged loader authenticates the contradictory identity.
    with pytest.raises((ValueError, BenchmarkError), match=message) as refusal:
        load(tmp_path, document)
    # Then: authentication refuses the exact contradictory authority rather than repairing it.
    assert refusal.match(message)


@pytest.mark.parametrize(
    "field",
    [
        pytest.param("commit", id="changed-source-commit"),
        pytest.param("tree", id="changed-source-tree"),
    ],
)
def test_should_refuse_capture_when_producer_source_changes(tmp_path: Path, field: str) -> None:
    # Given: a producer claiming another build while all observed bytes agree.
    document = index(tmp_path)
    producer = require_object(document["producer"], "producer")
    require_object(producer["source"], "source")[field] = "0" * 40
    # When: the loader authenticates the changed producer source.
    # Then: byte repeatability cannot rescue foreign source authority.
    with pytest.raises(ValueError, match="source identity"):
        load(tmp_path, document)


@pytest.mark.parametrize(
    "field,value",
    [
        pytest.param("path", "../outside", id="escaping-member-path"),
        pytest.param("byte_count", "01", id="noncanonical-member-byte-count"),
        pytest.param("sha256", "0" * 64, id="wrong-member-digest"),
    ],
)
def test_should_refuse_member_when_path_or_content_identity_changes(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    # Given: a changed member declaration, not a new generated answer.
    document = index(tmp_path)
    run = require_object(require_array(document["runs"], "runs")[0], "run")
    require_object(run["backward"], "member")[field] = value
    # When: the loader authenticates the changed member declaration.
    # Then: neither a different path nor corrected content is adopted.
    with pytest.raises((ValueError, BenchmarkError)):
        load(tmp_path, document)


def test_should_refuse_repeat_when_two_authenticated_runs_differ(tmp_path: Path) -> None:
    # Given: two individually authenticated but unequal outputs.
    document = index(tmp_path)
    run = require_object(require_array(document["runs"], "runs")[1], "run")
    member = require_object(run["gradients"], "member")
    payload = b"different actual run"
    (tmp_path / require_string(member["path"], "member path")).write_bytes(payload)
    member.update(byte_count=str(len(payload)), sha256=sha256_bytes(payload))
    # When: the loader compares the independently authenticated runs.
    # Then: a second digest cannot hide the same-route repeat failure.
    with pytest.raises(ValueError, match="not repeatable"):
        load(tmp_path, document)


@pytest.mark.parametrize(
    "stored,native",
    [
        pytest.param("prediction", "output", id="prediction-output"),
        pytest.param("logits", "output", id="logits-output"),
        pytest.param(
            "final_normalization", "final_normalization.normalized", id="final-normalization"
        ),
        pytest.param(
            "blocks.00000000.normalized",
            "blocks.00000000.normalization.normalized",
            id="block-zero-normalization",
        ),
        pytest.param(
            "blocks.00000001.next_residual_stream",
            "blocks.00000001.residual_stream",
            id="block-one-residual-stream",
        ),
    ],
)
def test_should_preserve_bits_when_declared_forward_store_is_joined(
    stored: str, native: str
) -> None:
    # Given: an original stored BF16 value, not a recomputed or rerounded one.
    payload = bytes.fromhex("803f")
    expected = TensorRecord(name=stored, dtype=TensorDType.BF16, shape=(1,), payload=payload)
    actual = TensorRecord(name=native, dtype=TensorDType.BF16, shape=(1,), payload=payload)
    # When: the mechanical name join selects the existing retained store.
    selected = select_forward((expected,), (actual,), forward_name=native_forward_name)
    # Then: only the external comparison role's name changes.
    assert native_forward_name(stored) == native
    assert selected == (expected,)


def test_should_refuse_forward_when_a_mandatory_role_is_missing() -> None:
    # Given: the canonical persisted role with no actual native store.
    expected = TensorRecord(
        name="prediction", dtype=TensorDType.BF16, shape=(1,), payload=bytes.fromhex("803f")
    )
    # When: the join selects a mandatory role from an empty native observation.
    # Then: empty native observation cannot become a zero-comparison PASS.
    with pytest.raises(ValueError, match="mandatory role"):
        select_forward((expected,), (), forward_name=native_forward_name)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("none", id="unchanged-runtime-tuple"),
        pytest.param("interpreter", id="changed-interpreter-digest"),
        pytest.param("package", id="changed-package-version"),
        pytest.param("tree", id="changed-source-tree"),
    ],
)
def test_should_bind_interpreted_capture_when_external_runtime_tuple_matches(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: synthetic graph bytes and package facts, with real interpreter/lock custody.
    document = index(tmp_path)
    producer, packages = runtime_control(tmp_path)
    identity = capture_runtime_identity(tmp_path, Path(sys.executable), producer, packages)
    assert identity["source_commit"] is None
    executable = require_object(identity["executable"], "executable")
    digest = require_string(executable["sha256"], "executable digest")
    binding = ProducerBinding(
        None,
        require_string(identity["source_tree"], "actual source tree"),
        digest,
        copy.deepcopy(identity),
    )
    execution = EXECUTION | {"engine_id": "python_triton", "backend_id": "gpu_triton"}
    document.update(producer=producer, execution=execution, runtime_identity=identity)
    if mutation == "interpreter":
        executable["sha256"] = "0" * 64
    elif mutation == "package":
        require_object(require_array(identity["packages"], "packages")[0], "package")["version"] = (
            "2.0"
        )
    elif mutation == "tree":
        identity["source_tree"] = "c" * 40
    payload = canonical_json_bytes(document)
    (tmp_path / "capture.json").write_bytes(payload)
    # When: the same loader authenticates the observed runtime tuple.
    # Then: only the externally bound tuple is accepted; no artifact is invented.
    if mutation != "none":
        with pytest.raises(BenchmarkError, match="tuple changed"):
            load_graph_capture(
                tmp_path,
                expected_index_sha256=sha256_bytes(payload),
                expected_binding=binding,
                expected_execution=execution,
            )
        return
    capture = load_graph_capture(
        tmp_path,
        expected_index_sha256=sha256_bytes(payload),
        expected_binding=binding,
        expected_execution=execution,
    )
    assert capture.runs[0] == capture.runs[1]
    assert (
        require_object(
            require_object(capture.index["producer"], "producer")["build_artifacts"], "build"
        )["files"]
        == []
    )
