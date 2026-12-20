"""Synthetic deployment controls, not real engine numerical or timing evidence."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import create_measurement_repository, reference
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    descriptor_identity,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_build import BuildRunOptions
from kamerton_benchmark.models import _parse_cells, load_plan
from kamerton_benchmark.repeatability.assessment import MINIMUM_INDEPENDENT_EXECUTIONS
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.runtime.registered_output_staging import (
    StagingSource,
    stage_registered_outputs,
    verify_output_staging,
)
from kamerton_benchmark.storage.store import FileStore

_CHILD_TIMEOUT_SECONDS = LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS


def staged_fixture(
    tmp_path: Path, *, linked: bool = True
) -> tuple[Path, Path, JsonObject, FileStore]:
    """Create a synthetic ordinary executable and its explicit deployment witness."""
    fake = create_measurement_repository(tmp_path, kind="correctness")
    plan = load_json(fake.plan, "plan")
    cell = require_object(require_array(plan["cells"], "cells")[0], "cell")
    declaration = require_object(cell["route_binding"], "route")
    executable = Path(str(require_array(declaration["argv"], "argv")[0]))
    if linked:
        os.link(executable, executable.parent / "cargo-alias")
    evidence = fake.root / "build/dependency-witness.txt"
    evidence.write_bytes(b"SYNTHETIC: fake script has no executable-relative dependencies\n")
    require_array(declaration["runtime_inputs"], "runtime").append(
        reference(fake.root, evidence.relative_to(fake.root).as_posix())
    )
    return fake.root, fake.plan, declaration, FileStore(fake.root / "build/deployment")


@pytest.mark.parametrize(
    "linked", [pytest.param(True, id="multiply-linked"), pytest.param(False, id="single-link")]
)
def test_should_deploy_registered_output_when_link_count_requires_owned_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    linked: bool,
) -> None:
    # Given: exact registered identities, a dependency witness, and a synthetic ordinary route.
    root, plan_path, declaration, deployment = staged_fixture(tmp_path, linked=linked)
    original = Path(str(require_array(declaration["argv"], "argv")[0]))
    original_bytes = original.read_bytes()
    descriptor = os.open(original, os.O_RDONLY)
    try:
        if linked:
            with pytest.raises(BenchmarkError, match="not singly linked"):
                descriptor_identity(descriptor)  # Parent guard remains a red control.
        executable, receipt = stage_registered_outputs(
            root,
            require_array(declaration["build_outputs"], "outputs"),
            original,
            deployment,
            source=StagingSource(
                "dotnet_educational",
                require_object(
                    require_array(declaration["runtime_inputs"], "runtime")[-1], "evidence"
                ),
            ),
        )
    finally:
        os.close(descriptor)
        deployment.close()
    declaration["argv"] = [str(executable)]
    if receipt is not None:
        require_array(declaration["runtime_inputs"], "runtime").append(receipt)
    plan = load_json(plan_path, "plan")
    require_object(require_array(plan["cells"], "cells")[0], "cell")["route_binding"] = declaration
    plan_path.write_bytes(canonical_json_bytes(plan))
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    queue = FileStore(root / "build/benchmark")
    try:
        # When: actual existing supervised init/train and post-run recheck execute this deployment.
        queue.add_job(load_plan(root, plan_path), expected_revision=0, client_request_id="add")
        result = run_queued_job(root, queue)
        bundle = (
            root / "build/benchmark" / str(require_array(result["result_bundles"], "bundles")[0])
        )
        raw = load_json(bundle / "raw.json", "raw")
        binding = require_object(raw["binding"], "binding")
        report = load_json(bundle / "report.json", "report")
        assert binding["argv"] == [str(executable)]
        assert original.read_bytes() == original_bytes and original.stat().st_nlink == (
            2 if linked else 1
        )
        assert executable.stat().st_nlink == 1 and (executable != original) is linked
        assert (receipt is not None) is linked
        if linked:
            assert (
                require_object(report["route_identity"], "identity")["registered_output_staging"]
                == binding["registered_output_staging"]
            )
            for binary in (original, executable):
                binary.unlink()  # Disposable fixture bytes only: replay must not reopen either.
        # Then: hardware-free replay verifies captured joins without consulting absent executables.
        samples = require_array(raw["correctness_samples"], "independent executions")
        assert (
            verify_result_bundle(bundle)["sample_count"]
            == len(samples)
            == MINIMUM_INDEPENDENT_EXECUTIONS
        )
        assert (
            len({require_object(sample, "sample")["request_id"] for sample in samples})
            == MINIMUM_INDEPENDENT_EXECUTIONS
        )
    finally:
        queue.close()


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("stage-byte", id="tampered-stage"),
        pytest.param("source-byte", id="tampered-source"),
        pytest.param("source-identity", id="wrong-original-build-identity"),
        pytest.param("stage-hardlink", id="multiply-linked-stage-refused"),
        pytest.param("absent-dependencies", id="unknown-relative-dependencies-refused"),
    ],
)
def test_should_refuse_changed_deployment_when_registered_identity_is_bound(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: a multiply-linked synthetic registered output, never an execution-guard exemption.
    root, plan_path, declaration, deployment = staged_fixture(tmp_path)
    original = Path(str(require_array(declaration["argv"], "argv")[0]))
    outputs = require_array(declaration["build_outputs"], "outputs")
    if mutation == "source-identity":
        require_object(outputs[0], "output")["sha256"] = "f" * 64
    evidence = (
        None
        if mutation == "absent-dependencies"
        else require_object(require_array(declaration["runtime_inputs"], "runtime")[-1], "evidence")
    )
    # When: copy-time or actual pre-execution authentication sees the planted difference.
    try:
        if mutation in {"source-identity", "absent-dependencies"}:
            with pytest.raises(BenchmarkError, match=r"identity differs|evidence absent"):
                stage_registered_outputs(
                    root,
                    outputs,
                    original,
                    deployment,
                    source=StagingSource("dotnet_educational", evidence),
                )
            return
        executable, receipt = stage_registered_outputs(
            root,
            outputs,
            original,
            deployment,
            source=StagingSource("dotnet_educational", evidence),
        )
        assert receipt is not None
        declaration["argv"] = [str(executable)]
        require_array(declaration["runtime_inputs"], "runtime").append(receipt)
        if mutation == "stage-hardlink":
            os.link(executable, executable.parent / "alias")
        else:
            (executable if mutation == "stage-byte" else original).write_bytes(b"tampered")
        plan = load_json(plan_path, "plan")
        require_object(require_array(plan["cells"], "cells")[0], "cell")["route_binding"] = (
            declaration
        )
        with pytest.raises(
            BenchmarkError, match=r"identity differs|digest differs|not singly linked"
        ):
            measurement_routes.prepare_measurement_route(
                root,
                _parse_cells(
                    plan["cells"],
                    inference=False,
                    parameters=require_object(plan["measurement_parameters"], "parameters"),
                )[0],
                root / "build/check",
                measured=False,
            )
        # Then: both the original build identity and singly-linked deployment matter.
        assert original.stat().st_nlink > 1
    finally:
        deployment.close()


def test_should_build_cold_output_when_ordinary_deployment_is_not_declared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: an unchanged ordinary build binding whose outputs are not yet present.
    root, plan_path, declaration, deployment = staged_fixture(tmp_path, linked=False)
    deployment.close()
    saved = []
    for value in require_array(declaration["build_outputs"], "outputs"):
        path = root / str(require_object(value, "output")["path"])
        saved.append((path, path.read_bytes(), path.stat().st_mode))
        path.unlink()

    def cold_build(
        root: Path,
        engine: str,
        environment: dict[str, str],
        logs: Path,
        *,
        options: BuildRunOptions,
    ) -> list[JsonValue]:
        for path, payload, mode in saved:
            path.write_bytes(payload)
            path.chmod(mode)
        return stub_build(root, engine, environment, logs, options=options)

    monkeypatch.setattr(measurement_routes, "_registered_build", cold_build)
    plan = load_json(plan_path, "plan")
    # When: the actual route path builds before authenticating ordinary original outputs.
    route = measurement_routes.prepare_measurement_route(
        root,
        _parse_cells(
            plan["cells"],
            inference=False,
            parameters=require_object(plan["measurement_parameters"], "parameters"),
        )[0],
        root / "build/cold",
        measured=False,
    )
    try:
        # Then: no staging receipt or relocated argv is required for the unchanged path.
        assert route.binding["registered_output_staging"] == []
        assert list(route.argv) == declaration["argv"]
    finally:
        os.close(route.executable_fd)


def test_should_refuse_fifo_source_when_nonblocking_registered_copy_is_requested(
    tmp_path: Path,
) -> None:
    # Given: a nonregular replacement, with no writer that could unblock a blocking open.
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    script = """
import sys
from pathlib import Path
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.runtime.registered_output_staging import (
    StagingSource, stage_registered_outputs)
from kamerton_benchmark.storage.store import FileStore
root = Path(sys.argv[1])
with_output = [{"path": "fifo", "byte_count": 0, "sha256": "0" * 64}]
store = FileStore(root / "deployment")
try:
    stage_registered_outputs(
        root, with_output, root / "fifo", store, source=StagingSource("dotnet_educational", None)
    )
except BenchmarkError as error:
    print(error)
    assert "not a regular file" in str(error)
else:
    raise AssertionError("nonregular copy source admitted")
finally:
    store.close()
"""
    # When: a bounded actual child calls the owned source opener and regular-file guard.
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        check=False,
        timeout=_CHILD_TIMEOUT_SECONDS,
    )
    # Then: it refuses promptly without waiting for a FIFO writer.
    assert result.returncode == 0 and b"not a regular file" in result.stdout


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("omitted", id="omitted-staged-output"),
        pytest.param("extra", id="extra-staged-output"),
        pytest.param("digest", id="source-stage-digest-mismatch"),
        pytest.param("source", id="foreign-source"),
        pytest.param("argv", id="original-argv-bypasses-deployment"),
    ],
)
def test_should_reject_receipt_splice_when_original_build_outputs_remain_declared(
    tmp_path: Path,
    mutation: str,
) -> None:
    # Given: an authenticated synthetic deployment and its exact original-output binding.
    root, _plan, declaration, deployment = staged_fixture(tmp_path)
    original = Path(str(require_array(declaration["argv"], "argv")[0]))
    evidence = require_object(
        require_array(declaration["runtime_inputs"], "runtime")[-1], "evidence"
    )
    executable, reference_row = stage_registered_outputs(
        root,
        require_array(declaration["build_outputs"], "outputs"),
        original,
        deployment,
        source=StagingSource("dotnet_educational", evidence),
    )
    deployment.close()
    assert reference_row is not None
    receipt_path = root / str(reference_row["path"])
    receipt = load_json(receipt_path, "receipt")
    rows = require_array(receipt["outputs"], "outputs")
    declaration["argv"] = [str(executable)]
    if mutation == "omitted":
        rows.clear()
    elif mutation == "extra":
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == "digest":
        require_object(require_object(rows[0], "row")["staged_output"], "staged")["sha256"] = (
            "f" * 64
        )
    elif mutation == "source":
        receipt["source_commit"] = "f" * 40
    else:
        declaration["argv"] = [str(original)]
    receipt_path.write_bytes(canonical_json_bytes(receipt))
    changed = reference(root, receipt_path.relative_to(root).as_posix())
    changed["role"] = "registered_output_staging"
    require_array(declaration["runtime_inputs"], "runtime").append(changed)
    # When: exact source/output/argv joins inspect the planted receipt, not a live binary.
    declaration["repository_root"] = str(root)
    with pytest.raises(
        BenchmarkError, match=r"no outputs|join differs|source differs|staged executable"
    ):
        verify_output_staging(
            root,
            declaration,
            runtime_identity.source_identity(root, engine_id="dotnet_educational"),
            live=False,
        )
    # Then: a freshly hashed receipt cannot bypass the registered source and output contract.
    assert original.stat().st_nlink > 1
