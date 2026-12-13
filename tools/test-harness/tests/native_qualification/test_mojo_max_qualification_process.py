"""Host-only regression for the ordinary Mojo capture publication boundary."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject
from kamerton_canonical.runner.current_answers.placement import answer_directory
from native_graph_qualification_comparison import selected_case1b_manifest
from native_graph_qualification_transport import ProducerBinding

from native_qualification.mojo_max_qualification_process import (
    MojoCase1bSelection,
    _authenticate_producer,
    invoke_phase,
    prepare_phase,
    retain_registered_capture,
)


def _selection(tmp_path: Path) -> MojoCase1bSelection:
    root = Path(__file__).resolve().parents[4]
    execution: JsonObject = {
        "accumulation_dtype": "fp32",
        "backend_id": "gpu_max",
        "compute_dtype": "bf16",
        "configuration_id": "mojo_gpu_max_bf16",
        "device_id": "hip_gpu0",
        "engine_id": "mojo",
        "master_dtype": "fp32",
        "materialization_permission": "forbid",
        "provider_id": "project_owned_max",
        "storage_dtype": "bf16",
        "target_id": "gpu",
    }
    return MojoCase1bSelection(
        source_root=root,
        fixture_root=answer_directory(root, "docs/evidence/goldens/v1"),
        manifest=selected_case1b_manifest(
            answer_directory(root, "docs/evidence/goldens/v1"), source_root=root
        ),
        execution=execution,
        # Fixture-only unused build fields: preparation never invokes a process
        # or emits a producer, source receipt or mathematical judgment.
        executable=tmp_path / "unused-executable",
        binding=ProducerBinding(commit="unused", tree="unused"),
    )


def test_should_create_a_publication_root_when_mojo_forward_capture_is_prepared(
    tmp_path: Path, native_graph_fixture_root: Path
) -> None:
    # Given: the existing authenticated BF16 case1b sources and a fresh host directory.
    selection = dataclasses.replace(_selection(tmp_path), fixture_root=native_graph_fixture_root)

    # When: the backend-owned host adapter prepares the ordinary forward phase.
    request = prepare_phase(tmp_path, selection, 1, "forward")

    # Then: publication has its required real directory before native dispatch.
    output_root = tmp_path / "run1/forward" / str(request["output_directory"])
    assert output_root.is_dir()
    assert not output_root.is_symlink()


@pytest.mark.parametrize(
    "commit",
    (pytest.param(None, id="no-public-locator"), pytest.param("a" * 40, id="public-locator")),
)
@pytest.mark.parametrize(
    "registered",
    (
        pytest.param(False, id="development-producer"),
        pytest.param(True, id="registered-producer"),
    ),
)
def test_should_authenticate_selected_registration_when_producer_binding_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registered: bool, commit: str | None
) -> None:
    # Given: synthetic schema-only fields and an externally selected registration.
    binding = ProducerBinding(commit=commit, tree="b" * 40, executable_sha256="c" * 64)
    selection = dataclasses.replace(_selection(tmp_path), binding=binding, registered=registered)
    producer: JsonObject = {
        "source": {"commit": binding.commit, "tree": binding.tree},
        "build_artifacts": {"files": [{"sha256": binding.executable_sha256}]},
        "implementation": {
            "engine_id": "mojo" if registered else None,
            "family_id": "mojo",
            "projection_id": "mojo",
            "registered": registered,
        },
    }
    monkeypatch.setattr(
        "native_qualification.mojo_max_qualification_process.report_producer", lambda _: producer
    )
    # When: only the host authentication seam is exercised, never a real capture.
    authenticated_producer = _authenticate_producer({}, selection)
    # Then: changing the selected registration cannot relabel those same schema bytes.
    assert authenticated_producer == producer
    different = dataclasses.replace(selection, registered=not registered)
    with pytest.raises(ValueError, match="externally selected registration"):
        _authenticate_producer({}, different)
    source = producer["source"]
    assert isinstance(source, dict)
    source["commit"] = "a" * 40 if commit is None else None
    with pytest.raises(ValueError, match="producer build binding differs"):
        _authenticate_producer({}, selection)


@pytest.mark.parametrize(
    "commit",
    (pytest.param(None, id="no-public-locator"), pytest.param("a" * 40, id="public-locator")),
)
def test_should_transport_only_declared_source_claims_when_native_launch_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit: str | None
) -> None:
    # Given: synthetic executable bytes and a nullable externally selected public locator.
    executable = tmp_path / "kamerton-engine-mojo"
    executable.write_bytes(b"host-only descriptor fixture; never executed")
    binding = ProducerBinding(
        commit=commit,
        tree="b" * 40,
        executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
    )
    selection = dataclasses.replace(_selection(tmp_path), executable=executable, binding=binding)
    directory = tmp_path / "run1/forward"
    directory.mkdir(parents=True)
    monkeypatch.setattr(
        "native_qualification.mojo_max_qualification_process.prepare_phase",
        lambda *_args: {"verb": "forward"},
    )
    observed: list[tuple[str, ...]] = []

    def intercept(argv: tuple[str, ...], _cwd: Path, _timeout: int, _limit: int) -> None:
        observed.append(argv)
        raise RuntimeError("host-only launch interception")

    monkeypatch.setattr(
        "native_qualification.mojo_max_qualification_process.run_direct_child", intercept
    )
    # When: the real descriptor check and argv preparation stop before any child is launched.
    with pytest.raises(RuntimeError, match="host-only launch interception"):
        invoke_phase(tmp_path, selection, 1, "forward")
    # Then: the consumed tree is exact and no nullable commit becomes a fabricated string.
    assert len(observed) == 1
    assert f"KAMERTON_SOURCE_TREE={binding.tree}" in observed[0]
    commits = [value for value in observed[0] if value.startswith("KAMERTON_SOURCE_COMMIT=")]
    assert commits == ([] if commit is None else [f"KAMERTON_SOURCE_COMMIT={commit}"])


def test_should_refuse_development_promotion_when_registered_capture_is_requested(
    tmp_path: Path,
) -> None:
    # Given: the existing default development selection, not a registered process.
    selection = _selection(tmp_path)
    # When: registered retention is requested for that development selection.
    with pytest.raises(ValueError, match="development evidence"):
        retain_registered_capture(tmp_path, selection)
    # Then: refusal precedes reading files or creating an accepted capture.
    assert list(tmp_path.iterdir()) == []
