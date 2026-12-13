"""Coverage's ordinary .NET deployment is stamped only by its successful producer."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.route_outputs import dotnet_outputs
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject
from kamerton_benchmark.runtime import build_stamp
from kamerton_benchmark.runtime.dotnet_adapters import dotnet_adapter
from kamerton_build import dotnet_stamp
from kamerton_quality.coverage_core.coverage_gate import CoverageError
from kamerton_quality.coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from kamerton_quality.coverage_execution import coverage_execution

_ROOT = Path(__file__).resolve().parents[4]
_BUILD = {"id": "dotnet_build_release", "expected_exit": 0}
_ENGINES = ("dotnet_educational", "dotnet_optimized")
_SOURCE = "5" * 40


def _stage_runner(root: Path, engine: str, payload: bytes) -> Path:
    family = engine.removeprefix("dotnet_").capitalize()
    project = f"Kamerton.{family}.Runner"
    source = root / "src/dotnet" / project
    source.mkdir(parents=True, exist_ok=True)
    (source / f"{project}.csproj").touch()
    deployment = root / "build/dotnet/bin" / project / "Release/net11.0"
    deployment.mkdir(parents=True, exist_ok=True)
    for name in (f"Kamerton.{family}.dll", f"{project}.deps.json", f"kamerton-engine-{engine}"):
        (deployment / name).write_bytes(payload)
    return deployment / f"Kamerton.{family}.dll"


@pytest.mark.parametrize(
    "finish", ["success", "failed-build", "source-drift"], ids=("built", "failed", "changed-source")
)
def test_should_stamp_fresh_dotnet_deployments_when_coverage_build_authenticates_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish: str
) -> None:
    # Given: Two existing, stamped deployments and the real registered runner locator.
    (tmp_path / "spec").mkdir()
    layout = "spec/dotnet-package-layout.json"
    (tmp_path / layout).write_bytes((_ROOT / layout).read_bytes())
    for name in ("global.json", "Directory.Build.props", "Directory.Packages.props"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    trees = dict.fromkeys(_ENGINES, _SOURCE)
    deployments = [_stage_runner(tmp_path, engine, b"ordinary") for engine in _ENGINES]
    for engine in _ENGINES:
        adapter = dotnet_adapter(engine)
        _argv, outputs, _runtime = dotnet_outputs(
            tmp_path, engine, {"backend_id": adapter.backend_id, "provider_id": adapter.provider_id}
        )
        build_stamp.write_build_stamp(tmp_path, engine, _SOURCE, outputs)
    state = coverage_execution._RunState(
        tmp_path, coverage_execution.default_coverage_paths(tmp_path), {}, True
    )
    state.runtime_attestation = dict(coverage_dotnet_build.RUNTIME_ATTESTATION_FIXTURE)
    monkeypatch.setattr(dotnet_stamp, "_source_tree", lambda _root, engine, *_args: trees[engine])
    monkeypatch.setattr(coverage_execution, "_dotnet_stamp_git", lambda _root: Path("/git"))
    monkeypatch.setattr(coverage_dotnet_build, "consumed_paths", lambda *_args: ())
    monkeypatch.setattr(coverage_dotnet_build, "consumed_identities", lambda *_args: ())
    monkeypatch.setattr(coverage_dotnet_build, "restore_snapshot", lambda *_args: ())
    monkeypatch.setattr(coverage_dotnet_build, "build_receipt_document", lambda *_args: {})
    monkeypatch.setattr(coverage_dotnet_build, "write_build_receipt", lambda *_args: None)
    monkeypatch.setattr(coverage_dotnet, "verify_coverlet_toolchain", lambda *_args: None)
    monkeypatch.setattr(
        coverage_execution, "coverage_input", lambda *_args, **_kw: ("", {}, (), ())
    )

    # When: The existing coverage lifecycle prepares and completes the Release build.
    coverage_execution._before_command(state, _BUILD, final=False)
    assert all(not list(path.parent.iterdir()) for path in deployments)
    assert all(not build_stamp.stamp_path(tmp_path, engine).exists() for engine in _ENGINES)
    for engine in _ENGINES:
        _stage_runner(tmp_path, engine, b"coverage build, not instrumentation")
    if finish == "failed-build":
        with pytest.raises(CoverageError, match="dotnet_build_release exited 1"):
            coverage_execution._after_command(state, _BUILD, 1, final=False)
    elif finish == "source-drift":
        trees[_ENGINES[-1]] = "a" * 40
        with pytest.raises(BenchmarkError, match="source changed during coverage build"):
            coverage_execution._after_command(state, _BUILD, 0, final=False)
    else:
        coverage_execution._after_command(state, _BUILD, 0, final=False)

    # Then: Only this successful build's bytes are accepted; later mutation is never restamped.
    for engine, deployment in zip(_ENGINES, deployments, strict=True):
        if finish != "success":
            assert not build_stamp.stamp_path(tmp_path, engine).exists()
            continue
        adapter = dotnet_adapter(engine)
        execution: JsonObject = {
            "backend_id": adapter.backend_id,
            "provider_id": adapter.provider_id,
        }
        _argv, outputs, _runtime = dotnet_outputs(tmp_path, engine, execution)
        build_stamp.require_current_stamp(tmp_path, engine, _SOURCE, outputs)
        deployment.write_bytes(b"later change")
        _argv, changed, _runtime = dotnet_outputs(tmp_path, engine, execution)
        with pytest.raises(BenchmarkError, match="outputs changed since they were stamped"):
            build_stamp.require_current_stamp(tmp_path, engine, _SOURCE, changed)
