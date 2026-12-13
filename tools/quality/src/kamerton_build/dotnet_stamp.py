"""After a .NET build, record the source it was built from (see kamerton_benchmark build_stamp)."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from kamerton_quality.gate_execution import GateRow


def _source_tree(root: Path, engine_id: str, git_executable: Path | None = None) -> str:
    source = importlib.import_module("kamerton_benchmark.runtime.source_binding")
    git_option = {} if git_executable is None else {"git_executable": git_executable}
    binding = source.capture_source_binding(root, engine_id, **git_option)
    return cast(str, binding["source_tree"])


def _runner_outputs(root: Path, engine_id: str) -> list[dict[str, Any]]:
    outputs_owner = importlib.import_module("kamerton_benchmark.forward_session.route_outputs")
    adapters = importlib.import_module("kamerton_benchmark.runtime.dotnet_adapters")
    adapter = adapters.dotnet_adapter(engine_id)
    _argv, outputs, _runtime = outputs_owner.dotnet_outputs(
        root, engine_id, {"backend_id": adapter.backend_id, "provider_id": adapter.provider_id}
    )
    return cast(list[dict[str, Any]], outputs)


def before_coverage_build(
    root: Path, engines: Sequence[str], git_executable: Path
) -> tuple[dict[str, str], tuple[Path, ...]]:
    """Invalidate previous stamps and snapshot source and the paths to make fresh."""
    stamps = importlib.import_module("kamerton_benchmark.runtime.build_stamp")
    outputs = importlib.import_module("kamerton_benchmark.forward_session.route_outputs")
    for engine_id in engines:
        stamps.remove_build_stamp(root, engine_id)
    return (
        {engine_id: _source_tree(root, engine_id, git_executable) for engine_id in engines},
        tuple(
            path
            for engine_id in engines
            for path in outputs.dotnet_deployment_paths(root, engine_id)
        ),
    )


def after_coverage_build(root: Path, trees: Mapping[str, str], git_executable: Path) -> None:
    """Publish the successfully completed pre-instrumentation build, never carried binaries."""
    stamps = importlib.import_module("kamerton_benchmark.runtime.build_stamp")
    errors: Any = importlib.import_module("kamerton_benchmark.jsonio").BenchmarkError
    outputs = {}
    for engine_id, tree in trees.items():
        if _source_tree(root, engine_id, git_executable) != tree:
            raise errors("BENCH_ENGINE_SOURCE", f"{engine_id} source changed during coverage build")
        outputs[engine_id] = _runner_outputs(root, engine_id)
    for engine_id, tree in trees.items():
        stamps.write_build_stamp(root, engine_id, tree, outputs[engine_id])


def after_row(root: Path, row: GateRow, observed_exit: int) -> None:
    """Keep the stamp in step with the .NET build rows; any other row does nothing.

    A failed build row removes the engine's stamp, since its outputs are no longer what the stamp
    vouched for; the last row of a passing build writes a fresh one.
    """
    component = row.component
    if row.gate != "build" or not component.component_id.startswith("dotnet_"):
        return
    if observed_exit != 0:
        importlib.import_module("kamerton_benchmark.runtime.build_stamp").remove_build_stamp(
            root, component.component_id
        )
    elif row.index == len(component.gates["build"]) - 1:
        record_after_build(root, component.component_id)


def record_after_build(root: Path, engine_id: str) -> None:
    """Stamp the engine's runner with the consumed-input tree, or leave no stamp at all.

    A worktree whose consumed sources are not exactly a Git tree (uncommitted or untracked
    changes) cannot be stamped; its older stamp is removed, so no stale build vouches for it.
    """
    stamps = importlib.import_module("kamerton_benchmark.runtime.build_stamp")
    errors: Any = importlib.import_module("kamerton_benchmark.jsonio").BenchmarkError
    try:
        tree = _source_tree(root, engine_id)
        outputs = _runner_outputs(root, engine_id)
    except errors as error:
        stamps.remove_build_stamp(root, engine_id)
        print(f"no build stamp for {engine_id}: {error}", file=sys.stderr)
        return
    stamps.write_build_stamp(root, engine_id, tree, outputs)
