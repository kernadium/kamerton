"""Exact composed preview engine cut and its ordinary registration followers."""

import json
from pathlib import Path
from typing import cast

from kamerton_quality import gate_registry
from kamerton_quality.coverage_execution import coverage_python_runtime
from kamerton_quality.development.development_runtime import _command
from kamerton_quality.package_layouts.python_comparison_anchors import (
    declared_comparison_anchor_ids,
)

# Seven per JAX route (GPU and CPU): six BF16/FP32 dtype answers plus the target predicate.
_JAX_PREDICATE_COUNT = 14
# Seven per IREE route (HIP and local-task CPU): six BF16/FP32 dtype answers plus the target
# predicate.
_IREE_PREDICATE_COUNT = 14
_IGNORED_RUNTIME_DIRECTORIES = frozenset(
    {"build", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)


def test_should_bind_exact_gate_bytes_when_preview_component_paths_are_loaded() -> None:
    # Given: the actual registry and unchanged source-budget denominator.
    root = Path(__file__).resolve().parents[4]
    registry = root / "spec/quality-gates.json"
    # When: the existing exact-byte gate reader and full component census run.
    components = gate_registry.validate_quality_registry(registry, root)
    engines = gate_registry.load_engine_ids(root / "spec/engines.json")
    anchors = declared_comparison_anchor_ids(root, engines)
    gate_registry.require_complete_component_census(components, engines, comparison_anchors=anchors)
    # Then: selected preview components are source-first interpreted hosts, not build/device claims.
    rows = {row.component_id: row for row in components}
    for engine, package in (("python_jax", "jax"), ("python_iree", "iree")):
        assert rows[engine].path == Path(f"src/python/{package}")
        assert rows[engine].kind == "interpreted" and "build" not in rows[engine].gates
        command = rows[engine].gates["test"][0]
        # The closed SDK child runs it; each launch adds its own scratch folder and outputs.
        assert command[0] == "env" and "-i" not in command
        assert "JAX_PLATFORMS=cpu" in command
        if engine == "python_iree":
            assert all(
                not value.startswith(
                    (
                        "HIP_VISIBLE_DEVICES=",
                        "ROCR_VISIBLE_DEVICES=",
                        "CUDA_VISIBLE_DEVICES=",
                        "GPU_DEVICE_ORDINAL=",
                    )
                )
                for value in command
            )
            assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in command
            assert "not rocm" not in command
        else:
            assert "HIP_VISIBLE_DEVICES=" in command and "not rocm" in command
        pytest_arguments = command[command.index("pytest") + 1 :]
        assert pytest_arguments[:2] == ("-c", f"src/python/{package}/pyproject.toml")
        assert "-rA" in pytest_arguments and not any(
            "--junitxml" in argument for argument in command
        )
        # The prefix restates the SDK child's own values, so the child never overrides it.
        policy = coverage_python_runtime.child_policy(f"{engine}_coverage_child")
        stated = dict(item.split("=", 1) for item in command[1:] if "=" in item)
        assert stated["PYTHONPATH"] == policy["PYTHONPATH"]
        exact_values = cast(dict[str, str], policy["exact_values"])
        assert all(stated[name] == value for name, value in exact_values.items())


def test_should_observe_closed_sdk_host_when_runtime_metadata_parses_env_command() -> None:
    # Given: the registered env-i source-first SDK command, not an inherited ambient PATH.
    root = Path("/fixture/repository")
    argv = ("env", "-i", "PATH=closed", "JAX_PLATFORMS=cpu", "sdk/bin/python", "-m", "pytest")
    # When: the existing development-runtime reader identifies its executed host.
    cwd, selected = _command(root, argv)
    # Then: env options are not mistaken for the host executable.
    assert cwd == root and selected == ("sdk/bin/python", "-m", "pytest")


def test_should_keep_exact_route_rosters_when_preview_layout_is_selected() -> None:
    # Given: the installed source-first preview layout, not runtime predicate values.
    root = Path(__file__).resolve().parents[4]
    layout = json.loads((root / "spec/python-package-layout.json").read_bytes())
    # When: the selected engine entries are inspected.
    rows = {row["engine_id"]: row for row in layout["engines"]}
    # Then: BF16/FP32 supply six dtype predicates per route; JAX also retains a target predicate
    # per route.
    assert len(rows["python_jax"]["capability_predicate_registrations"]) == _JAX_PREDICATE_COUNT
    assert len(rows["python_iree"]["capability_predicate_registrations"]) == _IREE_PREDICATE_COUNT
    assert rows["python_jax"]["provider_id"] == "project_owned_jax"
    assert rows["python_iree"]["provider_id"] == "iree_hip"
    assert rows["python_iree"]["target_identity_scheme"] == "iree_hal_device_tuple"
    assert all(
        {
            row["dtype"]
            for row in rows[engine]["capability_predicate_registrations"]
            if row.get("dtype")
        }
        == {"bf16", "fp32"}
        for engine in ("python_jax", "python_iree")
    )
    assert not any(
        "value" in row or "proposal_status" in row
        for engine in ("python_jax", "python_iree")
        for row in rows[engine]["capability_predicate_registrations"]
    )
