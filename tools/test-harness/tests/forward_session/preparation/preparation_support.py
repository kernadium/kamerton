"""A repository for the real session-plan preparation command with synthetic custody only."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
from benchmark_support import FakeRepository
from kamerton_benchmark.forward_session import plan_preparation
from kamerton_benchmark.forward_session.settings import (
    MEASUREMENT_SETTINGS_PATH,
    SessionSettings,
    load_session_settings,
)
from kamerton_benchmark.jsonio import load_json, require_array, require_object
from meas_policy_test_support import install_synthetic_meas_policy

from ..test_public_plan import _forward_fixture

_ROOT = Path(__file__).resolve().parents[5]


def synthetic_custody(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: Path
) -> tuple[FakeRepository, SessionSettings, list[str]]:
    """The committed settings in a repository whose build, workload and machine custody are
    labelled synthetic, with the arguments the public command takes for them.

    Only what no build or machine can give here is replaced (the source identity, the power
    sensor, the build outputs and their current-tree check, the child environment, the route
    binding, the workload files and the preflight); the command, its argument parsing, the plan
    it writes and the loader that reads the plan back are the real ones.
    """
    plan_doc = load_json(path, "settings file")
    engine_id = str(require_object(plan_doc["requested_execution"], "execution")["engine_id"])
    fake = _forward_fixture(tmp_path, engine_id)
    install_synthetic_meas_policy(fake.root)
    cell = require_object(
        require_array(load_json(fake.plan, "fixture")["cells"], "cells")[0], "cell"
    )
    binding = require_object(cell["route_binding"], "route")
    target = fake.root / "benchmarks/plans" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    shutil.copyfile(_ROOT / MEASUREMENT_SETTINGS_PATH, fake.root / MEASUREMENT_SETTINGS_PATH)
    settings = load_session_settings(fake.root, target.relative_to(fake.root))
    monkeypatch.setattr(
        plan_preparation, "source_identity", lambda *_args, **_kwargs: {"source_tree": "a" * 40}
    )
    monkeypatch.setattr(
        plan_preparation,
        "observe_sensor",
        lambda *_args, **_kwargs: {"status": "observed", "value": "performance"},
    )
    monkeypatch.setattr(
        plan_preparation,
        "built_outputs",
        lambda *_args, **_kwargs: (binding["build_outputs"], binding["runtime_inputs"]),
    )
    monkeypatch.setattr(plan_preparation, "require_current_build", lambda *_args: None)
    monkeypatch.setattr(
        plan_preparation, "_child_environment", lambda _root: copy.deepcopy(binding["environment"])
    )
    monkeypatch.setattr(
        plan_preparation, "_route_binding", lambda *_args, **_kwargs: copy.deepcopy(binding)
    )
    monkeypatch.setattr(
        plan_preparation, "_write_workload", lambda *_args: copy.deepcopy(cell["training_profile"])
    )
    monkeypatch.setattr(plan_preparation, "preflight_measurement", lambda *_args: None)
    arguments = [
        "prepare-session-plan",
        "--settings",
        str(target),
        "--lock",
        str(fake.root / "machine.lock"),
        "--repository-root",
        str(fake.root),
        "--state-root",
        str(fake.root / "build/benchmark/state"),
        "--json",
    ]
    return fake, settings, arguments
