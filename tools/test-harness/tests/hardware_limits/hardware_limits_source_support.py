"""Synthetic report sources authenticated through real isolated Git objects."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import cast

from benchmark_source_support import _git_executable, stage_fixture_git
from kamerton_benchmark.hardware_limits.schemas import JsonObject
from kamerton_smoke.native_probe_inputs import DECLARATION, configured_probe_source


def create_probe_source(root: Path, target: str) -> JsonObject:
    """Create a tiny explicit fixture build projection, not native execution evidence."""
    schema_root = "tools/test-harness/src/kamerton_benchmark/hardware_limits/probe_schemas/"
    schema = schema_root + (
        "cpu-roof-probe-report.schema.json" if target == "cpu" else "roof-probe-report.schema.json"
    )
    source = "src/fixture-native.cpp"
    source_path = root / source
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text("// synthetic native fixture, never executed\n", encoding="ascii")
    product_root = Path(__file__).resolve().parents[4]
    schema_path = root / schema
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_bytes((product_root / schema).read_bytes())
    paths = sorted((DECLARATION, schema, source))
    profile = "cpu-tests-off" if target == "cpu" else "rocm-gpu-on-tests-off"
    declaration = {profile: {"paths": paths, "compiled_paths": [source], "report_schema": schema}}
    declaration_path = root / DECLARATION
    declaration_path.parent.mkdir(parents=True, exist_ok=True)
    declaration_path.write_text(json.dumps(declaration), encoding="utf-8")
    commands = (
        ("init", "-q"),
        ("add", "--", *paths),
        (
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@invalid",
            "commit",
            "-qm",
            "fixture inputs",
        ),
    )
    for command in commands:
        subprocess.run(
            (str(_git_executable()), "-C", str(root), *command), check=True, capture_output=True
        )
        if command[0] == "init":
            stage_fixture_git(root)
    result, committed = configured_probe_source(root, profile, (source,))
    if not committed:
        raise AssertionError("synthetic committed build inputs were not authenticated")
    return cast(JsonObject, result)
