"""Actual package-layout regressions for the existing dotnet_educational build binding."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import pytest
from benchmark_support import command_environment, create_fake_repository
from kamerton_benchmark.jsonio import BenchmarkError, load_json, require_array, require_object
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime.registry import _resolve_executable, prepare_engine


def test_should_resolve_dotnet_educational_when_actual_family_layout_order_is_reversed(
    tmp_path: Path,
) -> None:
    # Given: the delivered v2 layout and dotnet_educational diagnostic plan, not a flat stand-in.
    root = Path(__file__).resolve().parents[4]
    layout = load_json(root / "spec/dotnet-package-layout.json", "actual layout")
    fake = create_fake_repository(tmp_path, ("layout-order",))
    cell = load_plan(fake.root, fake.plan).cells[0]
    layout["engines"] = list(reversed(require_array(layout["engines"], "layout engines")))
    # When: the dotnet_educational executable is resolved without building or executing an engine.
    executable, output_root, sdk_version = _resolve_executable(root, layout, cell)
    # Then: selection is by exact identity, not family row position or an dotnet_optimized fallback.
    expected = root / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
    assert output_root == expected
    assert executable == expected / "kamerton-engine-dotnet_educational"
    assert sdk_version == "11.0.100"


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("flat", id="flat"),
        pytest.param("missing", id="missing"),
        pytest.param("duplicate", id="duplicate"),
        pytest.param("backend_id", id="backend-id"),
        pytest.param("provider_id", id="provider-id"),
        pytest.param("configuration_id", id="configuration-id"),
    ],
)
def test_should_refuse_layout_when_exact_dotnet_educational_selection_is_invalid(
    tmp_path: Path, mutation: str
) -> None:
    # Given: the actual v2 family layout with one adjacent invalid identity or envelope.
    root = Path(__file__).resolve().parents[4]
    layout = load_json(root / "spec/dotnet-package-layout.json", "actual layout")
    fake = create_fake_repository(tmp_path, ("layout-invalid",))
    cell = load_plan(fake.root, fake.plan).cells[0]
    rows = require_array(layout["engines"], "layout engines")
    educational = require_object(rows[0], "dotnet_educational row")
    if mutation == "flat":
        layout = {**educational, "sdk": layout["sdk"]}
    elif mutation == "missing":
        layout["engines"] = rows[1:]
    elif mutation == "duplicate":
        rows.append(deepcopy(educational))
    else:
        educational[mutation] = "wrong_identity"
    # When: the same dotnet_educational plan is bound against the changed layout.
    with pytest.raises(BenchmarkError) as caught:
        _resolve_executable(root, layout, cell)
    # Then: no build, guessed executable, or family fallback can be admitted.
    assert caught.value.code == "BENCH_ENGINE_LAYOUT"


def test_should_bind_fake_build_when_fixture_uses_actual_v1_family_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the fake educational engine uses the family envelope with only its apphost replaced.
    fake = create_fake_repository(tmp_path, ("layout-regression",))
    monkeypatch.setenv("PATH", command_environment(fake, block_second=False)["PATH"])
    plan = load_plan(fake.root, fake.plan)
    # When: the existing registered fake build and executable binding are prepared.
    binding = prepare_engine(fake.root, plan.cells[0])
    # Then: complete source/output custody is retained without executing a real engine.
    try:
        assert binding.engine_id == "dotnet_educational"
        assert binding.backend_id == "cpu_scalar"
        assert binding.executable_path.name == "kamerton-engine-dotnet_educational"
        assert binding.sdk_version == "11.0.100"
        assert any(
            record["path"] == "spec/dotnet-package-layout.json"
            for record in binding.build_input_files
        )
    finally:
        os.close(binding.executable_fd)
