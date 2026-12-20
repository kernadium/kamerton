"""Audit install.md CPU container instructions and every registered CPU route."""

from __future__ import annotations

import json
import re

from kamerton_benchmark.route_runner.runner import select_routes

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT


def _extract_install_md_cpu_routes(install_text: str) -> dict[str, tuple[str, ...]]:
    sections: dict[str, tuple[str, ...]] = {}
    for match in re.finditer(
        r"^### `([a-z0-9_]+)`\n(.*?)(?=^## |\Z|^### )",
        install_text,
        re.MULTILINE | re.DOTALL,
    ):
        engine_id = match.group(1)
        expected_blocks = 2
        blocks = re.findall(r"```sh\n(.*?)```", match.group(2), re.DOTALL)
        if len(blocks) >= expected_blocks and "./kamerton bench run-routes" in blocks[1]:
            selectors = tuple(re.findall(r"--route\s+([a-z0-9-]+)", blocks[1]))
            sections[engine_id] = selectors
    return sections


def test_should_document_every_cpu_engine_and_route_when_install_md_is_audited() -> None:
    # Given: live spec/quality-gates.json, CPU routes from select_routes, and install.md.
    registry = json.loads((ROOT / "spec/quality-gates.json").read_bytes())
    install_text = (ROOT / "tools/docs-site/content/install.md").read_text(encoding="utf-8")
    cpu_plans = select_routes(ROOT, device="cpu")
    expected_by_engine: dict[str, tuple[str, ...]] = {}
    for plan in cpu_plans:
        expected_by_engine[plan.descriptor.engine_id] = (
            *expected_by_engine.get(plan.descriptor.engine_id, ()),
            plan.descriptor.route_id,
        )
    # When: install.md sections and benchmark route selectors are extracted.
    documented_routes = _extract_install_md_cpu_routes(install_text)
    # Then: every CPU route (including both julia-cpu and julia-reactant-cpu) matches exactly,
    # prep block precedes first engine, and a wrong selector fails.
    assert "containers/fedora-45-cpu.Containerfile" in install_text
    assert "containers/ubuntu-24.04-cpu.Containerfile" in install_text
    assert (
        "Building containers/ubuntu-24.04-cpu.Containerfile downloads Google Chrome stable from "
        "Google's\nsigned apt repository under Google's Chrome Terms of Service."
        in install_text
        or "Building containers/ubuntu-24.04-cpu.Containerfile downloads Google Chrome stable "
        "from Google's signed apt repository under Google's Chrome Terms of Service."
        in install_text
    )
    assert "MODULAR_TELEMETRY_ENABLED=false" in install_text
    assert "MAX_SERVE_DISABLE_TELEMETRY=1" in install_text
    assert ".config/dotnet-tools-dependencies.json" not in install_text
    assert install_text.index("export DOTNET_CLI_TELEMETRY_OPTOUT=1") < install_text.index(
        "### `dotnet_educational`"
    )
    assert install_text.index('cd -P "$HOME/kamerton-answers"') < install_text.index(
        "### `dotnet_educational`"
    )
    assert documented_routes == expected_by_engine
    assert documented_routes["julia"] == ("julia-cpu", "julia-reactant-cpu")
    assert "### `python_pytorch` (unranked comparison)" in install_text
    assert (
        "Its setup builds a small ROCm helper wheel, also on a CPU-only machine, "
        "and that build requires exactly CPython 3.14.10 with pip 26.3; "
        "the container definition files above show one way to install it."
        in " ".join(install_text.split())
    )
    assert "--route pytorch_cpu_bf16" in install_text
    mutated = install_text.replace("--route julia-reactant-cpu", "--route julia-wrong-cpu", 1)
    assert _extract_install_md_cpu_routes(mutated) != expected_by_engine
    for row in registry["components"]:
        engine_id = row["component_id"]
        if engine_id not in expected_by_engine:
            continue
        match = re.search(
            rf"^### `{re.escape(engine_id)}`\n(.*?)(?=^## |\Z|^### )",
            install_text,
            re.MULTILINE | re.DOTALL,
        )
        assert match is not None
        expected_blocks = 2
        blocks = re.findall(r"```sh\n(.*?)```", match.group(1), re.DOTALL)
        assert len(blocks) == expected_blocks
        route_flag = " --route cpu" if row["development"]["route"] == "mixed" else ""
        for verb in ("doctor", "setup", "build", "test"):
            assert f"./kamerton {verb} --engine {engine_id}{route_flag}" in blocks[0]
        assert blocks[1].startswith("(\n  set -eu\n") and blocks[1].rstrip().endswith(")")
        needs_standalone = "build" in row["development"].get("standalone_cpu_gates", {})
        assert ("--standalone-cpu-build" in blocks[1]) is needs_standalone


def test_should_pin_every_install_smoke_block_to_committed_reference_profile_when_audited() -> None:
    # Given: install.md shell blocks and committed reference-example-answers manifests.
    install_text = (ROOT / "tools/docs-site/content/install.md").read_text(encoding="utf-8")
    expected_profile = "benchmarks/profiles/network-1-batch16.json"
    expected_smoke_blocks = 10
    # When: every run-routes smoke block and the referenced workload profile are inspected.
    smoke_blocks = [
        block
        for block in re.findall(r"```sh\n(.*?)```", install_text, re.DOTALL)
        if "./kamerton bench run-routes" in block
    ]
    profile = json.loads((ROOT / expected_profile).read_bytes())
    committed_models = [
        json.loads(path.read_bytes())["identity"]["model_configuration"]
        for path in sorted((ROOT / "benchmarks/reference-answers").glob("*/answer.json"))
        if json.loads(path.read_bytes())["identity"]["schema"]
        == "kamerton.reference-example-answers/v1"
    ]
    # Then: all ten smoke blocks check outputs against a committed batch > 1 table.
    assert len(smoke_blocks) == expected_smoke_blocks
    assert "benchmarks/profiles/network-1-batch1.json" not in install_text
    assert all(f"--workload-profile {expected_profile}" in block for block in smoke_blocks)
    assert all("--skip-reference-check" not in block for block in smoke_blocks)
    assert profile["workload_configuration"]["batch_size"] > 1
    assert profile["model_configuration"] in committed_models
