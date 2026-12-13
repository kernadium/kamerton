"""Shared synthetic repository fixture and script-data helpers for docs-site build tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from kamerton_quality.docs_site.facts.engine_catalog import catalog_input_paths
from kamerton_quality.docs_site.facts.fact_sets import fact_input_paths
from kamerton_quality.docs_site.facts.spec_views import spec_input_paths
from kamerton_quality.docs_site.highlight import quoted_input_paths
from kamerton_quality.docs_site.node_tools import TOOLS_ROOT

from tools.quality.tests.docs_site.code_examples_fixture import (
    filter_code_examples_file,
    stage_docs_test_tools,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
_SYNTHETIC_ENGINES = ("rust_educational", "python_jax")


def _filter_synthetic_settings(root: Path, allowed: set[str]) -> None:
    for layout_name in ("rust-package-layout.json", "python-package-layout.json"):
        layout_path = root / "spec" / layout_name
        layout = json.loads((REPO_ROOT / "spec" / layout_name).read_bytes())
        layout["engines"] = [row for row in layout["engines"] if row["engine_id"] in allowed]
        layout_path.write_text(json.dumps(layout), encoding="utf-8")
    routes_path = root / "benchmarks/route-names.json"
    routes_doc = json.loads(routes_path.read_bytes())
    routes_doc["routes"] = [row for row in routes_doc["routes"] if row["engine_id"] in allowed]
    routes_path.write_text(json.dumps(routes_doc), encoding="utf-8")
    tuning_path = root / "benchmarks/tuning-choice-roots.json"
    tuning_doc = json.loads(tuning_path.read_bytes())
    tuning_doc["routes"] = [row for row in tuning_doc["routes"] if row["engine_id"] in allowed]
    tuning_path.write_text(json.dumps(tuning_doc), encoding="utf-8")
    definition_path = root / "benchmarks/benchmark-definition.json"
    definition = json.loads(definition_path.read_bytes())
    kept_plans = []
    for entry in definition["timing_plans"]:
        plan_doc = json.loads((root / entry["path"]).read_bytes())
        if (
            plan_doc.get("schema") == "kamerton.forward-measurement-settings/v1"
            or plan_doc.get("requested_execution", {}).get("engine_id") in allowed
        ):
            kept_plans.append(entry)
    definition["timing_plans"] = kept_plans
    definition_path.write_text(json.dumps(definition), encoding="utf-8")


def wrote_nothing(repository: Path) -> bool:
    """Only the fixture's tool locators sit below build/: no output was written."""
    return {path.name for path in (repository / "build").iterdir()} == {"quality", "coverage"}


def registered_data(built: dict[str, bytes], name: str) -> object:
    """The document a built data script registers under ``name``."""
    prefix = f"window.KAMERTON.data[{json.dumps(name)}] = "
    for path, payload in built.items():
        text = payload.decode("utf-8") if path.startswith("assets/data/") else ""
        if text.startswith(prefix):
            return json.loads(text.removeprefix(prefix).rstrip().removesuffix(";"))
    raise AssertionError("no data script registers " + name)


def create_docs_repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    shutil.copytree(REPO_ROOT / "tools/docs-site", root / "tools/docs-site")
    for name in ("LICENSE", "NOTICE"):
        shutil.copy2(REPO_ROOT / name, root / name)
    shutil.copytree(REPO_ROOT / "requirements/docs-site", root / "requirements/docs-site")
    locator = root / TOOLS_ROOT
    locator.parent.mkdir(parents=True)
    locator.symlink_to((REPO_ROOT / TOOLS_ROOT).readlink(), target_is_directory=True)
    stage_docs_test_tools(root, REPO_ROOT)
    for spec_path in (
        *spec_input_paths(REPO_ROOT),
        *catalog_input_paths(REPO_ROOT),
        *fact_input_paths(REPO_ROOT),
        *quoted_input_paths(REPO_ROOT),
    ):
        relative = spec_path.relative_to(REPO_ROOT)
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(spec_path, destination)
    allowed = set(_SYNTHETIC_ENGINES)
    _filter_synthetic_settings(root, allowed)
    full_registry = json.loads((REPO_ROOT / "spec/engines.json").read_bytes())
    selected_rows = [row for row in full_registry["engines"] if row["engine_id"] in allowed]
    (root / "spec/engines.json").write_text(
        json.dumps({"engines": selected_rows}),
        encoding="utf-8",
    )
    lineage_path = root / "tools/docs-site/data/engine-lineage.json"
    full_lineage = json.loads(lineage_path.read_bytes())
    full_lineage["engines"] = {
        key: value for key, value in full_lineage["engines"].items() if key in allowed
    }
    lineage_path.write_text(json.dumps(full_lineage), encoding="utf-8")
    filter_code_examples_file(root, allowed)
    return root
