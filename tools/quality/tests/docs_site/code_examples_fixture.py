"""Shared test helpers for synthetic documentation-site repositories."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
)
from kamerton_quality.docs_site.node_runtime import node_executable


def stage_docs_test_tools(destination: Path, source_root: Path) -> None:
    """Write a deterministic closed-PATH test-tools locator for git and node."""
    locator = destination / "build/coverage/tmp/test-tools.json"
    locator.parent.mkdir(parents=True, exist_ok=True)
    locator.write_text(
        json.dumps(
            {
                "schema": "kamerton.coverage-test-tools/v1",
                "git_executable": Path(selected_test_executable(source_root, "git"))
                .resolve(strict=True)
                .as_posix(),
                "node_executable": Path(node_executable(source_root))
                .resolve(strict=True)
                .as_posix(),
            }
        ),
        encoding="utf-8",
    )


def filter_code_examples_file(root: Path, allowed_engines: Collection[str]) -> None:
    """Keep only reference variants and engine variants belonging to ``allowed_engines``."""
    allowed = set(allowed_engines)
    examples_path = root / "tools/docs-site/data/code-examples.json"
    document = json.loads(examples_path.read_bytes())
    for concept in document["concepts"].values():
        kept: list[dict[str, object]] = []
        for variant in concept["variants"]:
            if variant.get("reference") or variant.get("engine") in allowed:
                kept.append(variant)
                continue
            raw_engines = variant.get("engines") or []
            matched = [engine_id for engine_id in raw_engines if engine_id in allowed]
            if not matched:
                continue
            updated = dict(variant, engines=matched)
            if "verified_by" in updated:
                updated["verified_by"] = {
                    engine_id: proofs
                    for engine_id, proofs in updated["verified_by"].items()
                    if engine_id in allowed
                }
            kept.append(updated)
        concept["variants"] = kept
    examples_path.write_text(json.dumps(document), encoding="utf-8")
