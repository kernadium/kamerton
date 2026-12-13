"""Tiny real-Git producer metadata fixtures, never an engine or numerical attestation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fixture_git_support import fixture_git_executable, stage_fixture_git
from python_producer_versions_test_support import synthetic_producer_versions

SOURCE_ROOTS = ("canonical-reference/src", "src/python/triton/src", "src/python/shared/src")
LOCK_PATH = "requirements/python_triton-test-support.lock.txt"
VERSIONS_PATH = "spec/assets/consumed-versions.json"


def git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(
        [str(fixture_git_executable()), "-C", str(root), *arguments], text=True
    ).strip()


def stage_layout_input_tree(root: Path, relative_path: str, payload: bytes) -> str:
    """Give a synthetic runtime the real Git blob it declares as its package layout."""
    layout = root / relative_path
    layout.parent.mkdir(parents=True, exist_ok=True)
    layout.write_bytes(payload)
    git(root, "init", "--quiet")
    stage_fixture_git(root)
    git(root, "add", "--", relative_path)
    return git(root, "write-tree")


def commit(root: Path) -> None:
    git(root, "add", ".")
    git(
        root,
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@local",
        "commit",
        "--quiet",
        "-m",
        "fixture",
    )


def source_fixture(root: Path) -> tuple[str, ...]:
    """Declare only three executed synthetic leaves, one lock and the existing metadata inputs."""
    payloads = {source + "/fixture.py": b"# committed fixture bytes\n" for source in SOURCE_ROOTS}
    versions = synthetic_producer_versions().document()
    paths = tuple(
        sorted(
            (
                *payloads,
                LOCK_PATH,
                VERSIONS_PATH,
                "spec/python-package-layout.json",
                "spec/quality-gates.json",
            )
        )
    )
    payloads[LOCK_PATH] = b"# exact consumed fixture lock\n"
    payloads[VERSIONS_PATH] = json.dumps(versions, sort_keys=True, separators=(",", ":")).encode()
    declaration = {
        "versions_path": VERSIONS_PATH,
        "version_keys": {category: sorted(values) for category, values in versions.items()},
    }
    payloads["spec/python-package-layout.json"] = json.dumps(
        {
            "consumed_inputs": {"python_triton": declaration},
            "engines": [
                {
                    "engine_id": "python_triton",
                    "package": {"production_root": "src/python/triton/src/kamerton_triton"},
                }
            ],
        }
    ).encode()
    payloads["spec/quality-gates.json"] = json.dumps(
        {"components": [{"component_id": "python_triton", "path": "src/python/triton"}]}
    ).encode()
    payloads["spec/decisions/GRAPH-001.json"] = b'{"unconsumed_rule_fixture":true}'
    for relative, payload in payloads.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    git(root, "init", "--quiet")
    stage_fixture_git(root)
    commit(root)
    return paths
