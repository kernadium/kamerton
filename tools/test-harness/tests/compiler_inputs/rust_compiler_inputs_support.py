"""Explicit synthetic compiler receipts for source-admission refusal controls only."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from benchmark_source_support import stage_fixture_git
from kamerton_benchmark.jsonio import canonical_json_bytes
from kamerton_quality.coverage_execution.coverage_environment_hosts import selected_test_executable
from kamerton_smoke.rust_source_inputs import RECEIPT_SCHEMA
from kamerton_smoke.source_inputs import verified_input_tree

ENGINE = "rust_educational"
PROGRAM = "src/rust/engine.rs"
RECEIPT = f"build/rust-source/{ENGINE}/build-0-compiler-inputs.json"
DEP_INFO = "build/control/engine.d"
LAYOUT = "spec/rust-package-layout.json"


def git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        [
            selected_test_executable(Path(__file__).resolve().parents[4], "git"),
            "-C",
            str(root),
            *arguments,
        ],
        check=True,
        capture_output=True,
        text=True,
        env={key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
    )
    return result.stdout.strip()


def write_receipt(root: Path, receipt: dict[str, Any]) -> None:
    (root / RECEIPT).write_text(json.dumps(receipt, separators=(",", ":"), sort_keys=True))


def rebind_synthetic_receipt(root: Path, receipt: dict[str, Any]) -> None:
    """Rebind explicitly synthetic proof after a route fixture commits its metadata."""
    paths = tuple(sorted(receipt["files"]))
    receipt["source_tree"] = verified_input_tree(root, paths).tree
    receipt["files"] = {
        path: {"byte_count": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        for path in paths
        for payload in ((root / path).read_bytes(),)
    }
    write_receipt(root, receipt)


def _compiler_layout(versions: str) -> str:
    """Declare the synthetic native recipe and its exact consumed version keys."""
    return json.dumps(
        {
            "consumed_inputs": {
                ENGINE: {
                    "compiler_inputs": RECEIPT,
                    "build_index": 0,
                    "versions_path": versions,
                    "version_keys": {
                        "spec_versions": ["fixture"],
                        "file_format_versions": [],
                        "protocol_versions": [],
                    },
                }
            }
        }
    )


def synthetic_repository(
    root: Path, object_format: str, *, initialized: bool = False
) -> dict[str, Any]:
    """Create labelled test-only evidence; never substitute this for native build data."""
    if not initialized:
        root.mkdir()
        git(root, "init", "--object-format=" + object_format)
        stage_fixture_git(root)
        git(root, "config", "user.name", "Synthetic Rust receipt control")
        git(root, "config", "user.email", "rust-control@example.invalid")
    native = [
        "cargo",
        "+1.98.1",
        "build",
        "--release",
        "--locked",
        "--offline",
        "--target",
        "x86_64-unknown-linux-gnu",
    ]
    wasm = [*native[:-1], "wasm32-unknown-unknown"]
    versions = "spec/assets/consumed-versions.json"
    files = {
        PROGRAM: "// TEST_ONLY synthetic compiler input\n",
        "src/rust/unused.rs": "// TEST_ONLY tracked but not consumed\n",
        "spec/quality-gates.json": json.dumps(
            {
                "components": [
                    {
                        "component_id": ENGINE,
                        "path": "src/rust",
                        "gates": {"build": [native, wasm]},
                    }
                ]
            }
        ),
        versions: canonical_json_bytes(
            {
                "spec_versions": {"fixture": "TEST_ONLY_rust_receipt_v1"},
                "file_format_versions": {},
                "protocol_versions": {},
            }
        ).decode("utf-8"),
        LAYOUT: _compiler_layout(versions),
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(root, "add", ".")
    git(root, "commit", "-m", "explicit synthetic Rust source-admission control")
    paths = tuple(sorted(set(files) - {"src/rust/unused.rs"}))
    content = f"engine: {root / PROGRAM}\n"
    (root / DEP_INFO).parent.mkdir(parents=True)
    (root / DEP_INFO).write_text(content)
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "engine_id": ENGINE,
        "build_index": 0,
        "argv": native,
        "repository_root": str(root),
        "workspace_root": "src/rust",
        "target_directory": "build/control",
        "source_tree": "",  # Rebound from committed fixture bytes below, never runtime authority.
        "compiler_units": [{"path": DEP_INFO, "content": content}],
        "build_inputs": sorted(set(paths) - {PROGRAM}),
        "files": dict.fromkeys(paths),
    }
    (root / RECEIPT).parent.mkdir(parents=True)
    rebind_synthetic_receipt(root, receipt)
    return receipt
