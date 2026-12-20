"""Emit native build metadata using the shared verified consumed-input tree.

This is the existing Mojo Make build's input provider, not an execution engine
or a second Git-identity implementation. Generated output is never a tree input.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kamerton_smoke.input_ownership import mojo_has_standalone_cpu_gates
from kamerton_smoke.mojo_source_inputs import (
    MOJO_ENTRY,
    MOJO_VERSION_PATH,
    MojoConsumedInputScope,
    mojo_formatter_inputs,
    mojo_shipping_inputs,
    mojo_standalone_cpu_inputs,
    validate_mojo_consumed_inputs,
    verify_mojo_shipping_recipe,
    verify_mojo_standalone_cpu_recipe,
)
from kamerton_smoke.source_inputs import (
    input_tree_file,
    project_consumed_versions,
    verified_input_tree,
)

VERSION_PATH = MOJO_VERSION_PATH
VERSION_KEYS = {
    "spec_versions": (
        "graph",
        "initialization",
        "neuron_reset_prng",
        "optimizer_age",
        "parameter_roles",
        "update_cohorts",
    ),
    "file_format_versions": (
        "activation_cache",
        "case_manifest",
        "configuration",
        "gradient_snapshot",
        "initialization_record",
        "neuron_reset_event",
        "neuron_reset_generation_ledger",
        "optimizer_fp32",
        "optimizer_q8",
        "optimizer_state",
        "tensorpack",
    ),
    "protocol_versions": ("engine",),
}
_ENTRY = MOJO_ENTRY


def canonical_bytes(value: object) -> bytes:
    """This metadata domain contains only string maps, arrays and null."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _file(root: Path, path: str) -> Path:
    value = Path(path)
    if value.is_absolute() or ".." in value.parts or value.as_posix() != path:
        raise ValueError("noncanonical consumed input path")
    result = root / value
    if result.resolve(strict=True) != result.absolute() or not result.is_file():
        raise ValueError("consumed input is missing, not regular, or traverses a symlink")
    return result


def version_declaration() -> dict[str, object]:
    return {
        "versions_path": VERSION_PATH,
        "version_keys": {category: list(names) for category, names in VERSION_KEYS.items()},
    }


def consumed_versions(
    root: Path,
    *,
    source_tree: str | None = None,
    consumed_paths: tuple[str, ...] = (VERSION_PATH,),
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Delegate projection; actual builds read one captured immutable Git blob."""
    selected = project_consumed_versions(
        root, consumed_paths, version_declaration(), source_tree=source_tree
    )
    payload = (
        _file(root, VERSION_PATH).read_bytes()
        if source_tree is None
        else input_tree_file(root, source_tree, VERSION_PATH)
    )
    # The shared projection authenticates the complete canonical resource first.
    # Known but unconsumed generation meanings stay original opaque provenance.
    core = json.loads(payload)
    return selected, core


def formatter_inputs(root: Path) -> set[str]:
    """The selected staticlib build resolves its actual Cargo workspace manifests."""
    return mojo_formatter_inputs(root)


def verify_shipping_recipe(root: Path) -> None:
    """Fail closed if the configured shipping entry or linked input set changes."""
    verify_mojo_shipping_recipe(root)


def shipping_inputs(root: Path, *, receipt: str | None = None) -> tuple[str, ...]:
    return mojo_shipping_inputs(root, receipt=receipt)


def verify_standalone_cpu_recipe(root: Path) -> None:
    """Fail closed if the standalone CPU Mojo recipe drifts."""
    verify_mojo_standalone_cpu_recipe(root)


def standalone_cpu_inputs(root: Path) -> tuple[str, ...]:
    return mojo_standalone_cpu_inputs(root)


def build_metadata(
    root: Path,
    *,
    public_commit: str | None = None,
    receipt: str | None = None,
    standalone_cpu: bool = False,
) -> dict[str, object]:
    root = root.resolve(strict=True)
    if standalone_cpu:
        if receipt is not None:
            raise ValueError("standalone CPU Mojo build cannot embed a compiled-route receipt")
        paths = standalone_cpu_inputs(root)
        baseline = paths
    else:
        paths = shipping_inputs(root, receipt=receipt)
        # The default shipping declaration is closed. A separately configured,
        # retained candidate-fixture receipt is added only to that build's real tree,
        # not presented as the default shipping denominator to the shared harness.
        baseline = shipping_inputs(root)
    layout = json.loads(_file(root, "spec/mojo-package-layout.json").read_bytes())
    quality_registry = json.loads(_file(root, "spec/quality-gates.json").read_bytes())
    validate_mojo_consumed_inputs(
        root,
        layout,
        baseline,
        scope=MojoConsumedInputScope(
            standalone_cpu=standalone_cpu,
            require_standalone_static=mojo_has_standalone_cpu_gates(quality_registry),
            expected_versions=version_declaration(),
        ),
    )
    observed = verified_input_tree(root, paths)
    selected, core = consumed_versions(root, source_tree=observed.tree, consumed_paths=paths)
    if public_commit is not None:
        public = verified_input_tree(root, paths, revision=public_commit, verify_worktree=False)
        if public.tree != observed.tree:
            raise ValueError("public snapshot does not match actual consumed source")
    return {
        **selected,
        "generation_versions": core,
        "source": {"commit": public_commit, "roots": list(paths), "tree": observed.tree},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-commit")
    parser.add_argument("--receipt")
    parser.add_argument("--standalone-cpu", action="store_true")
    args = parser.parse_args()
    root = args.repository_root.resolve(strict=True)
    receipt = args.receipt
    if receipt is not None and Path(receipt).is_absolute():
        receipt = Path(receipt).relative_to(root).as_posix()
    payload = canonical_bytes(
        build_metadata(
            root,
            public_commit=args.public_commit,
            receipt=receipt,
            standalone_cpu=bool(args.standalone_cpu),
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)


if __name__ == "__main__":
    main()
