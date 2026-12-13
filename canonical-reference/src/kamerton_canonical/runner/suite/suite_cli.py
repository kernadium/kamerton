"""Command-line publication and exact-closure check for the authenticated suite."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, final

from ...errors import CanonicalReferenceError
from ..artifacts.content_store import (
    BundleError,
    ContentAddressedBundle,
    check_bundle,
    publish_bundle,
)
from ..selftest.selftest_generation import (
    generate_selftest_material,
    verify_selftest_material_replay,
)
from .suite_authority import (
    RuntimeAttestationArtifact,
    capture_runtime_attestation,
    encode_runtime_attestation,
)
from .suite_generation import generate_authenticated_suite, verify_byte_clean_replay


class _LocatorReference(Protocol):
    @property
    def path(self) -> str: ...

    @property
    def byte_count(self) -> str: ...

    @property
    def sha256(self) -> str: ...


class _BundleGenerator[Generated](Protocol):
    def __call__(
        self,
        *,
        source_root: Path,
        reference_revision: str | None,
        runtime_attestation_payload: bytes,
    ) -> Generated: ...


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class BundleCliSpec[Generated]:
    """Bind one content-addressed bundle CLI's attestation, generator, and replay verifier."""

    capture_attestation: Callable[[], RuntimeAttestationArtifact]
    encode_attestation: Callable[[RuntimeAttestationArtifact], bytes]
    generate: _BundleGenerator[Generated]
    verify_replay: Callable[[Generated, Generated], None]
    bundle_of: Callable[[Generated], ContentAddressedBundle]
    reference_of: Callable[[Generated], _LocatorReference]
    locator_label: str
    error_prefix: str


def add_bundle_arguments(parser: argparse.ArgumentParser) -> None:
    """Register shared output, check, source-root, and revision arguments."""
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="content-addressed bundle root",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check exact on-disk closure instead of publishing",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        help="final source root containing spec/ and canonical-reference/",
    )
    parser.add_argument(
        "--reference-revision",
        help="exact lowercase 40-character Git revision (defaults to source-root HEAD)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kamerton_canonical.runner.suite.suite_cli",
        description="generate or check the exact authenticated provisional suite",
    )
    parser.add_argument(
        "--selftest-material",
        action="store_true",
        help="materialize the separate shared selftest inventory without regenerating goldens",
    )
    add_bundle_arguments(parser)
    return parser


def default_source_root() -> Path:
    """Return the repository root containing spec/ and canonical-reference/."""
    return Path(__file__).resolve().parents[5]


def _locator(label: str, reference: _LocatorReference) -> str:
    return (
        f"{label} path={reference.path} byte_count={reference.byte_count} sha256={reference.sha256}"
    )


def run_verified_bundle_cli[Generated](
    parsed: argparse.Namespace,
    source_root: Path,
    spec: BundleCliSpec[Generated],
) -> int:
    """Generate twice, verify byte-clean replay, then publish or check one bundle."""
    try:
        runtime_payload = spec.encode_attestation(spec.capture_attestation())
        first = spec.generate(
            source_root=source_root,
            reference_revision=parsed.reference_revision,
            runtime_attestation_payload=runtime_payload,
        )
        replay = spec.generate(
            source_root=source_root,
            reference_revision=parsed.reference_revision,
            runtime_attestation_payload=runtime_payload,
        )
        spec.verify_replay(first, replay)
        del replay
        bundle = spec.bundle_of(first)
        if parsed.check:
            bundle.check(parsed.output)
        else:
            bundle.publish(parsed.output)
    except (BundleError, CanonicalReferenceError, OSError) as error:
        print(f"{spec.error_prefix}: {error}", file=sys.stderr)
        return 2
    print(_locator(spec.locator_label, spec.reference_of(first)))
    return 0


def run(arguments: list[str] | None = None) -> int:
    """Generate twice, require byte-clean replay, then publish or check closure."""

    parsed = _parser().parse_args(arguments)
    source_root = (
        default_source_root() if parsed.source_root is None else parsed.source_root.resolve()
    )
    if parsed.selftest_material:
        try:
            runtime_payload = encode_runtime_attestation(capture_runtime_attestation())
            return _selftest_material(source_root, parsed, runtime_payload)
        except (BundleError, CanonicalReferenceError, OSError) as error:
            print(f"suite generation failed: {error}", file=sys.stderr)
            return 2
    return run_verified_bundle_cli(
        parsed,
        source_root,
        BundleCliSpec(
            capture_attestation=capture_runtime_attestation,
            encode_attestation=encode_runtime_attestation,
            generate=generate_authenticated_suite,
            verify_replay=verify_byte_clean_replay,
            bundle_of=lambda generated: generated.bundle,
            reference_of=lambda generated: generated.suite_reference,
            locator_label="suite_manifest",
            error_prefix="suite generation failed",
        ),
    )


def _selftest_material(
    source_root: Path,
    parsed: argparse.Namespace,
    runtime_payload: bytes,
) -> int:
    generated = generate_selftest_material(
        source_root=source_root,
        reference_revision=parsed.reference_revision,
        runtime_attestation_payload=runtime_payload,
    )
    replay = generate_selftest_material(
        source_root=source_root,
        reference_revision=parsed.reference_revision,
        runtime_attestation_payload=runtime_payload,
    )
    verify_selftest_material_replay(generated, replay)
    reference = generated.manifest_reference
    if parsed.check:
        check_bundle(parsed.output, generated.files(), manifest_alias=reference.path)
    else:
        publish_bundle(parsed.output, generated.files(), manifest_alias=reference.path)
    print(_locator("selftest_fixture_manifest", reference))
    return 0


def main() -> None:
    """Execute the CLI with process exit semantics."""

    raise SystemExit(run())


if __name__ == "__main__":
    main()


__all__ = [
    "BundleCliSpec",
    "add_bundle_arguments",
    "default_source_root",
    "main",
    "run",
    "run_verified_bundle_cli",
]
