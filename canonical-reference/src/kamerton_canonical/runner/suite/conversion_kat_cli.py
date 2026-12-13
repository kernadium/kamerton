"""Generate or exactly check the provisional scalar-conversion KAT bundle."""

from __future__ import annotations

import argparse

from .conversion_kat_generation import generate_scalar_conversion_kat, verify_conversion_kat_replay
from .suite_authority import capture_runtime_attestation, encode_runtime_attestation
from .suite_cli import (
    BundleCliSpec,
    add_bundle_arguments,
    default_source_root,
    run_verified_bundle_cli,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kamerton_canonical.runner.suite.conversion_kat_cli",
        description="generate or check the exact provisional scalar-conversion KAT",
    )
    add_bundle_arguments(parser)
    return parser


def run(arguments: list[str] | None = None) -> int:
    """Generate twice, require byte-clean replay, then publish or check closure."""

    parsed = _parser().parse_args(arguments)
    source_root = (
        default_source_root() if parsed.source_root is None else parsed.source_root.resolve()
    )
    return run_verified_bundle_cli(
        parsed,
        source_root,
        BundleCliSpec(
            capture_attestation=capture_runtime_attestation,
            encode_attestation=encode_runtime_attestation,
            generate=generate_scalar_conversion_kat,
            verify_replay=verify_conversion_kat_replay,
            bundle_of=lambda generated: generated.bundle,
            reference_of=lambda generated: generated.asset_reference,
            locator_label="scalar_conversion_kat",
            error_prefix="conversion KAT generation failed",
        ),
    )


def main() -> None:
    """Execute the CLI with process exit semantics."""

    raise SystemExit(run())


if __name__ == "__main__":
    main()


__all__ = ["main", "run"]
