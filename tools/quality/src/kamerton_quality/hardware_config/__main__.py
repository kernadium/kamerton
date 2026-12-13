"""Command-line entry point for ``python -m kamerton_quality.hardware_config``."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .errors import HardwareConfigError
from .validator import DEFAULT_STALE_DAYS, validate_hardware_config


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m kamerton_quality.hardware_config",
        description="Validate benchmarks/hardware/ files against schemas and semantic rules.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing benchmarks/hardware/ and benchmarks/schemas/.",
    )
    parser.add_argument(
        "--check-stale",
        action="store_true",
        help="Treat stale source retrieval warnings as a non-zero exit code.",
    )
    parser.add_argument(
        "--stale-days",
        type=int,
        default=DEFAULT_STALE_DAYS,
        help="Maximum source retrieval age in days before emitting a stale warning.",
    )
    parser.add_argument(
        "--as-of",
        type=str,
        default=None,
        help="Reference ISO-8601 date (YYYY-MM-DD) for date and staleness checks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the validation report as formatted JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run hardware configuration validation and return a process exit code."""

    args = _parse_args(argv)
    try:
        reference_date = datetime.date.fromisoformat(args.as_of) if args.as_of is not None else None
        report = validate_hardware_config(
            args.root,
            stale_days=args.stale_days,
            reference_date=reference_date,
        )
    except (HardwareConfigError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        for finding in (*report.errors, *report.warnings):
            print(f"[{finding.severity}] {finding.code} {finding.path}: {finding.message}")
        if report.ok and not report.warnings:
            print(
                f"OK: {len(report.data_type_ids)} data types, "
                f"{len(report.device_ids)} devices validated."
            )
    if not report.ok:
        return 1
    if args.check_stale and report.warnings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
