"""Standalone diagnostic CLI; does not register or activate public roof fields."""

import argparse
import json
from pathlib import Path
from typing import Literal, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    require_string,
)
from ..storage.store import FileStore
from .acquisition import MAXIMUM_TIMEOUT_SECONDS, Acquisition, acquire_native_probe
from .errors import NATIVE_CAPABILITY_REFUSAL_EXIT_CODE, AcquisitionError, ConfigurationError
from .receipts import load_acquired_rung
from .work_model.diagnostic import derive_hardware_limit_diagnostic
from .work_model.input_model import parse_model_input


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hardware limits: standalone diagnostic only")
    commands = parser.add_subparsers(dest="operation", required=True)
    collect = commands.add_parser("acquire", help="one explicitly granted native probe, no retry")
    collect.add_argument("--target", choices=("cpu", "gpu"), required=True)
    collect.add_argument("--repository-root", type=Path, required=True)
    collect.add_argument("--executable", type=Path, required=True)
    collect.add_argument("--report", type=Path, required=True)
    collect.add_argument("--receipt", type=Path, required=True)
    collect.add_argument("--common-lock", type=Path, required=True)
    collect.add_argument("--gpu-lock", type=Path, default=None)
    collect.add_argument("--timing-marker", type=Path, required=True)
    collect.add_argument("--gpu-pci-bus-id")
    collect.add_argument("--timeout-seconds", type=int, default=MAXIMUM_TIMEOUT_SECONDS)
    collect.add_argument("native_arguments", nargs=argparse.REMAINDER)
    derive = commands.add_parser(
        "derive", help="derive private views from verified native receipts"
    )
    derive.add_argument("--input", type=Path, required=True)
    derive.add_argument("--probes", type=Path, required=True)
    derive.add_argument("--repository-root", type=Path, required=True)
    derive.add_argument("--output", type=Path, required=True)
    return parser


def _write_new(path: Path, document: JsonObject) -> None:
    store = FileStore(path.absolute().parent)
    try:
        store.create_once_json(store.root / path.name, document)
    finally:
        store.close()


def _require_new_destination(path: Path) -> None:
    if path.exists() or path.is_symlink() or path.parent.resolve() != path.absolute().parent:
        raise ConfigurationError("diagnostic destination must be new with a symlink-free parent")


def _derive(arguments: argparse.Namespace) -> JsonObject:
    source = load_json(arguments.input, "private point projection")
    shape, formats, point = parse_model_input(source)
    probes = load_json(arguments.probes, "native probe selections")
    if set(probes) != {"reports", "memory_report_sha256"}:
        raise ConfigurationError("probe selection fields differ")
    rungs = []
    for value in require_array(probes["reports"], "selected native reports"):
        row = require_object(value, "selected report")
        if set(row) != {"target", "report_path", "receipt_path"}:
            raise ConfigurationError("selected report fields differ")
        rungs.append(
            load_acquired_rung(
                cast(Literal["cpu", "gpu"], require_string(row["target"], "probe target")),
                Path(require_string(row["report_path"], "native report path")),
                Path(require_string(row["receipt_path"], "native receipt path")),
                arguments.repository_root,
            )
        )
    memory_sha = probes["memory_report_sha256"]
    matches = [rung for rung in rungs if rung.report_sha256 == memory_sha]
    if memory_sha is not None and len(matches) != 1:
        raise ConfigurationError("memory selection must name exactly one acquired report")
    report = derive_hardware_limit_diagnostic(
        shape,
        formats,
        point,
        tuple(rungs),
        memory_rung=matches[0] if matches else None,
    )
    report["point_projection_scope"] = "caller_owned_not_publicly_admitted_or_qualified"
    return cast(JsonObject, report)


def main() -> int:
    arguments = _parser().parse_args()
    receipt_ready = False
    try:
        if arguments.operation == "derive":
            document, destination = _derive(arguments), arguments.output
        else:
            _require_new_destination(arguments.receipt)
            receipt_ready = True
            native = tuple(arguments.native_arguments)
            if native[:1] == ("--",):
                native = native[1:]
            document = acquire_native_probe(
                Acquisition(
                    arguments.repository_root,
                    arguments.executable,
                    arguments.report,
                    native,
                    arguments.target,
                    arguments.common_lock,
                    arguments.timing_marker,
                    arguments.gpu_pci_bus_id,
                    arguments.timeout_seconds,
                ),
                gpu_lock=arguments.gpu_lock,
            )
            destination = arguments.receipt
        _write_new(destination, document)
        print(
            json.dumps(
                cast(JsonValue, {"retained": str(destination), "publication_eligible": False})
            )
        )
        code = cast(int, document.get("exit_code", 0))
        if (
            code == NATIVE_CAPABILITY_REFUSAL_EXIT_CODE
            and document.get("status") != "honestly_refused"
        ):
            return 1
        return code if code in (0, 2, NATIVE_CAPABILITY_REFUSAL_EXIT_CODE) else 1
    except AcquisitionError as error:
        _write_new(arguments.receipt, error.receipt)
        print(f"hardware_limit_diagnostic_failed: {error}")
        return 1
    except (BenchmarkError, ConfigurationError, OSError, ValueError) as error:
        if receipt_ready:
            _write_new(
                arguments.receipt,
                {
                    "status": "usage_or_configuration_error",
                    "exit_code": 2,
                    "reason": str(error),
                    "publication_eligible": False,
                    "outcome": "not_started",
                },
            )
        print(f"hardware_limit_diagnostic_refused: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
