"""Run the checkout-local command without importing installed project packages."""

import importlib
import json
import sys
from pathlib import Path

MINIMUM_INSPECTION_PYTHON = (3, 11)
if sys.version_info < MINIMUM_INSPECTION_PYTHON:
    message = "Python 3.11+ is required for doctor/list; install Python, then run doctor."
    if "--json" in sys.argv[1:]:
        print(
            json.dumps(
                {
                    "schema": "kamerton.build-command/v1",
                    "command": "bootstrap",
                    "status": "failed",
                    "exit_code": 3,
                    "data": {},
                    "errors": [{"message": message}],
                }
            )
        )
    else:
        print(message, file=sys.stderr)
    raise SystemExit(3)

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [
    str(ROOT / relative)
    for relative in (
        "tools/quality/src",
        "tools/test-harness/src",
        "canonical-reference/src",
        "canonical-reference",
    )
]

main = importlib.import_module("kamerton_build.cli").main

if __name__ == "__main__":
    raise SystemExit(main(root=ROOT))
