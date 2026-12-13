"""The hardware settings the model calculator reads: data types, the device catalogue and devices.

The files live in benchmarks/hardware/ (data-types.json, catalog.json and devices/<id>.json),
with their schemas in benchmarks/schemas/. The build runs the settings' own validator first and
refuses the site on any error, so the calculator never shows a figure the validator would not
accept. The result is one document, the devices in catalogue order, bundled as a data script so
that the site still opens from disk.
"""

from __future__ import annotations

import json
from pathlib import Path

from ...hardware_config.validator import validate_hardware_config

SCHEMA = "kamerton.docs-hardware/v1"
FOLDER = "benchmarks/hardware"
_SCHEMAS = ("hardware-catalog", "hardware-data-types", "hardware-device")


def hardware_input_paths(root: Path) -> tuple[Path, ...]:
    files = sorted(path for path in (root / FOLDER).rglob("*.json") if path.is_file())
    schemas = [root / f"benchmarks/schemas/{name}.schema.json" for name in _SCHEMAS]
    return (*files, *schemas)


def load_hardware(root: Path) -> dict[str, object]:
    """The validated settings as one document; raises ValueError naming every finding."""
    report = validate_hardware_config(root)
    if not report.ok:
        findings = "; ".join(
            f"{finding.path}: {finding.code}: {finding.message}" for finding in report.errors
        )
        raise ValueError("the hardware settings are refused: " + findings)
    folder = root / FOLDER
    types = json.loads((folder / "data-types.json").read_bytes())
    catalog = json.loads((folder / "catalog.json").read_bytes())
    order = [name for group in catalog["groups"] for name in group["devices"]]
    # A device's marketing tag is not shown on any page, so it is not bundled.
    devices = [
        {key: value for key, value in json.loads(path.read_bytes()).items() if key != "tag"}
        for path in (folder / "devices" / f"{name}.json" for name in order)
    ]
    return {
        "schema": SCHEMA,
        "available": True,
        "types": types["types"],
        "catalog": catalog,
        "devices": devices,
    }
