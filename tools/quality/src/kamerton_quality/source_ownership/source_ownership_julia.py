"""Read the existing ARCH-designated Julia ownership rows without admitting an engine."""

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from kamerton_build.strict_json import StrictJsonError, load_unique_json


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"OWN101 {label} must be an object")
    return cast(Mapping[str, object], value)


def designated_julia_owner_rows(path: Path) -> list[object]:
    """Load only the selected pure layout; the existing ownership facade validates rows."""

    layout_path = path.parent / "julia-package-layout.json"
    decision_path = path.parent / "decisions/ARCH-001.json"
    if any(
        candidate.is_symlink() or not candidate.is_file()
        for candidate in (layout_path, decision_path)
    ):
        raise ValueError("OWN104 Julia layout/decision is not regular")
    try:
        decision = _object(load_unique_json(decision_path), "ARCH-001")
        normative = _object(decision.get("normative_value"), "ARCH-001 normative value")
        designation = {"path": "spec/julia-package-layout.json", "projection_id": "julia"}
        artifacts = normative.get("architecture_conformance_artifacts")
        if not isinstance(artifacts, list) or designation not in artifacts:
            raise ValueError("OWN104 Julia layout is not designated")
        layout = _object(load_unique_json(layout_path), "Julia layout")
    except StrictJsonError as error:
        raise ValueError("OWN104 Julia binding is not strict JSON") from error
    raw = layout.get("source_ownership_entries")
    if not isinstance(raw, list):
        raise ValueError("OWN104 Julia source ownership is missing")
    return raw
