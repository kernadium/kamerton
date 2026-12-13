"""Quality-checker adapter over the single-source Python comparison-anchor validator."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Protocol, cast

from kamerton_build.registry import MANDATORY_SHARED_COMPONENT_KINDS
from kamerton_build.strict_json import StrictJsonError, load_unique_json
from kamerton_smoke.python_layout import (
    COMPARISON_ANCHOR_OWNER_PREFIX,
    PYTHON_LAYOUT_SCHEMA,
    PythonComparisonAnchor,
    PythonLayoutError,
    normalize_distribution_name,
)
from kamerton_smoke.python_layout import (
    validate_python_comparison_anchors as _validate_python_comparison_anchors,
)

from ..architecture_edges.architecture_edges_model import ArchitectureEdgeError


class _AnchorComponentView(Protocol):
    @property
    def component_id(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def path(self) -> Path: ...

    @property
    def has_development(self) -> bool: ...


class _CensusCheck(Protocol):
    def __call__(
        self,
        components: Sequence[_AnchorComponentView],
        engine_ids: Collection[str],
        *,
        comparison_anchors: Collection[str] = (),
    ) -> None: ...


def anchor_folder_path(anchor: PythonComparisonAnchor) -> Path:
    """Return the declared ``src/python/<name>`` project folder for a validated anchor."""
    return Path(*PurePosixPath(anchor.production_root).parts[:3])


def validate_python_comparison_anchors(
    document: Mapping[str, object],
    *,
    layout_path: str = "spec/python-package-layout.json",
    registered_engine_ids: Collection[str] = (),
) -> tuple[PythonComparisonAnchor, ...]:
    """Delegate comparison-anchor validation to ``kamerton_smoke.python_layout``."""
    try:
        return _validate_python_comparison_anchors(
            document,
            layout_path=layout_path,
            registered_engine_ids=registered_engine_ids,
        )
    except PythonLayoutError as error:
        raise ArchitectureEdgeError(str(error)) from error


def load_python_comparison_anchors(
    layout_path: Path,
    *,
    registered_engine_ids: Collection[str] = (),
) -> tuple[PythonComparisonAnchor, ...]:
    """Load and validate comparison anchors from a regular Python package layout JSON file."""
    if layout_path.is_symlink() or not layout_path.is_file():
        raise ArchitectureEdgeError(
            f"Python package layout is absent or not a regular file: {layout_path.name}"
        )
    try:
        parsed = load_unique_json(layout_path)
    except (OSError, StrictJsonError) as error:
        raise ArchitectureEdgeError(f"Python package layout is invalid: {error}") from error
    if not isinstance(parsed, dict) or not all(isinstance(key, str) for key in parsed):
        raise ArchitectureEdgeError("Python package layout must be a JSON object")
    document = cast(Mapping[str, object], parsed)
    if document.get("schema") != PYTHON_LAYOUT_SCHEMA:
        raise ArchitectureEdgeError(f"{layout_path.name} schema is not supported")
    return validate_python_comparison_anchors(
        document,
        layout_path=layout_path.name,
        registered_engine_ids=registered_engine_ids,
    )


def load_optional_python_comparison_anchors(
    repository_root: Path,
    *,
    registered_engine_ids: Collection[str] = (),
) -> tuple[PythonComparisonAnchor, ...]:
    """Load declared comparison anchors when ``spec/python-package-layout.json`` exists."""
    layout_path = repository_root / "spec/python-package-layout.json"
    if not layout_path.exists() and not layout_path.is_symlink():
        return ()
    return load_python_comparison_anchors(
        layout_path,
        registered_engine_ids=registered_engine_ids,
    )


def declared_comparison_anchor_ids(
    repository_root: Path,
    registered_engine_ids: Collection[str] = (),
) -> tuple[str, ...]:
    """Return declared comparison-anchor identifiers when a Python layout exists."""
    return tuple(
        anchor.anchor_id
        for anchor in load_optional_python_comparison_anchors(
            repository_root,
            registered_engine_ids=registered_engine_ids,
        )
    )


def validate_comparison_anchor_components(
    components: Sequence[_AnchorComponentView],
    anchors: Sequence[PythonComparisonAnchor],
) -> None:
    """Enforce non-engine interpreted quality-component invariants for declared anchors."""
    by_id = {component.component_id: component for component in components}
    for anchor in anchors:
        component = by_id.get(anchor.anchor_id)
        if component is None:
            raise ArchitectureEdgeError(
                f"comparison anchor {anchor.anchor_id!r} is missing from quality registry"
            )
        if component.kind != "interpreted":
            raise ArchitectureEdgeError(
                f"comparison anchor {anchor.anchor_id!r} must use kind 'interpreted', "
                f"got {component.kind!r}"
            )
        expected_path = anchor_folder_path(anchor)
        if component.path != expected_path:
            raise ArchitectureEdgeError(
                f"comparison anchor {anchor.anchor_id!r} path {component.path.as_posix()!r} "
                f"differs from declared folder {expected_path.as_posix()!r}"
            )
        if component.has_development:
            raise ArchitectureEdgeError(
                f"comparison anchor {anchor.anchor_id!r} must not declare a development "
                "engine block"
            )


def verify_comparison_anchor_registry(
    repository_root: Path,
    registered_engine_ids: Collection[str],
    components: Sequence[_AnchorComponentView],
    require_census: _CensusCheck,
) -> None:
    """Load declared comparison anchors, verify census, and enforce component invariants."""
    anchors = load_optional_python_comparison_anchors(
        repository_root, registered_engine_ids=registered_engine_ids
    )
    require_census(
        components,
        registered_engine_ids,
        comparison_anchors=tuple(anchor.anchor_id for anchor in anchors),
    )
    by_id = {component.component_id: component for component in components}
    for component_id, expected_kind in MANDATORY_SHARED_COMPONENT_KINDS.items():
        component = by_id[component_id]
        if component.kind != expected_kind or component.has_development:
            raise ArchitectureEdgeError(
                f"mandatory shared component {component_id!r} must use kind {expected_kind!r}"
            )
    validate_comparison_anchor_components(components, anchors)


__all__ = [
    "COMPARISON_ANCHOR_OWNER_PREFIX",
    "PYTHON_LAYOUT_SCHEMA",
    "PythonComparisonAnchor",
    "anchor_folder_path",
    "declared_comparison_anchor_ids",
    "load_optional_python_comparison_anchors",
    "load_python_comparison_anchors",
    "normalize_distribution_name",
    "validate_comparison_anchor_components",
    "validate_python_comparison_anchors",
    "verify_comparison_anchor_registry",
]
