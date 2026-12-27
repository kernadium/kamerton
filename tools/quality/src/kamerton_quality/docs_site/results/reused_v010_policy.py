"""Reused-v0.1.0 results admission and visible-notice policy for Kamerton 0.1.1 and 0.1.2."""

from __future__ import annotations

from kamerton_benchmark.publication.public_rows.validation import (
    REUSED_V010_RESULTS_VERSIONS,
    V010_PUBLIC_COMMIT,
    V010_PUBLIC_TREE,
    V010_PUBLIC_VERSION,
)

from .reproduction import ReleasedCode


def validate_reused_v010_release_sources(
    checkout_version: str,
    earlier_public_source_revision: str | None,
    earlier_released_code: ReleasedCode | None,
) -> bool:
    """Enforce exact v0.1.0 earlier-source pin for reused-v0.1.0 releases; return strict flag."""
    if checkout_version not in REUSED_V010_RESULTS_VERSIONS:
        return False
    if earlier_public_source_revision != V010_PUBLIC_COMMIT:
        raise ValueError(
            f"Kamerton {checkout_version} results require earlier_public_source_revision="
            f"{V010_PUBLIC_COMMIT}"
        )
    if (
        earlier_released_code is None
        or earlier_released_code.revision != V010_PUBLIC_COMMIT
        or earlier_released_code.tree != V010_PUBLIC_TREE
    ):
        raise ValueError(
            f"Kamerton {checkout_version} earlier public source commit must match pinned tree "
            f"{V010_PUBLIC_TREE}"
        )
    return True


JULIA_REACTANT_CPU_V010_LIBRARY_NOTE = (
    "This row was measured with the ROCm build of Reactant's library. "
    "The engine's build rule asks for the CPU-only build, which Kamerton loads since v0.1.1, "
    "so a rerun with v0.1.1 or later uses a different build of that library than this measurement."
)


def _measured_on_version_target(
    earlier_released_code: ReleasedCode | None,
    measured_revisions: tuple[str | None, ...],
    *,
    strict_reused_v010_only: bool = False,
) -> tuple[str, str] | None:
    if strict_reused_v010_only:
        if (
            earlier_released_code is None
            or earlier_released_code.revision != V010_PUBLIC_COMMIT
            or not measured_revisions
            or any(revision != V010_PUBLIC_COMMIT for revision in measured_revisions)
        ):
            raise ValueError(
                f"Reused-results policy requires the v{V010_PUBLIC_VERSION} "
                "measurement notice for every measured row"
            )
        return V010_PUBLIC_VERSION, V010_PUBLIC_COMMIT
    if earlier_released_code is None or not measured_revisions:
        return None
    if any(revision != earlier_released_code.revision for revision in measured_revisions):
        return None
    raw_version = earlier_released_code.read_file("VERSION")
    if raw_version is None:
        raise ValueError(
            f"earlier public source commit {earlier_released_code.revision} lacks VERSION"
        )
    return raw_version.decode("ascii").strip(), earlier_released_code.revision


def measured_on_version_notice(
    earlier_released_code: ReleasedCode | None,
    measured_revisions: tuple[str | None, ...],
    *,
    strict_reused_v010_only: bool = False,
) -> str | None:
    """Return a visible banner when rows were measured on an earlier released Kamerton version."""
    target = _measured_on_version_target(
        earlier_released_code,
        measured_revisions,
        strict_reused_v010_only=strict_reused_v010_only,
    )
    if target is None:
        return None
    version, revision = target
    return f"These benchmark results were measured on Kamerton v{version} (commit `{revision}`)."


def run_times_measured_on_version_notice(
    earlier_released_code: ReleasedCode | None,
    measured_revisions: tuple[str | None, ...],
    *,
    strict_reused_v010_only: bool = False,
) -> str | None:
    target = _measured_on_version_target(
        earlier_released_code,
        measured_revisions,
        strict_reused_v010_only=strict_reused_v010_only,
    )
    if target is None:
        return None
    version, revision = target
    return f"These run times were measured on Kamerton v{version} (commit `{revision}`)."


def reused_v010_row_note(
    *,
    engine_id: str,
    backend_id: str,
    target: str,
    status: str,
    strict_reused_v010_only: bool,
) -> str | None:
    if (
        strict_reused_v010_only
        and status == "preview"
        and engine_id == "julia"
        and backend_id == "reactant_xla"
        and target == "CPU"
    ):
        return JULIA_REACTANT_CPU_V010_LIBRARY_NOTE
    return None
