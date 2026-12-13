"""Native configure metadata from the builder's exact declared Git inputs."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from kamerton_smoke.cpp_configure_inputs import capture_configure_inputs
from kamerton_smoke.source_inputs import SourceInputError, project_consumed_versions


def _versions(
    repository: Path, paths: Sequence[str], engine: str
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    layout_path = "spec/cpp-package-layout.json"
    layout_bytes = (repository / layout_path).read_bytes()
    declaration: dict[str, object] = json.loads(layout_bytes)["consumed_inputs"][engine]
    versions = project_consumed_versions(repository, paths, declaration)
    resource = str(declaration["versions_path"])
    payload = (repository / resource).read_bytes()
    # The shared projector has validated this same canonical carrier.
    document: dict[str, dict[str, str]] = json.loads(payload)
    return (
        versions,
        {category: sorted(mapping) for category, mapping in document.items()},
    )


def configured_metadata(repository: Path, paths: Sequence[str], engine: str) -> dict[str, object]:
    """Configure only meaning constants; build-time compiler discovery owns source identity."""
    layout_path = "spec/cpp-package-layout.json"
    if layout_path not in paths:
        raise SourceInputError("native source declaration is not an actual build input")
    versions, known_keys = _versions(repository, paths, engine)
    project_modules: set[str] = set()
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if name is not None and Path(name).is_relative_to(repository):
            project_modules.add(Path(name).relative_to(repository).as_posix())
    return {
        "versions": versions,
        "known_version_keys": known_keys,
        "python_inputs": sorted(project_modules),
    }


if __name__ == "__main__":
    _script, repository, manifest, engine, *configuration = sys.argv
    if configuration:
        build, source, *flags = configuration
        capture_configure_inputs(Path(repository), Path(build), Path(source), flags)
    paths = Path(manifest).read_text(encoding="utf-8").splitlines()
    print(
        json.dumps(
            configured_metadata(Path(repository), paths, engine),
            separators=(",", ":"),
            sort_keys=True,
        )
    )
