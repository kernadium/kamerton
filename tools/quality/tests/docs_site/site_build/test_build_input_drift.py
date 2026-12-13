"""The production documentation builder must not stage output from drifting inputs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
from kamerton_quality.docs_site import build
from kamerton_quality.docs_site.assets import StaticAssets
from kamerton_quality.docs_site.facts.engine_catalog import EngineCatalog
from kamerton_quality.docs_site.output import write_site
from kamerton_quality.docs_site.results import ResultsPin
from kamerton_quality.docs_site.scripts import ScriptPlan

from tools.quality.tests.docs_site.build_test_support import create_docs_repository, wrote_nothing
from tools.quality.tests.docs_site.results_test_support import stage_cli_docs_release_fixture


def _mutate_after_render(monkeypatch: pytest.MonkeyPatch, mutate: Callable[[], None]) -> None:
    render = build._render_documents

    def render_then_mutate(
        source: Path,
        site: build._Site,
        catalog: EngineCatalog,
        static: StaticAssets,
        plan: ScriptPlan,
    ) -> dict[str, str]:
        documents = render(source, site, catalog, static, plan)
        mutate()
        return documents

    monkeypatch.setattr(build, "_render_documents", render_then_mutate)


@pytest.mark.parametrize(
    "changed",
    ("input-bytes", "input-membership", "builder"),
    ids=("changed-input-bytes", "added-input", "changed-builder-bytes"),
)
def test_should_refuse_output_when_inputs_drift_during_rendering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: Literal["input-bytes", "input-membership", "builder"],
) -> None:
    # Given: an isolated build whose input or builder source changes after document rendering.
    repository = create_docs_repository(tmp_path)
    if changed == "builder":
        # The real digest function reads an isolated builder source; no project source is edited.
        target = tmp_path / "builder" / "build.py"
        target.parent.mkdir()
        target.write_bytes(Path(build.__file__).read_bytes())
        monkeypatch.setattr(build, "__file__", str(target))
    elif changed == "input-bytes":
        target = repository / "LICENSE"
    else:
        target = repository / "tools/docs-site/data/added-during-build.json"
        assert not target.exists()

    def change_input() -> None:
        with target.open("ab") as stream:
            stream.write(b"\n")

    _mutate_after_render(monkeypatch, change_input)
    # When: the production writer renders a site from those inputs.
    # Then: the identity check refuses the build before any output is staged.
    with pytest.raises(ValueError, match=r"^documentation inputs changed during build$"):
        write_site(repository, Path("build/docs-site"))
    assert wrote_nothing(repository)


@pytest.mark.parametrize("invalid", ("symlink", "directory"), ids=("symlink", "directory"))
def test_should_refuse_hardware_limits_when_path_is_not_a_regular_file(
    tmp_path: Path, invalid: Literal["symlink", "directory"]
) -> None:
    # Given: a directory or a symlink at the path named for results hardware limits.
    path = tmp_path / "limits"
    if invalid == "symlink":
        regular = tmp_path / "regular.json"
        regular.write_text("{}", encoding="utf-8")
        path.symlink_to(regular)
    else:
        path.mkdir()
    # When: the builder tries to bind the hardware-limits digest.
    # Then: it refuses the nonregular path.
    with pytest.raises(ValueError, match=r"^results hardware limits must be a regular file$"):
        build._regular_file_digest(path, "results hardware limits")


def test_should_refuse_output_when_hardware_limits_drift_during_rendering(
    tmp_path: Path, checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a pinned results checkout whose hardware-limits bytes change after rendering.
    repository, data, source = stage_cli_docs_release_fixture(tmp_path, checkout)
    assert data.hardware_limits_path is not None
    pin = ResultsPin(
        checkout,
        data.revision,
        source.revision,
        hardware_limits_path=data.hardware_limits_path,
    )
    limits_path = data.hardware_limits_path
    original = limits_path.read_bytes()

    def change_limits() -> None:
        limits_path.write_bytes(original + b"\n")

    _mutate_after_render(monkeypatch, change_limits)
    # When: the production writer builds the site from pinned results.
    # Then: it detects the changed hardware-limits file and stages no output.
    with pytest.raises(ValueError, match=r"^documentation inputs changed during build$"):
        write_site(repository, Path("build/docs-site"), pin)
    assert limits_path.read_bytes() == original + b"\n"
    assert wrote_nothing(repository)
