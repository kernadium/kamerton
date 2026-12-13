"""The closed .NET global-packages query answers in a fresh .NET home, with nothing on stderr."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from kamerton_quality.coverage_execution import coverage_environment

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_ROOT = Path(__file__).resolve().parents[4]


def test_should_answer_the_global_packages_query_when_the_dotnet_home_is_fresh(
    tmp_path: Path,
) -> None:
    # Given: the registered closed execution policy, the attested dotnet host and a work folder
    # whose .NET home has never run .NET; only the package folder that setup's restore creates
    # is there
    execution = json.loads((_ROOT / "spec/decisions/COV-001.json").read_bytes())["execution"]
    host = coverage_environment.resolve_dotnet_host(
        {"PATH": str(fixture_executable("dotnet").parent)}
    )
    shutil.copyfile(_ROOT / "global.json", tmp_path / "global.json")
    roots = execution["environment"]["allowlist"]["authenticated_roots"]
    home = tmp_path / roots["DOTNET_CLI_HOME"]["repository_relative_path"]
    (home / ".nuget/packages").mkdir(parents=True)
    # When: the activation query runs, the first .NET command in that home
    activated = coverage_environment.activate_dotnet_environment(tmp_path, execution, {}, host)
    # Then: it answers with an absolute package folder instead of failing on first-run text
    assert Path(activated.child["NUGET_PACKAGES"]).is_absolute()
    assert activated.child["DOTNET_NOLOGO"] == "1"
