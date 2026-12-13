"""Small fresh-interpreter control for the existing package's pure identity import seam."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS


def test_should_import_only_pure_source_modules_when_the_builder_is_used_without_cli() -> None:
    # Given: the existing source-tree builder must not initialize execution or third-party packages.
    source = Path(__file__).resolve().parents[2] / "src"
    program = (
        "import sys\n"
        f"sys.path.insert(0, {str(source)!r})\n"
        "import kamerton_smoke.source_inputs\n"
        "expected = {'kamerton_smoke', 'kamerton_smoke.source_inputs', "
        "'kamerton_smoke.input_ownership', 'kamerton_smoke.process', 'kamerton_smoke.envelope'}\n"
        "actual = {name for name in sys.modules if name.startswith('kamerton_')}\n"
        "assert actual == expected, actual\n"
        "print('pure source import: exact five project modules')\n"
    )
    # When: a fresh isolated Python imports the single builder without site packages or device code.
    result = subprocess.run(
        (sys.executable, "-I", "-S", "-c", program),
        capture_output=True,
        text=True,
        check=False,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
    )
    # Then: its read set hides no CLI, runner, verifier, canonical or quality transitive import.
    assert result.returncode == 0, result.stderr
    assert result.stdout == "pure source import: exact five project modules\n"
