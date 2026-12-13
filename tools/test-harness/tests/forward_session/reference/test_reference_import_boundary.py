"""The harness imports without the canonical witnesses package until an answer is named."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[5]
# The modules every run loads, and the check every published result loads after publication.
_RUN_MODULES = (
    "kamerton_benchmark.cli",
    "kamerton_benchmark.measurement.measurement_execution",
    "kamerton_benchmark.forward_session.reference_check",
    "kamerton_benchmark.forward_session.reference_agreement",
)
_PROBE = """
import importlib, importlib.util, json, sys
witnesses_on_path = importlib.util.find_spec("witnesses") is not None
for name in sys.argv[1:]:
    importlib.import_module(name)
print(json.dumps([witnesses_on_path, "witnesses" in sys.modules]))
"""


def test_should_import_run_and_check_modules_when_witnesses_are_not_on_the_path(
    tmp_path: Path,
) -> None:
    # Given: a fresh interpreter whose path has the canonical package but not canonical-reference/.
    path = os.pathsep.join(
        str(_ROOT / part)
        for part in ("tools/quality/src", "tools/test-harness/src", "canonical-reference/src")
    )
    environment = {**os.environ, "PYTHONPATH": path, "PYTHONNOUSERSITE": "1"}
    # When: the command line, the measurement path and the post-publication check are imported.
    completed = subprocess.run(
        [sys.executable, "-W", "error", "-c", _PROBE, *_RUN_MODULES],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    # Then: every import succeeds, and none of them loads the witnesses package.
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == [False, False]
