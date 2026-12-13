"""Relative-root and subprocess isolation controls for reference-answer mutation probes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest
from kamerton_quality.checker_controls import checker_mutations, reference_answer_mutations
from kamerton_quality.gate_registry import RegistryError

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def test_should_fire_every_reference_answer_mutation_when_fixture_root_is_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A relative working directory and all registered reference-answer mutations.
    mutation_ids = sorted(reference_answer_mutations.MUTATION_IDS)
    monkeypatch.chdir(tmp_path)
    # When: Each mutation runs with a relative fixture root under the working directory.
    observed = [
        reference_answer_mutations.run_mutation(
            _REPOSITORY_ROOT, mutation_id, Path("relative-fixtures") / mutation_id.lower()
        )
        for mutation_id in mutation_ids
    ]
    # Then: Every mutation fires cleanly without mistaking the relative path for a symlink.
    assert observed == mutation_ids


def test_should_fire_reference_answer_subprocess_probe_when_paths_are_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A poisoned parent PYTHONPATH and relative repository and fixture paths.
    mutation_ids = sorted(reference_answer_mutations.MUTATION_IDS)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "wrong-checkout"))
    relative_repo = os.path.relpath(_REPOSITORY_ROOT, tmp_path)
    environment = checker_mutations.probe_environment(_REPOSITORY_ROOT)
    # When: Each registered reference-answer mutation runs through the real CLI subprocess probe.
    observations: list[tuple[int, str]] = []
    for mutation_id in mutation_ids:
        relative_fixture = Path("probe-fixtures") / mutation_id.lower()
        completed = subprocess.run(
            (
                sys.executable,
                "-m",
                "kamerton_quality",
                "mutation-probe",
                "--repository-root",
                relative_repo,
                "--mutation-id",
                mutation_id,
                "--fixture-root",
                relative_fixture.as_posix(),
            ),
            cwd=tmp_path,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            shell=False,
            timeout=120,
        )
        observations.append((completed.returncode, completed.stderr))
    # Then: Every subprocess probe exits 1 and prints only its own mutation identifier on stderr.
    assert observations == [(1, f"{mutation_id}\n") for mutation_id in mutation_ids]


def test_should_build_subprocess_pythonpath_from_repository_root_when_running_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: An isolated target repository root and an unrelated parent PYTHONPATH.
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "unrelated"))
    captured: dict[str, object] = {}

    def fake_run(argv: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["argv"] = tuple(argv)
        captured["cwd"] = kwargs["cwd"]
        captured["env"] = dict(cast(Mapping[str, str], kwargs["env"]))
        captured["flags"] = (
            kwargs["check"],
            kwargs["capture_output"],
            kwargs["text"],
            kwargs["shell"],
        )
        return subprocess.CompletedProcess(list(argv), 1, "", "REF_ANSWER_DIRECTORY\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    # When: The subprocess mutation launcher executes for the target repository root.
    observed = checker_mutations.run_mutation_subprocess(tmp_path, "REF_ANSWER_DIRECTORY")
    # Then: PYTHONPATH resolves the target checkout roots and argv passes relative probe paths.
    resolved = tmp_path.resolve(strict=True)
    expected_pythonpath = os.pathsep.join(
        str(resolved / relative)
        for relative in (
            "canonical-reference/src",
            "canonical-reference",
            "tools/quality/src",
            "tools/test-harness/src",
        )
    )
    recorded_env = cast(dict[str, str], captured["env"])
    assert captured["cwd"] == tmp_path
    assert captured["flags"] == (False, True, True, False)
    assert recorded_env["PYTHONPATH"] == expected_pythonpath
    assert recorded_env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert observed == {
        "argv": [
            ".venv/bin/python",
            "-m",
            "kamerton_quality",
            "mutation-probe",
            "--repository-root",
            ".",
            "--mutation-id",
            "REF_ANSWER_DIRECTORY",
            "--fixture-root",
            "build/quality/mutations/ref_answer_directory",
        ],
        "mutation_id": "REF_ANSWER_DIRECTORY",
        "observed_exit": 1,
        "stderr": "REF_ANSWER_DIRECTORY\n",
    }


def test_should_run_reference_answer_control_without_mutating_sys_path_when_canonical_absent(
    tmp_path: Path,
) -> None:
    # Given: A child interpreter whose PYTHONPATH omits canonical-reference and witnesses.
    minimal_pythonpath = os.pathsep.join(
        str(_REPOSITORY_ROOT / relative)
        for relative in ("tools/quality/src", "tools/test-harness/src")
    )
    program = (
        "import json, sys; from pathlib import Path; "
        "from kamerton_quality.checker_controls.checker_mutations import "
        "run_reference_answer_control; "
        "before = list(sys.path); "
        "result = run_reference_answer_control(Path(sys.argv[1])); "
        "after = list(sys.path); "
        "blocked = {'numpy', 'witnesses', 'kamerton_canonical', 'kamerton_benchmark', "
        "'kamerton_quality.checker_controls.reference_answer_mutations'}; "
        "print(json.dumps({'result': result, 'same_path': before == after, "
        "'loaded': sorted(blocked & sys.modules.keys())}))"
    )
    environment = {
        **os.environ,
        "PYTHONPATH": minimal_pythonpath,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    # When: The control runs against the real checkout and against an empty directory.
    completed = subprocess.run(
        (sys.executable, "-c", program, str(_REPOSITORY_ROOT)),
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        shell=False,
        timeout=120,
    )
    # Then: The real control passes with zero sys.path mutation; the empty root fails closed.
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "result": checker_mutations.REFERENCE_ANSWER_CONTROL_ID,
        "same_path": True,
        "loaded": [],
    }
    with pytest.raises(RegistryError, match="reference-answers clean control failed"):
        checker_mutations.run_reference_answer_control(tmp_path)
