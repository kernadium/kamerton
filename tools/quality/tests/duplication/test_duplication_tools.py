"""Local tool bootstrap must authenticate bytes and refuse unsafe retained assets."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from kamerton_quality import CoverageError, RegistryError
from kamerton_quality.duplication_rules import duplication_tools


def test_should_reject_archive_when_retained_pmd_bytes_change(tmp_path: Path) -> None:
    # Given: Retained bytes no longer match the declared pinned archive.
    path = tmp_path / "pmd.zip"
    original = b"pinned archive"
    path.write_bytes(original + b"changed")
    lock = {"byte_count": len(original), "sha256": hashlib.sha256(original).hexdigest()}
    # When: Archive authentication checks byte count and SHA-256.
    with pytest.raises(RuntimeError, match="digest or byte count"):
        # Then: Version-like metadata cannot substitute for the pinned archive bytes.
        duplication_tools._verify_archive(path, lock)


def test_should_reject_archive_when_member_escapes_pinned_distribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A digest-authenticated fixture archive contains a traversal member.
    filename = "fixture.zip"
    path = tmp_path / filename
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr(zipfile.ZipInfo("../escaped"), "fixture")
    payload = path.read_bytes()
    lock = {
        "filename": filename,
        "byte_count": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    monkeypatch.setattr(duplication_tools, "_pmd_lock", lambda _root: lock)
    # When: The local bootstrap attempts to extract the distribution.
    with pytest.raises(RuntimeError, match="escapes its pinned distribution"):
        # Then: Safe extraction rejects traversal even when the test archive digest matches.
        duplication_tools._install_pmd(tmp_path, tmp_path)


def test_should_reject_tool_lock_when_json_key_is_duplicated(tmp_path: Path) -> None:
    # Given: A tool lock repeats the version field with conflicting values.
    path = tmp_path / "lock.json"
    path.write_text('{"version":"pinned","version":"floating"}', encoding="utf-8")
    # When: Existing local pin parsing reads the ambiguous JSON.
    with pytest.raises(RuntimeError, match="duplicate tool-lock"):
        # Then: Duplicate fields fail closed rather than selecting the last value.
        duplication_tools._object(path)


def test_should_require_container_decision_when_java_or_node_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The required native runtime is not installed in the container.
    monkeypatch.setattr(
        "kamerton_quality.duplication_rules.duplication_tools.shutil.which", lambda _name: None
    )
    # When: The ordinary repository-local tool bootstrap checks readiness.
    with pytest.raises(RuntimeError, match="install Java and Node in the container environment"):
        # Then: It does not install a substitute runtime or mutate the container.
        duplication_tools.bootstrap_tools(tmp_path)


def test_should_pin_every_npm_package_when_current_jscpd_lock_is_read() -> None:
    # Given: The exact checked-in current jscpd npm closure.
    root = Path(__file__).resolve().parents[4]
    lock = json.loads((root / "requirements/duplication-tools/package-lock.json").read_bytes())
    packages = [record for name, record in lock["packages"].items() if name]
    # When: The selected npm closure is inspected.
    versions = {record["version"] for record in packages}
    # Then: Every executable package is version- and integrity-pinned without install scripts.
    assert versions == {duplication_tools.JSCPD_VERSION}
    assert all(record["integrity"].startswith("sha512-") for record in packages)
    assert not any(record.get("hasInstallScript") for record in packages)


def _java_receipt(root: Path) -> Path:
    host = root / "java"
    payload = b"resolved native host fixture"
    host.write_bytes(payload)
    host.chmod(0o755)
    (root / "java-host.json").write_text(
        json.dumps(
            {
                "schema": "duplication-java-host/v1",
                "java_executable": str(host),
                "byte_count": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    return host


def test_should_select_java_when_resolved_host_matches_local_receipt(tmp_path: Path) -> None:
    # Given: A canonical executable with its exact local byte identity.
    host = _java_receipt(tmp_path)
    # When: The closed-child tool selection authenticates the locator.
    selected = duplication_tools._java_host(tmp_path)
    # Then: Selection uses the exact absolute host, without PATH lookup.
    assert selected == host


@pytest.mark.parametrize(
    "mutation",
    ("bytes", "symlink", "relative", "schema"),
    ids=("changed-host-bytes", "symlink-host", "relative-host", "changed-schema"),
)
def test_should_reject_java_when_bound_host_or_locator_changes(
    tmp_path: Path, mutation: str
) -> None:
    # Given: A previously valid receipt whose host or locator is altered.
    host = _java_receipt(tmp_path)
    receipt_path = tmp_path / "java-host.json"
    receipt = json.loads(receipt_path.read_bytes())
    if mutation == "bytes":
        host.write_bytes(b"substituted host")
    elif mutation == "symlink":
        alias = tmp_path / "alias"
        alias.symlink_to(host)
        receipt["java_executable"] = str(alias)
    elif mutation == "relative":
        receipt["java_executable"] = "java"
    else:
        receipt["schema"] = "different/v1"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    # When: Selection authenticates the actual host and strict receipt schema.
    with pytest.raises(RuntimeError, match="Java"):
        # Then: No PATH fallback or changed executable is admitted.
        duplication_tools._java_host(tmp_path)


def _pmd_jars(root: Path) -> tuple[Path, Path]:
    library = root / f"pmd-bin-{duplication_tools.PMD_VERSION}/lib"
    library.mkdir(parents=True)
    jars = (library / "cli.jar", library / "language.jar")
    archive = root / f"pmd-dist-{duplication_tools.PMD_VERSION}-bin.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for jar in jars:
            jar.write_bytes(jar.name.encode("utf-8"))
            bundle.writestr(zipfile.ZipInfo(str(jar.relative_to(root))), jar.read_bytes())
    return jars


def test_should_invoke_official_cli_when_distribution_jars_match_archive(tmp_path: Path) -> None:
    # Given: Only byte-authenticated jars from the pinned distribution.
    jars = _pmd_jars(tmp_path)
    host = _java_receipt(tmp_path)
    # When: The wrapper binds the official PMD main class to its exact classpath.
    command = duplication_tools._pmd_command(tmp_path, host)
    # Then: No shell launcher, wildcard classpath or alternate Java implementation is used.
    assert command == (
        str(host),
        "-cp",
        os.pathsep.join(str(jar) for jar in jars),
        "net.sourceforge.pmd.cli.PmdCli",
    )


def test_should_reject_cli_when_extracted_distribution_jar_changes(tmp_path: Path) -> None:
    # Given: A retained jar whose bytes differ from the authenticated archive.
    jars = _pmd_jars(tmp_path)
    jars[0].write_bytes(b"changed jar")
    # When: The official CLI classpath is selected.
    with pytest.raises(RuntimeError, match="jar bytes differ"):
        # Then: Changed distribution bytes cannot be executed under the pinned tool identity.
        duplication_tools._pmd_command(tmp_path, tmp_path / "java")


def _clean_python_environment() -> dict[str, str]:
    return {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}


@pytest.mark.parametrize(
    ("relative_script", "expected_option"),
    (
        ("tools/quality/src/kamerton_build/entry.py", "--version"),
        ("tools/quality/src/kamerton_quality/bootstrap.py", "--repository-root"),
        (
            "tools/quality/src/kamerton_quality/duplication_rules/duplication_tools.py",
            "--repository-root",
        ),
    ),
    ids=("entry", "bootstrap", "duplication-tools"),
)
def test_should_run_standalone_bootstrap_scripts_when_pythonpath_is_empty(
    relative_script: str, expected_option: str
) -> None:
    # Given: A clean environment without PYTHONPATH or tools/test-harness/src.
    root = Path(__file__).resolve().parents[4]
    # When: A standalone frontdoor or bootstrap script is executed directly.
    result = subprocess.run(
        (sys.executable, str(root / relative_script), "--help"),
        cwd=root,
        env=_clean_python_environment(),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=30,
    )
    # Then: The script prints its CLI help cleanly without importing kamerton_smoke.
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert expected_option in result.stdout


def test_should_validate_tool_locks_when_duplication_tools_runs_without_pythonpath(
    tmp_path: Path,
) -> None:
    # Given: Valid and malformed lock files plus a clean environment lacking PYTHONPATH.
    root = Path(__file__).resolve().parents[4]
    script = root / "tools/quality/src/kamerton_quality/duplication_rules/duplication_tools.py"
    valid = tmp_path / "valid.json"
    duplicate = tmp_path / "duplicate.json"
    nonfinite = tmp_path / "nonfinite.json"
    array = tmp_path / "array.json"
    valid.write_text('{"version": "pinned"}', encoding="utf-8")
    duplicate.write_text('{"version": "a", "version": "b"}', encoding="utf-8")
    nonfinite.write_text('{"count": NaN}', encoding="utf-8")
    array.write_text("[]", encoding="utf-8")
    probe = """
import importlib, importlib.util, sys
from pathlib import Path
assert importlib.util.find_spec("kamerton_smoke") is None
script, valid, duplicate, nonfinite, array = (Path(arg) for arg in sys.argv[1:])
spec = importlib.util.spec_from_file_location("standalone_duplication_tools", script)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert "kamerton_smoke" not in sys.modules
assert "kamerton_quality" not in sys.modules
assert module._object(valid) == {"version": "pinned"}
strict_json = importlib.import_module("kamerton_build.strict_json")
assert strict_json.load_unique_json(valid) == {"version": "pinned"}
for path, expected in (
    (duplicate, "duplicate tool-lock"),
    (nonfinite, "invalid tool lock"),
    (array, "tool lock must be an object"),
):
    try:
        module._object(path)
    except RuntimeError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError(f"expected RuntimeError for {path}")
"""
    # When: duplication_tools is loaded as a standalone script without PYTHONPATH.
    result = subprocess.run(
        (
            sys.executable,
            "-c",
            probe,
            str(script),
            str(valid),
            str(duplicate),
            str(nonfinite),
            str(array),
        ),
        cwd=root,
        env=_clean_python_environment(),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=30,
    )
    # Then: Strict JSON parsing succeeds and rejects malformed locks without kamerton_smoke.
    assert result.returncode == 0, result.stderr


def test_should_keep_package_errors_when_strict_json_moves_to_build_package() -> None:
    # Given: The top-level error exports of kamerton_quality.
    # When: CoverageError and RegistryError are imported from kamerton_quality.
    # Then: Both package-level exception exports remain intact.
    assert issubclass(CoverageError, Exception)
    assert issubclass(RegistryError, Exception)
