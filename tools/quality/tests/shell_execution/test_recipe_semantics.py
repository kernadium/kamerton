"""External action identities, no-shell execution and the contributor CI trust boundary."""

import json
import re
import shlex
import subprocess
import tomllib
from pathlib import Path

import pytest
from kamerton_build import execution, gpu_routing
from kamerton_build.registry import BuildError, Registry
from kamerton_quality.shell_tripwire import audit_shell_execution

from tools.quality.tests.native_toolchains.fixture_host_support import fixture_executable

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_QUALITY_JOB_COUNT = 2
_NPM_LOCK_VERSION = 3
_REQUIRED_NPM_LOCK_COUNT = 2
_SHA1_PIN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}\Z")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}\Z")
_EXACT_SEMVER = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+\Z")
_WORKFLOW_TELEMETRY_ENV = (
    'DOTNET_CLI_TELEMETRY_OPTOUT: "1"',
    'DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE: "true"',
    'DOTNET_SDK_VULNERABILITY_CHECK_DISABLE: "true"',
    'ORT_DISABLE_TELEMETRY: "1"',
    'MODULAR_TELEMETRY_ENABLED: "false"',
    'MAX_SERVE_DISABLE_TELEMETRY: "1"',
    'JULIA_PKG_SERVER: ""',
    'npm_config_update_notifier: "false"',
    'PIP_DISABLE_PIP_VERSION_CHECK: "1"',
)


@pytest.mark.parametrize(
    "include_canonical",
    (pytest.param(True, id="actual-recipe"), pytest.param(False, id="missing-canonical-path")),
)
def test_should_import_current_canonical_owner_when_the_root_test_recipe_is_expanded(
    include_canonical: bool,
) -> None:
    # Given: the actual root test recipe and a negative control dropping only its canonical path.
    environment = execution.environment(root=_REPOSITORY_ROOT)
    expanded = subprocess.run(
        [
            str(fixture_executable("make", repository_root=_REPOSITORY_ROOT)),
            "--dry-run",
            "--no-print-directory",
            "test",
        ],
        cwd=_REPOSITORY_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    command = shlex.split(expanded.stdout.strip())
    while "=" in command[0]:
        name, value = command.pop(0).split("=", 1)
        environment[name] = value
    if not include_canonical:
        environment["PYTHONPATH"] = ":".join(
            path
            for path in environment["PYTHONPATH"].split(":")
            if path != "canonical-reference/src"
        )
    # When: the real recipe's interpreter/environment imports a real collection-time dependency.
    imported = subprocess.run(
        [
            command[0],
            "-c",
            "import kamerton_quality.docs_site.explorations as view; print(view.__file__)",
        ],
        cwd=_REPOSITORY_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    # Then: current source is found, and removing its path reproduces the original import failure.
    if include_canonical:
        assert imported.returncode == 0, imported.stderr
        assert Path(imported.stdout.strip()).resolve() == (
            _REPOSITORY_ROOT / "tools/quality/src/kamerton_quality/docs_site/explorations.py"
        )
    else:
        assert imported.returncode != 0 and "kamerton_canonical" in imported.stderr


def test_should_accept_current_commands_when_registered_shell_recipes_are_audited(
    tmp_path: Path,
) -> None:
    # Given: the actual current recipe files, independently of generated frontdoor publication.
    for name in ("Makefile", ".github/workflows/quality.yml", ".github/workflows/pages.yml"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_REPOSITORY_ROOT / name).read_bytes())
    # When: the shell audit checks action identities, not a copy of recipe wording.
    findings = audit_shell_execution(tmp_path, ())
    # Then: both workflows and the Makefile remain admitted together.
    assert findings == ()


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param("Makefile", id="makefile-comment"),
        pytest.param(".github/workflows/quality.yml", id="workflow-comment"),
    ],
)
def test_should_allow_comment_edits_when_registered_shell_commands_remain_identical(
    tmp_path: Path, relative: str
) -> None:
    # Given: exact current recipe fixtures, then a comment-only byte mutation.
    for name in ("Makefile", ".github/workflows/quality.yml", ".github/workflows/pages.yml"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((_REPOSITORY_ROOT / name).read_bytes())
    target = tmp_path / relative
    target.write_bytes(target.read_bytes() + b"\n# unregistered byte change\n")
    # When: comments change without changing any executable command or action.
    findings = audit_shell_execution(tmp_path, ())
    # Then: prose does not require another repository file's fingerprint to be updated.
    assert findings == ()


@pytest.mark.parametrize(
    ("relative", "original", "replacement"),
    (
        pytest.param(
            "Makefile",
            "./kamerton setup --family python",
            "./kamerton doctor --family python",
            id="make-command",
        ),
        pytest.param(
            ".github/workflows/quality.yml",
            "run: make lint",
            'run: make lint COMPARISON_REF="$COMPARISON_REF"',
            id="workflow-command",
        ),
    ),
)
def test_should_allow_recipe_changes_when_they_do_not_change_external_action_identity(
    tmp_path: Path, relative: str, original: str, replacement: str
) -> None:
    # Given: one real recipe with a legitimate command or option change.
    source = (_REPOSITORY_ROOT / relative).read_text(encoding="utf-8")
    assert source.count(original) == 1
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.replace(original, replacement), encoding="utf-8")
    if relative.endswith(".yml"):
        _copy_pages_workflow(target.parent)
    # When: the actual shell checker reads the changed recipe.
    findings = audit_shell_execution(tmp_path, ())
    # Then: ordinary commands do not require a second internal command table to change.
    assert findings == ()


def test_should_keep_pull_request_workflow_fork_safe_when_quality_ci_is_selected() -> None:
    # Given: the contributor pull-request workflow covering quality/docs and hosted CPU engines.
    workflow = (_REPOSITORY_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    active = "\n".join(line for line in workflow.splitlines() if not line.lstrip().startswith("#"))
    quality_job, engine_job = active.split("  engine-cpu:\n", 1)
    runs_on = re.findall(r"^\s*runs-on:\s*(\S+)", active, flags=re.MULTILINE)
    uses_pins = re.findall(r"^\s*-?\s*uses:\s*([^\s#]+)", active, flags=re.MULTILINE)
    checkout_count = sum(pin.startswith("actions/checkout@") for pin in uses_pins)
    # When: top-level triggers, permissions, runner pins, and hosted CPU job commands are inspected.
    has_pull_request_target = "pull_request_target" in active
    has_self_hosted = "self-hosted" in active
    has_write_permission = re.search(r":\s*write\b", active) is not None
    # Then: the workflow stays read-only, secret-free, exact-SHA pinned, and scoped to hosted CPU.
    assert "pull_request:" in active and not has_pull_request_target and not has_self_hosted
    assert "permissions: {}" in active and not has_write_permission
    assert runs_on == ["ubuntu-24.04"] * _QUALITY_JOB_COUNT
    assert uses_pins and all(_SHA1_PIN.fullmatch(pin) for pin in uses_pins)
    assert (
        checkout_count == _QUALITY_JOB_COUNT
        and active.count("persist-credentials: false") == checkout_count
    )
    assert "secrets." not in active and "workflow_dispatch:" not in active
    assert "--quality-only" in quality_job
    assert "inventory-dependencies --repository-root . --check" in quality_job
    assert "COMPARISON_REF: ${{ github.event.pull_request.base.sha }}" in quality_job
    assert "uses: julia-actions/setup-julia@" in engine_job
    assert "--route cpu" in engine_job and "--no-gpu" in engine_job


def test_should_align_workflow_tool_pins_and_telemetry_switches_when_quality_ci_is_checked() -> (
    None
):
    # Given: active workflow lines alongside the repository's Python, Julia, and .NET pin files.
    workflow = (_REPOSITORY_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    active = "\n".join(line for line in workflow.splitlines() if not line.lstrip().startswith("#"))
    python_minor = (_REPOSITORY_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    julia_project = tomllib.loads(
        (_REPOSITORY_ROOT / "src/julia/Kamerton/Project.toml").read_text(encoding="utf-8")
    )
    julia_version = julia_project["compat"]["julia"].removeprefix("=")
    dotnet_sdk = json.loads((_REPOSITORY_ROOT / "global.json").read_text(encoding="utf-8"))["sdk"]
    # When: workflow toolchain pins and environment opt-out switches are parsed.
    python_pins = re.findall(r'python-version:\s*"([^"]+)"', active)
    julia_pins = re.findall(r'^\s*version:\s*"([^"]+)"', active, flags=re.MULTILINE)
    # Then: every toolchain pin is exact, matches its repository lock, and keeps telemetry off.
    assert len(python_pins) == _QUALITY_JOB_COUNT
    assert all(
        _EXACT_SEMVER.fullmatch(pin) and pin.startswith(f"{python_minor}.") for pin in python_pins
    )
    assert active.count('cache: ""') == len(python_pins)
    assert julia_pins == [julia_version] and _EXACT_SEMVER.fullmatch(julia_version)
    assert "global-json-file: global.json" in active and "dotnet-version:" not in active
    assert "cache: false" in active
    assert dotnet_sdk["rollForward"] == "disable" and dotnet_sdk["allowPrerelease"] is False
    assert _EXACT_SEMVER.fullmatch(dotnet_sdk["version"])
    assert all(setting in active for setting in _WORKFLOW_TELEMETRY_ENV)


def test_should_limit_hosted_cpu_matrix_to_registered_cpu_routes_when_quality_ci_is_checked() -> (
    None
):
    # Given: the hosted CPU engine matrix from quality.yml and the live component registry.
    workflow = (_REPOSITORY_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    active = "\n".join(line for line in workflow.splitlines() if not line.lstrip().startswith("#"))
    matrix_section = active.split("        engine:\n", 1)[1].split("    steps:\n", 1)[0]
    matrix_engines = re.findall(r"^\s*-\s+([a-z0-9_]+)\s*$", matrix_section, flags=re.MULTILINE)
    registered_ids = {
        entry["engine_id"]
        for entry in json.loads(
            (_REPOSITORY_ROOT / "spec/engines.json").read_text(encoding="utf-8")
        )["engines"]
    }
    registry = Registry.load(_REPOSITORY_ROOT)
    # When: each matrix engine is validated for --route cpu alongside a GPU-only negative control.
    routed_gate_counts: dict[str, int] = {}
    for engine in matrix_engines:
        rows = registry.select(None, engine)
        gpu_routing.require_route(rows, "cpu")
        gates = gpu_routing.routed_gates(rows[0]["gates"], rows[0].get("development"), "cpu")
        routed_gate_counts[engine] = sum(len(commands) for commands in gates.values())
    # Then: every matrix engine is registered with live CPU gates, and unsplit GPU engines refuse.
    assert matrix_engines and set(matrix_engines).issubset(registered_ids)
    assert all(count > 0 for count in routed_gate_counts.values())
    with pytest.raises(BuildError, match="mixed scope, not cpu"):
        gpu_routing.require_route(registry.select(None, "cpp_hip"), "cpu")


def test_should_pin_duplication_and_node_tool_locks_when_bootstrap_runs_in_ci() -> None:
    # Given: the quality bootstrap script and all committed npm and PMD tool locks.
    bootstrap = (_REPOSITORY_ROOT / "tools/quality/src/kamerton_quality/bootstrap.py").read_text(
        encoding="utf-8"
    )
    pmd_lock = json.loads(
        (_REPOSITORY_ROOT / "requirements/duplication-tools/pmd.lock.json").read_text(
            encoding="utf-8"
        )
    )
    npm_locks = sorted((_REPOSITORY_ROOT / "requirements").rglob("package-lock.json"))
    # When: bootstrap tool-setup invocations and every lock entry's digest/source are checked.
    missing_digests: list[tuple[str, str]] = []
    for lock_path in npm_locks:
        lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
        assert lock_doc["lockfileVersion"] == _NPM_LOCK_VERSION
        packages = {location: entry for location, entry in lock_doc["packages"].items() if location}
        assert packages
        for key, entry in packages.items():
            integrity = str(entry.get("integrity", ""))
            resolved = str(entry.get("resolved", ""))
            if not integrity.startswith("sha512-") or not resolved.startswith(
                "https://registry.npmjs.org/"
            ):
                missing_digests.append((lock_path.relative_to(_REPOSITORY_ROOT).as_posix(), key))
    # Then: CI bootstrap installs only digest-locked PMD and npm tools from pinned manifests.
    assert "duplication_rules/duplication_tools.py" in bootstrap
    assert "docs_site/node_tools.py" in bootstrap
    assert _EXACT_SEMVER.fullmatch(pmd_lock["version"])
    assert _SHA256_HEX.fullmatch(pmd_lock["sha256"]) and pmd_lock["byte_count"] > 0
    assert pmd_lock["url"].startswith("https://github.com/pmd/pmd/releases/download/")
    assert len(npm_locks) >= _REQUIRED_NPM_LOCK_COUNT and missing_digests == []


@pytest.mark.parametrize(
    "action",
    ("actions/checkout@v4", "actions/checkout", "unregistered/action@" + "a" * 40),
    ids=("floating-version", "unversioned", "unknown-pinned-action"),
)
def test_should_refuse_extra_action_identities_when_all_required_original_pins_remain(
    tmp_path: Path, action: str
) -> None:
    # Given: all licensed action pins remain, plus one extra unsupported identity.
    source = (_REPOSITORY_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    path = tmp_path / ".github/workflows/quality.yml"
    path.parent.mkdir(parents=True)
    path.write_text(source.replace("    steps:\n", f"    steps:\n      - uses: {action}\n", 1))
    _copy_pages_workflow(path.parent)
    # When: the actual semantic shell-action allowlist sees the superset, not just missing pins.
    findings = audit_shell_execution(tmp_path, ())
    # Then: a subset-only pin check cannot admit an unknown/floating action.
    assert [finding.rule_id for finding in findings] == ["SHELL_WORKFLOW_ACTION"]


def test_should_refuse_a_missing_pin_when_another_exact_action_is_duplicated(
    tmp_path: Path,
) -> None:
    # Given: a required action is removed while an existing exact identity is repeated.
    source = (_REPOSITORY_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    actions = [line.split("uses:", 1)[1].strip() for line in source.splitlines() if "uses:" in line]
    missing = next(action for action in actions if action.startswith("actions/setup-dotnet@"))
    duplicate = next(action for action in actions if action.startswith("actions/checkout@"))
    path = tmp_path / ".github/workflows/quality.yml"
    path.parent.mkdir(parents=True)
    path.write_text(source.replace(missing, duplicate))
    _copy_pages_workflow(path.parent)
    # When: the actual action set is compared to the complete required identity set.
    findings = audit_shell_execution(tmp_path, ())
    # Then: allowing repeated exact uses never excuses a missing original action.
    assert [finding.rule_id for finding in findings] == ["SHELL_WORKFLOW_ACTION"]


@pytest.mark.parametrize(
    "source",
    (
        "import os as backend\nbackend.system('command')\n",
        "from os import popen as launch\nlaunch('command')\n",
        "import subprocess\nsubprocess.run([], shell=True)\n",
    ),
    ids=("os-system-alias", "os-popen-alias", "subprocess-shell"),
)
def test_should_refuse_shell_execution_when_python_invocation_bypasses_argv(
    tmp_path: Path, source: str
) -> None:
    # Given: an actual Python invocation of a shell, not harmless recipe rewording.
    path = tmp_path / "control.py"
    path.write_text(source, encoding="utf-8")
    # When: the remaining execution check audits that source.
    findings = audit_shell_execution(tmp_path, (path,))
    # Then: removing internal command pins never permits Python shell execution.
    assert [finding.rule_id for finding in findings] == ["SHELL_PYTHON_FORBIDDEN"]


def _copy_pages_workflow(folder: Path) -> None:
    source = (_REPOSITORY_ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    (folder / "pages.yml").write_text(source, encoding="utf-8")


def _split_workflows(root: Path, second_file_action: str | None = None) -> Path:
    """The real workflow with its setup-dotnet step moved into a second workflow file."""
    source = (_REPOSITORY_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    moved = next(
        line for line in source.splitlines() if "uses: actions/setup-dotnet@" in line
    ).strip()
    folder = root / ".github/workflows"
    folder.mkdir(parents=True)
    (folder / "quality.yml").write_text(source.replace(moved, "- run: true"))
    _copy_pages_workflow(folder)
    extra = f"      - uses: {second_file_action}\n" if second_file_action else ""
    second = folder / "pages.yaml"
    second.write_text(f"jobs:\n  pages:\n    steps:\n      {moved} # v4\n{extra}")
    return second


def test_should_read_every_workflow_file_when_action_identities_are_checked(
    tmp_path: Path,
) -> None:
    # Given: the reviewed actions split over two workflow files, one pin with a version comment
    _split_workflows(tmp_path)
    # When: the shell checker reads the workflow folder
    findings = audit_shell_execution(tmp_path, ())
    # Then: together the files use exactly the reviewed actions, so nothing is reported
    assert findings == ()


def test_should_report_the_second_file_when_it_uses_an_unlisted_action(tmp_path: Path) -> None:
    # Given: a second workflow file that also uses an unlisted action on its fifth line
    second = _split_workflows(tmp_path, "unregistered/action@" + "a" * 40)
    # When: the shell checker reads the workflow folder
    findings = audit_shell_execution(tmp_path, ())
    # Then: the unlisted action is reported where it is used
    assert [(finding.path, finding.line_number, finding.rule_id) for finding in findings] == [
        (second, 5, "SHELL_WORKFLOW_ACTION")
    ]
