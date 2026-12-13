"""End-to-end Pages workflow release integration with two-commit history and probe evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_benchmark.hardware_limits.task_limits import DeviceLimits, TaskWork
from kamerton_benchmark.hardware_limits.work_model.ladder import MeasuredRung
from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes, require_object
from kamerton_benchmark.publication.public_rows.work import registered_point_work
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
    stage_test_git_executable,
)

from tools.quality.tests.docs_site.results_test_support import (
    BF16_FORMAT,
    DIGEST_A,
    DIGEST_B,
    N2_B1,
    N2_B16K,
    ROOT,
    fill_did_not_run_rows,
    forward_ceiling,
    forward_row,
    git,
    gpu_limits,
    pin_checkout,
    put_result,
    put_run_durations,
    release_run_context,
    stage_cli_docs_release_fixture,
    strix_device,
    write_probe_evidence,
)

_WORKFLOW = ROOT / ".github/workflows/pages.yml"
_PROBE_CACHE = 4 * 1024 * 1024
_WORKFLOW_SHELL_TOOLS = ("bash", "cp", "mktemp", "sha256sum", "tar")
_HOST_TOOL_DIRS = (Path("/usr/bin"), Path("/bin"))


@dataclass(frozen=True, slots=True)
class _JaxRowSpec:
    profile_id: str
    template_id: str
    median: str
    source_rev: str
    source_tree: str


@dataclass(frozen=True, slots=True)
class _PagesRunSpec:
    github_sha: str
    results_rev: str
    runner_temp: Path
    earlier_sha: str | None = None
    hw_limits_file: Path | None = None


def _pages_build_body() -> str:
    workflow = _WORKFLOW.read_text(encoding="utf-8")
    step = workflow.split("      - name: Build and check the artifact\n", 1)[1]
    _, _, script = step.partition("        run: |\n")
    return script.split("      - uses:", 1)[0]


def _make_jax_row(spec: _JaxRowSpec, machine_ref: JsonObject) -> JsonObject:
    row = forward_row("python-jax-gpu-forward-session", spec.profile_id, spec.median, machine_ref)
    run_context = release_run_context(spec.source_rev, spec.source_tree)
    require_object(run_context["command"], "command")["template_id"] = spec.template_id
    runtime = require_object(run_context["runtime"], "runtime")
    runtime["id"] = "python_jax"
    runtime["mode"] = "compiled"
    row["run_context"] = run_context
    return row


def _build_shell_preamble(real_git: str, results_remote: Path, hw_limits_file: Path | None) -> str:
    lines = [
        f"REAL_GIT={shlex.quote(real_git)}",
        f"LOCAL_RESULTS={shlex.quote(str(results_remote))}",
        "git() {",
        "  local args=()",
        '  for arg in "$@"; do',
        '    if [[ "$arg" == "https://github.com/kernadium/kamerton-results.git" ]]; then',
        '      args+=("$LOCAL_RESULTS")',
        "    else",
        '      args+=("$arg")',
        "    fi",
        "  done",
        '  "$REAL_GIT" "${args[@]}"',
        "}",
    ]
    if hw_limits_file is not None:
        lines.append("gh() {")
        lines.append(
            f'  if [[ "$7" == "hardware-probe-evidence.json" ]]; then '
            f'cp {shlex.quote(str(hw_limits_file))} "$9"; return; fi'
        )
        lines.append("  return 95")
        lines.append("}")
    return "\n".join(lines) + "\n"


def _resolve_host_shell_tool(name: str) -> Path:
    for directory in _HOST_TOOL_DIRS:
        candidate = directory / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve(strict=True)
    raise FileNotFoundError(f"required host shell utility is unavailable: {name}")


def _stage_pages_tools(docs_root: Path, runner_temp: Path) -> tuple[str, str, Path]:
    git_host = Path(selected_test_executable(ROOT, "git")).resolve(strict=True)
    node_host = Path(selected_test_executable(ROOT, "node")).resolve(strict=True)
    shell_tools = {name: _resolve_host_shell_tool(name) for name in _WORKFLOW_SHELL_TOOLS}
    runner_bin = runner_temp / "runner-bin"
    runner_bin.mkdir(parents=True, exist_ok=True)
    staged = {"git": git_host, "node": node_host, **shell_tools}
    for name, target in staged.items():
        link = runner_bin / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target)
    stage_test_git_executable(docs_root, {"PATH": str(runner_bin)})
    return shell_tools["bash"].as_posix(), git_host.as_posix(), runner_bin


def _build_pages_env(run: _PagesRunSpec, runner_bin: Path) -> dict[str, str]:
    env: dict[str, str] = {
        "PATH": str(runner_bin),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(
            (
                str(ROOT / "canonical-reference/src"),
                str(ROOT / "canonical-reference"),
                str(ROOT / "tools/quality/src"),
                str(ROOT / "tools/test-harness/src"),
            )
        ),
        "PUBLISH_DOCS": "true",
        "RUNNER_TEMP": str(run.runner_temp),
        "GITHUB_REPOSITORY": "kernadium/kamerton",
        "GITHUB_SHA": run.github_sha,
        "RESULTS_REPOSITORY": "kernadium/kamerton-results",
        "RESULTS_REVISION": run.results_rev,
    }
    if "KAMERTON_SHARED_TOOLS_ROOT" in os.environ:
        env["KAMERTON_SHARED_TOOLS_ROOT"] = os.environ["KAMERTON_SHARED_TOOLS_ROOT"]
    if run.earlier_sha is not None:
        env["EARLIER_PUBLIC_SOURCE_REVISION"] = run.earlier_sha
    if run.hw_limits_file is not None:
        env.update(
            {
                "RESULTS_HARDWARE_LIMITS_TAG": "v1.0",
                "RESULTS_HARDWARE_LIMITS_ASSET": "hardware-probe-evidence.json",
                "RESULTS_HARDWARE_LIMITS_SHA256": hashlib.sha256(
                    run.hw_limits_file.read_bytes()
                ).hexdigest(),
            }
        )
    return env


def _probe_workflow_command(
    bash_host: str, cwd: Path, env: dict[str, str], name: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        (bash_host, "-e", "-o", "pipefail", "-c", f"command -v {shlex.quote(name)}"),
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def _run_real_pages_step(
    docs_root: Path, results_remote: Path, run: _PagesRunSpec
) -> subprocess.CompletedProcess[str]:
    venv_link = docs_root / ".venv"
    if not venv_link.exists():
        venv_link.symlink_to(Path(sys.executable).parent.parent)
    run.runner_temp.mkdir(parents=True, exist_ok=True)
    bash_host, real_git, runner_bin = _stage_pages_tools(docs_root, run.runner_temp)
    preamble = _build_shell_preamble(real_git, results_remote, run.hw_limits_file)
    return subprocess.run(
        (bash_host, "-e", "-o", "pipefail", "-c", preamble + _pages_build_body()),
        cwd=docs_root,
        env=_build_pages_env(run, runner_bin),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _stage_three_commit_docs_repo(
    tmp_path: Path, checkout: Path
) -> tuple[Path, tuple[str, str], tuple[str, str], tuple[str, str]]:
    docs_root, _data, oldest_source = stage_cli_docs_release_fixture(tmp_path, checkout)
    oldest = oldest_source.revision
    oldest_tree = git(docs_root, "rev-parse", f"{oldest}^{{tree}}")
    (docs_root / "src/python/jax/RELEASE_NOTE.txt").write_text("earlier commit\n", encoding="utf-8")
    earlier = pin_checkout(docs_root).revision
    earlier_tree = git(docs_root, "rev-parse", f"{earlier}^{{tree}}")
    (docs_root / "src/python/jax/RELEASE_NOTE.txt").write_text("pinned commit\n", encoding="utf-8")
    pinned = pin_checkout(docs_root).revision
    pinned_tree = git(docs_root, "rev-parse", f"{pinned}^{{tree}}")
    return docs_root, (oldest, oldest_tree), (earlier, earlier_tree), (pinned, pinned_tree)


def _stage_results_commit(
    docs_root: Path, checkout: Path, rows: list[tuple[str, JsonObject]]
) -> str:
    for item in (checkout / "results").glob("*.json"):
        item.unlink()
    skip = frozenset(("python-jax-gpu-forward-session", profile) for profile, _ in rows)
    for _profile, doc in rows:
        put_result(checkout, canonical_json_bytes(doc))
    fill_did_not_run_rows(docs_root, checkout, skip=skip)
    row_commit = require_object(
        require_object(rows[0][1]["run_context"], "run_context")["source_revision"],
        "source_revision",
    )["value"]
    put_run_durations(checkout, ("python-jax-gpu",), source_commit=str(row_commit))
    return pin_checkout(checkout).revision


def _b1_jax_row(source: tuple[str, str], median: str, machine_ref: JsonObject) -> JsonObject:
    return _make_jax_row(
        _JaxRowSpec(N2_B1, "preview_forward_network2_batch1_v1", median, source[0], source[1]),
        machine_ref,
    )


def _b16k_jax_row(source: tuple[str, str], median: str, machine_ref: JsonObject) -> JsonObject:
    return _make_jax_row(
        _JaxRowSpec(
            N2_B16K, "preview_forward_network2_batch16384_v1", median, source[0], source[1]
        ),
        machine_ref,
    )


def _resident_gpu_limits(moved_bytes: int) -> tuple[int, dict[str, DeviceLimits]]:
    resident_cache = moved_bytes * 2
    rung = MeasuredRung(
        context_sha256=DIGEST_A,
        provider="rocblas",
        report_sha256=DIGEST_B,
        matrix_format=BF16_FORMAT,
        matrix_shape=(4096, 4096, 4096),
        operations_per_second=3.0e13,
        memory_bytes_per_second=8.0e11,
        memory_working_set_bytes=moved_bytes,
        device="AMD Radeon Graphics",
        power_profile="performance",
        cache_bytes=resident_cache,
        power_policy_sha256="c" * 64,
    )
    return resident_cache, {"GPU": DeviceLimits("GPU", (rung,))}


def test_should_publish_two_commit_rows_and_refuse_default_or_third_when_pages_runs(
    tmp_path: Path, checkout: Path
) -> None:
    # Given: a three-commit source repo and a two-commit results checkout with verified probe proof.
    docs_root, oldest, earlier, pinned = _stage_three_commit_docs_repo(tmp_path, checkout)
    device = strix_device()
    limits = gpu_limits(cache_bytes=_PROBE_CACHE)
    nonres_b1 = forward_ceiling(N2_B1, "GPU", "1950000", limits=limits, device=device)
    nonres_b16k = forward_ceiling(N2_B16K, "GPU", "230900000", limits=limits, device=device)
    two_rev = _stage_results_commit(
        docs_root,
        checkout,
        [
            (N2_B1, _b1_jax_row(earlier, "1950000", nonres_b1)),
            (N2_B16K, _b16k_jax_row(pinned, "230900000", nonres_b16k)),
        ],
    )
    hw_two = write_probe_evidence(tmp_path / "hw-two.json", commit=two_rev, gpu_cache=_PROBE_CACHE)
    third_rev = _stage_results_commit(
        docs_root, checkout, [(N2_B1, _b1_jax_row(oldest, "1950000", nonres_b1))]
    )
    hw_third = write_probe_evidence(
        tmp_path / "hw-third.json", commit=third_rev, gpu_cache=_PROBE_CACHE
    )
    # When: running the real Pages build+check with earlier pin, without it, and on a third commit.
    ok = _run_real_pages_step(
        docs_root,
        checkout,
        _PagesRunSpec(pinned[0], two_rev, tmp_path / "rt-ok", earlier[0], hw_two),
    )
    no_earlier = _run_real_pages_step(
        docs_root,
        checkout,
        _PagesRunSpec(pinned[0], two_rev, tmp_path / "rt-one-commit", None, hw_two),
    )
    third_fail = _run_real_pages_step(
        docs_root,
        checkout,
        _PagesRunSpec(pinned[0], third_rev, tmp_path / "rt-third", earlier[0], hw_third),
    )
    # Then: two-commit Pages passes with both links; one-commit default and third commit refuse.
    assert ok.returncode == 0, ok.stderr
    html = (docs_root / "build/docs-site-pages/results.html").read_text(encoding="utf-8")
    manifest = json.loads((docs_root / "build/docs-site-pages/build-manifest.json").read_bytes())
    assert f"https://github.com/kernadium/kamerton/tree/{earlier[0]}/src/python/jax" in html
    assert f"https://github.com/kernadium/kamerton/tree/{pinned[0]}/src/python/jax" in html
    assert manifest["public_source_revision"] == pinned[0]
    assert manifest["earlier_public_source_revision"] == earlier[0]
    assert (
        manifest["results_hardware_limits_sha256"]
        == hashlib.sha256(hw_two.read_bytes()).hexdigest()
    )
    assert no_earlier.returncode != 0
    assert "lack reviewed release reproduction metadata" in no_earlier.stderr
    assert third_fail.returncode != 0
    assert "lack reviewed release reproduction metadata" in third_fail.stderr


def test_should_accept_cache_resident_and_refuse_unbound_or_altered_when_pages_runs(
    tmp_path: Path, checkout: Path
) -> None:
    # Given: a genuine cache-resident row and a lone nonresident row whose cache_bytes is tampered
    # while remaining strictly below moved_bytes.
    docs_root, _oldest, _earlier, pinned = _stage_three_commit_docs_repo(tmp_path, checkout)
    device = strix_device()
    b1_work = cast(TaskWork, registered_point_work(ROOT, N2_B1, "forward", "bf16"))
    assert b1_work.moved_bytes > _PROBE_CACHE
    resident_cache, resident_limits = _resident_gpu_limits(b1_work.moved_bytes)
    resident_ref = forward_ceiling(N2_B1, "GPU", "250000", limits=resident_limits, device=device)
    res_rev = _stage_results_commit(
        docs_root, checkout, [(N2_B1, _b1_jax_row(pinned, "250000", resident_ref))]
    )
    hw_res = write_probe_evidence(
        tmp_path / "hw-res.json", commit=res_rev, gpu_cache=resident_cache
    )
    nonres_ref = forward_ceiling(
        N2_B1, "GPU", "1950000", limits=gpu_limits(cache_bytes=_PROBE_CACHE), device=device
    )
    nonres_rev = _stage_results_commit(
        docs_root, checkout, [(N2_B1, _b1_jax_row(pinned, "1950000", nonres_ref))]
    )
    tampered_ref = deepcopy(nonres_ref)
    require_object(tampered_ref["measured_reference"], "measured")["cache_bytes"] = 2 * 1024 * 1024
    tampered_rev = _stage_results_commit(
        docs_root, checkout, [(N2_B1, _b1_jax_row(pinned, "1950000", tampered_ref))]
    )
    hw_tampered = write_probe_evidence(
        tmp_path / "hw-tampered.json", commit=tampered_rev, gpu_cache=_PROBE_CACHE
    )
    # When: running the real Pages workflow for cache-resident, unbound nonresident, and altered.
    res_ok = _run_real_pages_step(
        docs_root,
        checkout,
        _PagesRunSpec(pinned[0], res_rev, tmp_path / "rt-res", None, hw_res),
    )
    unbound_fail = _run_real_pages_step(
        docs_root,
        checkout,
        _PagesRunSpec(pinned[0], nonres_rev, tmp_path / "rt-unbound", None, None),
    )
    altered_fail = _run_real_pages_step(
        docs_root,
        checkout,
        _PagesRunSpec(pinned[0], tampered_rev, tmp_path / "rt-altered", None, hw_tampered),
    )
    # Then: verified cache-resident passes; unbound nonresident and altered small cache refuse.
    assert res_ok.returncode == 0, res_ok.stderr
    assert "of measured reference (cache bandwidth)" in (
        docs_root / "build/docs-site-pages/results.html"
    ).read_text(encoding="utf-8")
    assert unbound_fail.returncode != 0 and "invalid public result file" in unbound_fail.stderr
    assert altered_fail.returncode != 0 and "invalid public result file" in altered_fail.stderr


def test_should_keep_unlisted_host_utilities_unreachable_when_pages_shell_runs(
    tmp_path: Path,
) -> None:
    # Given: a staged Pages runner-bin environment and unlisted utilities present on the host.
    docs_root = tmp_path / "docs-repo"
    docs_root.mkdir()
    runner_temp = tmp_path / "rt-closed"
    runner_temp.mkdir()
    unlisted = ("awk", "env", "find", "uname")
    for name in unlisted:
        assert _resolve_host_shell_tool(name).is_file()
    bash_host, _real_git, runner_bin = _stage_pages_tools(docs_root, runner_temp)
    env = _build_pages_env(_PagesRunSpec("a" * 40, "b" * 40, runner_temp), runner_bin)
    # When: probing allowlisted and unlisted utilities inside the restricted workflow shell.
    allowed = ("git", "node", *_WORKFLOW_SHELL_TOOLS)
    allowed_probes = {
        name: _probe_workflow_command(bash_host, docs_root, env, name) for name in allowed
    }
    blocked_probes = {
        name: _probe_workflow_command(bash_host, docs_root, env, name) for name in unlisted
    }
    # Then: PATH holds only runner-bin, allowlisted tools resolve there, and unlisted ones fail.
    assert env["PATH"] == str(runner_bin)
    assert sorted(entry.name for entry in runner_bin.iterdir()) == sorted(allowed)
    for name, probe in allowed_probes.items():
        assert probe.returncode == 0, probe.stderr
        assert probe.stdout.strip() == str(runner_bin / name)
    for name, probe in blocked_probes.items():
        assert probe.returncode != 0, f"{name} unexpectedly resolved to {probe.stdout.strip()}"
        assert probe.stdout == ""
