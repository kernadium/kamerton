"""Reproduction command templates, POSIX shell examples, and pinned source-link controls."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_benchmark import cli as benchmark_cli
from kamerton_benchmark.jsonio import canonical_json_bytes, require_object
from kamerton_quality.docs_site.render import render_markdown
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results
from kamerton_quality.docs_site.results.reader import _released_code
from kamerton_quality.docs_site.results.reproduction import (
    reproduction,
    template_anchor,
    template_markdown,
)

from tools.quality.tests.docs_site.results.test_preview_results import (
    ROOT,
    _document,
    _git,
    _pin,
    _put,
    checkout,
)

__all__ = ["checkout"]


def test_should_render_reviewed_cli_and_heading_links_when_command_templates_render() -> None:
    # Given: reviewed forward and training template IDs alongside an unreviewed template name.
    train = "preview_training_network2_batch16384_adamw32_v1"
    forward = "preview_forward_network2_batch1_v1"
    # When: the reproduction command templates are rendered to Markdown and HTML.
    markdown = "\n".join(template_markdown({train, forward, "unreviewed command"}))
    html, _ = render_markdown(markdown)
    # Then: only reviewed templates render with expected heading anchors, locks, and CLI flags.
    assert all(f'id="{template_anchor(template)}"' in html for template in (train, forward))
    assert "network-2-batch1.json" in markdown and "network-2-batch16384.json" not in markdown
    assert "--skip-reference-check" in markdown
    assert (
        "does not change the timed result. "
        "The range is the spread within that one run. A rerun on another day can fall outside it."
        in markdown
    )
    assert 'bench reference-answer --state-root "$STATE_DIR"' in markdown
    assert 'bench reference-check --state-root "$STATE_DIR"' in markdown
    assert "network_2_batch16384_adamw32" in markdown
    assert '"$MACHINE_LOCK"' in markdown and '"$GPU_DEVICE_PATH"' in markdown
    assert 'flock --exclusive "$KAMERTON_GPU_AUTHORITY" sh ./reproduce.sh' in markdown
    assert "different file from `MACHINE_LOCK`" in markdown
    assert 'bench queue add --plan "$PLAN_PATH"' in markdown and "bench run --job-id" in markdown
    assert "unreviewed command" not in markdown


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("", id="cpu-without-gpu-path"),
        pytest.param("/sys/device with spaces", id="gpu-path-with-spaces"),
    ],
)
def test_should_pass_exact_posix_argv_when_large_batch_forward_example_runs(
    tmp_path: Path, device: str
) -> None:
    # Given: a POSIX sh stub for ./kamerton and the rendered batch-16384 forward template.
    stub = tmp_path / "kamerton"
    stub.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
    stub.chmod(0o700)
    example = "\n".join(template_markdown({"preview_forward_network2_batch16384_v1"}))
    script = example.split("```sh\n", 1)[1].split("\n```", 1)[0]
    # When: the shell snippet executes under /bin/sh -u with spaced lock and device paths.
    result = subprocess.check_output(
        ["/bin/sh", "-uc", script],
        cwd=tmp_path,
        env={"ROUTE": "selected-route", "MACHINE_LOCK": "/a lock", "GPU_DEVICE_PATH": device},
        text=True,
    )
    # Then: ./kamerton receives exact quoted POSIX argv with fresh tuning and state directories.
    gpu = ["--gpu-device-path", device] if device else []
    (workspace,) = (tmp_path / "build/benchmark").iterdir()
    assert result.splitlines() == [
        "bench",
        "run-routes",
        "--route",
        "selected-route",
        "--lock",
        "/a lock",
        *gpu,
        "--workload-profile",
        "benchmarks/profiles/network-2-batch16384.json",
        "--tuning-store",
        str(workspace / "tuning"),
        "--state-root",
        str(workspace.relative_to(tmp_path) / "state"),
        "--json",
    ]


def _write_training_stub(tmp_path: Path) -> Path:
    log_path = tmp_path / "invocations.jsonl"
    stub = tmp_path / "kamerton"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import hashlib, json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "mode = os.environ['STUB_MODE']\n"
        "with Path(os.environ['STUB_LOG']).open('a', encoding='utf-8') as stream:\n"
        "    stream.write(json.dumps(args) + '\\n')\n"
        "def wrap(command, data, status='success'):\n"
        "    return {\n"
        "        'schema': 'kamerton.benchmark-command-envelope/v1',\n"
        "        'command': command,\n"
        "        'status': status,\n"
        "        'errors': [],\n"
        "        'data': data,\n"
        "    }\n"
        "if args[:2] == ['bench', 'prepare-training-plans']:\n"
        "    out = Path(args[args.index('--output-directory') + 1])\n"
        "    out.mkdir(parents=True)\n"
        "    route = args[args.index('--route') + 1]\n"
        "    plan_file = out / 'selected.json'\n"
        '    payload = b\'{"plan_id":"selected-route-network_2_batch16384_adamw32"}\\n\'\n'
        "    plan_file.write_bytes(payload)\n"
        "    digest = hashlib.sha256(payload).hexdigest()\n"
        "    if mode == 'bad-digest':\n"
        "        digest = '0' * 64\n"
        "    point = {\n"
        "        'point_id': 'network_2_batch16384_adamw32',\n"
        "        'status': 'not_admitted' if mode == 'not-admitted' else 'admitted',\n"
        "        'reason': 'not admitted' if mode == 'not-admitted' else None,\n"
        "        'plan': None if mode == 'not-admitted' else {\n"
        "            'path': plan_file.as_posix(), 'sha256': digest\n"
        "        },\n"
        "    }\n"
        "    other = {'point_id': 'network_1_batch1_adamw32', 'status': 'admitted', 'plan': None}\n"
        "    index = {'routes': [{'route_id': route, 'points': [other, point]}]}\n"
        "    (out / 'training-plans.json').write_text(json.dumps(index), encoding='utf-8')\n"
        "    print(json.dumps(wrap('prepare-training-plans', {'kind': 'training_plans'})))\n"
        "elif args[:3] == ['bench', 'queue', 'list']:\n"
        "    status = 'error' if mode == 'list-error-envelope' else 'success'\n"
        "    payload = {'kind': 'queue_list', 'revision': 7, 'jobs': []}\n"
        "    reply = payload if mode == 'flat-list' else wrap('queue.list', payload, status)\n"
        "    print(json.dumps(reply))\n"
        "elif args[:3] == ['bench', 'queue', 'add']:\n"
        "    if mode == 'add-fails':\n"
        "        raise SystemExit(2)\n"
        "    reply = {'kind': 'queue_add', 'job_id': 'job-42', 'resulting_revision': 8}\n"
        "    print(json.dumps(wrap('queue.add', reply)))\n"
        "elif args[:2] == ['bench', 'run']:\n"
        "    print(json.dumps(wrap('run', {'kind': 'run', 'attempts': []})))\n",
        encoding="utf-8",
    )
    stub.chmod(0o700)
    return log_path


def _rendered_training_script() -> str:
    example = "\n".join(template_markdown({"preview_training_network2_batch16384_adamw32_v1"}))
    return example.split("```sh\n", 1)[1].split("\n```", 1)[0]


def test_should_run_unmodified_training_script_with_fresh_workspace_when_admitted(
    tmp_path: Path,
) -> None:
    # Given: a fixture ./kamerton CLI and the unmodified rendered training reproduction script.
    log_path = _write_training_stub(tmp_path)
    script = _rendered_training_script()
    env = {
        "ROUTE": "selected-route",
        "MACHINE_LOCK": "/lock",
        "PATH": "/usr/bin:/bin",
        "STUB_MODE": "ok",
        "STUB_LOG": str(log_path),
    }
    # When: the unmodified script executes twice under plain /bin/sh in the same directory.
    workspaces: set[Path] = set()
    for invocation in range(2):
        log_path.write_text("", encoding="utf-8")
        result = subprocess.run(
            ["/bin/sh", "-c", script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        # Then: fresh workspace, verified plan path, and exact queue/job revisions reach bench run.
        assert result.returncode == 0, result.stderr
        prepare, listing, addition, run = map(json.loads, log_path.read_text().splitlines())
        plans = Path(prepare[prepare.index("--output-directory") + 1])
        states = [
            args[args.index("--state-root") + 1] for args in (prepare, listing, addition, run)
        ]
        assert plans.parent.parent == Path("build/benchmark") and plans.name == "plans"
        assert set(states) == {(plans.parent / "state").as_posix()}
        assert addition[addition.index("--plan") + 1] == (plans / "selected.json").as_posix()
        assert addition[addition.index("--expected-revision") + 1] == "7"
        assert run[run.index("--job-id") + 1] == "job-42"
        assert run[run.index("--expected-revision") + 1] == "8"
        assert plans.parent not in workspaces and invocation >= 0
        workspaces.add(plans.parent)
    assert all((tmp_path / workspace / "plans").is_dir() for workspace in workspaces)


@pytest.mark.parametrize(
    "python_optimize",
    [
        pytest.param("", id="default-optimize"),
        pytest.param("1", id="pythonoptimize-1"),
        pytest.param("2", id="pythonoptimize-2"),
    ],
)
@pytest.mark.parametrize(
    ("mode", "forbidden_subcommand"),
    [
        pytest.param("not-admitted", ["bench", "queue", "add"], id="point-not-admitted"),
        pytest.param("bad-digest", ["bench", "queue", "add"], id="plan-sha256-mismatch"),
        pytest.param("flat-list", ["bench", "queue", "add"], id="unwrapped-queue-list"),
        pytest.param("list-error-envelope", ["bench", "queue", "add"], id="error-queue-list"),
        pytest.param("add-fails", ["bench", "run"], id="queue-add-failed"),
    ],
)
def test_should_stop_before_run_when_training_admission_digest_or_add_fails(
    tmp_path: Path, mode: str, forbidden_subcommand: list[str], python_optimize: str
) -> None:
    # Given: a fixture ./kamerton CLI whose admission, plan digest, or queue add fails.
    log_path = _write_training_stub(tmp_path)
    script = _rendered_training_script()
    assert "assert " not in script and '"$py" -I -c' in script
    env = {
        "ROUTE": "selected-route",
        "MACHINE_LOCK": "/lock",
        "PATH": "/usr/bin:/bin",
        "STUB_MODE": mode,
        "STUB_LOG": str(log_path),
    }
    if python_optimize:
        env["PYTHONOPTIMIZE"] = python_optimize
    # When: the unmodified rendered training reproduction script executes under plain /bin/sh.
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    # Then: the script exits non-zero and never invokes the forbidden downstream bench command.
    invocations = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    assert result.returncode != 0
    prefix_len = len(forbidden_subcommand)
    assert not any(argv[:prefix_len] == forbidden_subcommand for argv in invocations)
    assert not any(argv[:2] == ["bench", "run"] for argv in invocations)


def test_should_require_exact_release_pin_when_verified_source_links_render(
    checkout: Path, v010_root: Path
) -> None:
    # Given: a pinned result row recording HEAD's revision, root tree, and laptop power mode.
    revision = _git(ROOT, "rev-parse", "HEAD")
    tree = _git(ROOT, "rev-parse", "HEAD^{tree}")
    document = _document()
    document["run_context"] = {
        "format_version": 1,
        "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
        "source_revision": {"status": "recorded", "value": revision},
        "source_tree": {"status": "recorded", "value": tree},
        "machine": {"status": "recorded", "class": "laptop", "power_mode": "balanced"},
        "runtime": {"status": "not_recorded", "id": None, "version": None, "mode": None},
        "known_defects": {"status": "not_reviewed", "ids": []},
    }
    _put(checkout, canonical_json_bytes(document))
    pin = _pin(checkout)
    # When: preview results are read without, with matching, and with unavailable source pins.
    without_source = read_preview_results(v010_root, pin).markdown()
    with_source = ResultsPin(checkout, pin.revision, revision)
    preview = read_preview_results(v010_root, with_source)
    # Then: source links appear only when pinned and recorded tree renders alongside revision.
    assert "Code revision recorded (not pinned to release source)" in without_source
    assert f"Git tree `{tree}`" in without_source
    assert "Code revision not recorded" not in without_source and "/tree/" not in without_source
    release_url = f"https://github.com/kernadium/kamerton/tree/{revision}/src/cpp/hip"
    assert release_url in preview.markdown()
    assert f"Git tree `{tree}`" in preview.markdown()
    assert release_url in preview.markdown(repository_front_page=True)
    assert "Laptop, power mode: balanced" in preview.markdown() and not preview.metadata_complete
    unrecorded = _document()
    unrecorded["run_context"] = {
        "format_version": 1,
        "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
        "source_revision": {"status": "not_recorded", "value": None},
        "source_tree": {"status": "not_recorded", "value": None},
        "machine": {"status": "not_recorded", "class": None, "power_mode": None},
        "runtime": {"status": "not_applicable", "id": None, "version": None, "mode": None},
        "known_defects": {"status": "not_reviewed", "ids": []},
    }
    unrecorded_repro = reproduction(unrecorded, route="cpp-hip", released_code=None)
    assert "Code revision not recorded" in unrecorded_repro.markdown()
    assert "Git tree not recorded" in unrecorded_repro.markdown()
    assert "Separate framework runtime not applicable" in unrecorded_repro.markdown()
    with pytest.raises(ValueError, match="source commit is unavailable"):
        read_preview_results(v010_root, ResultsPin(checkout, pin.revision, "f" * 40))


@pytest.mark.parametrize(
    "engine_id",
    [
        pytest.param("cpp_hip", id="ranked-engine-registry"),
        pytest.param("python_pytorch", id="comparison-anchor-layout"),
    ],
)
def test_should_use_pinned_registry_when_code_scope_is_resolved(
    checkout: Path, engine_id: str
) -> None:
    # Given: two committed registry revisions for distinct scopes and a deleted working copy.
    (checkout / "spec").mkdir()
    for scope in ("src/first", "src/second"):
        directory = checkout / scope
        directory.mkdir(parents=True)
        (directory / "README.md").write_text("Source documentation\n", encoding="utf-8")
        (directory / "code.txt").write_text("Source fixture\n", encoding="utf-8")

    def register(scope: str) -> None:
        if engine_id == "python_pytorch":
            name = "python-package-layout.json"
            data = {
                "comparison_anchors": [
                    {"anchor_id": engine_id, "package": {"production_root": scope}},
                ]
            }
        else:
            name = "engines.json"
            data = {
                "engines": [
                    {
                        "engine_id": engine_id,
                        "documentation": {"reproduction": scope + "/README.md"},
                    },
                ]
            }
        (checkout / "spec" / name).write_text(json.dumps(data), encoding="utf-8")

    register("src/first")
    first = _pin(checkout)
    register("src/second")
    second = _pin(checkout)
    register("src/missing")
    (checkout / "src/first/README.md").unlink()
    (checkout / "src/second/README.md").unlink()
    document = _document()
    require_object(document["route"], "route")["engine_id"] = engine_id
    # When: reproduction links are resolved for each pinned source commit.
    # Then: each commit resolves its own historical scope and missing scopes report unavailable.
    for pin, scope in ((first, "src/first"), (second, "src/second")):
        document["run_context"] = {
            "command": {"template_id": None},
            "source_revision": {"status": "recorded", "value": pin.revision},
            "source_tree": {
                "status": "recorded",
                "value": _git(checkout, "rev-parse", f"{pin.revision}^{{tree}}"),
            },
            "machine": {"status": "not_recorded"},
            "runtime": {"status": "not_recorded"},
            "known_defects": {"status": "not_reviewed", "ids": []},
        }
        result = reproduction(
            document, route="selected-route", released_code=_released_code(checkout, pin.revision)
        )
        assert (
            result.source_url
            == f"https://github.com/kernadium/kamerton/tree/{pin.revision}/{scope}"
        )

    missing = _pin(checkout)
    context = require_object(document["run_context"], "run context")
    require_object(context["source_revision"], "source revision")["value"] = missing.revision
    require_object(context["source_tree"], "source tree")["value"] = _git(
        checkout, "rev-parse", f"{missing.revision}^{{tree}}"
    )
    result = reproduction(
        document, route="selected-route", released_code=_released_code(checkout, missing.revision)
    )
    assert result.source_url is None and "Code link unavailable" in result.markdown()


def test_should_render_machine_class_and_disclosed_known_defects_when_reviewed() -> None:
    # Given: a Julia GPU preview row declaring workstation class and its documented GPU defect.
    document = _document()
    document["route"] = {
        "engine_id": "julia",
        "backend_id": "reactant_xla",
        "provider_id": "reactant_project_owned_optimizer",
        "plan_id": "julia-gpu-forward-session",
        "name": "Julia Reactant",
        "ranked": True,
        "target": "GPU",
        "number_type": "bf16",
    }
    document["run_context"] = {
        "format_version": 1,
        "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
        "source_revision": {"status": "not_recorded", "value": None},
        "source_tree": {"status": "not_recorded", "value": None},
        "machine": {"status": "recorded", "class": "workstation", "power_mode": "performance"},
        "runtime": {"status": "not_applicable", "id": None, "version": None, "mode": None},
        "known_defects": {
            "status": "reviewed",
            "ids": ["julia_reactant_gpu_xla_tuning_off_gfx1151"],
        },
    }
    # When: reproduction metadata renders to markdown and record form for Julia GPU.
    rendered = reproduction(document, route="julia-gpu", released_code=None)
    # Then: workstation class and the curated Julia defect appear in limitations wording.
    assert "Workstation, power mode: performance" in rendered.markdown()
    assert (
        "Known defects: Julia Reactant runs XLA with tuning switched off on gfx1151"
        in rendered.markdown()
    )
    assert "No known defects reported" not in rendered.markdown()
    assert rendered.record()["known_defects"] == ["julia_reactant_gpu_xla_tuning_off_gfx1151"]
    assert rendered.defects_reviewed is True


def test_should_match_or_reject_release_pin_when_commit_and_tree_vary(
    checkout: Path,
) -> None:
    # Given: two distinct commits sharing one root tree plus a third commit with a different tree.
    (checkout / "spec").mkdir()
    scope_dir = checkout / "src/cpp/hip"
    scope_dir.mkdir(parents=True)
    (scope_dir / "README.md").write_text("C++ HIP\n", encoding="utf-8")
    (checkout / "spec/engines.json").write_text(
        json.dumps(
            {
                "engines": [
                    {
                        "engine_id": "cpp_hip",
                        "documentation": {"reproduction": "src/cpp/hip/README.md"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    frozen = _pin(checkout)
    squashed_release = _pin(checkout)
    (scope_dir / "README.md").write_text("C++ HIP changed\n", encoding="utf-8")
    diverged = _pin(checkout)
    release_tree = _git(checkout, "rev-parse", f"{squashed_release.revision}^{{tree}}")
    diverged_tree = _git(checkout, "rev-parse", f"{diverged.revision}^{{tree}}")
    assert frozen.revision != squashed_release.revision
    assert _git(checkout, "rev-parse", f"{frozen.revision}^{{tree}}") == release_tree
    assert diverged_tree != release_tree
    released = _released_code(checkout, squashed_release.revision)
    assert released is not None and released.tree == release_tree
    expected_url = (
        f"https://github.com/kernadium/kamerton/tree/{squashed_release.revision}/src/cpp/hip"
    )
    # When: reproduction checks commit and tree combinations against the pinned release commit.
    cases = (
        (squashed_release.revision, release_tree, True, expected_url, True),
        (frozen.revision, release_tree, True, expected_url, True),
        (squashed_release.revision, diverged_tree, False, None, False),
        (diverged.revision, diverged_tree, False, None, False),
        (squashed_release.revision, None, True, expected_url, False),
    )
    for recorded_rev, recorded_tree, expect_match, expect_url, expect_complete in cases:
        document = _document()
        document["run_context"] = {
            "format_version": 1,
            "command": {"status": "recorded", "template_id": "preview_forward_network2_batch1_v1"},
            "source_revision": {"status": "recorded", "value": recorded_rev},
            "source_tree": (
                {"status": "recorded", "value": recorded_tree}
                if recorded_tree is not None
                else {"status": "not_recorded", "value": None}
            ),
            "machine": {"status": "recorded", "class": "workstation", "power_mode": "balanced"},
            "runtime": {"status": "not_applicable", "id": None, "version": None, "mode": None},
            "known_defects": {"status": "reviewed", "ids": []},
        }
        rendered = reproduction(document, route="cpp-hip", released_code=released)
        # Then: matching tree links across squashed commits; conflicting or absent trees stay gated.
        assert rendered.source_matches_pin is expect_match
        assert rendered.source_url == expect_url
        assert rendered.complete is expect_complete
        assert rendered.record()["source_tree"] == recorded_tree
        if recorded_tree is not None:
            assert f"Git tree `{recorded_tree}`" in rendered.markdown()
        else:
            assert "Git tree not recorded" in rendered.markdown()
        if expect_url is None:
            assert "/tree/" not in rendered.markdown()


def test_should_parse_real_benchmark_queue_list_envelope_when_training_script_runs(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a real kamerton_benchmark CLI queue list --json reply and the rendered script parser.
    state_root = checkout / "build/benchmark/state"
    exit_code = benchmark_cli.main(
        [
            "queue",
            "list",
            "--repository-root",
            str(checkout),
            "--state-root",
            str(state_root),
            "--json",
        ]
    )
    assert exit_code == 0
    reply_path = checkout / "queue-list.json"
    reply_path.write_text(capsys.readouterr().out, encoding="utf-8")
    script = _rendered_training_script()
    line = next(
        entry for entry in script.splitlines() if entry.startswith('QUEUE_REVISION=$("$py" -I -c "')
    )
    snippet = line.split('"$py" -I -c "', 1)[1].rsplit('" "$workspace/queue-list.json")', 1)[0]
    # When: the unmodified Python snippet from the published command parses the real CLI output.
    parsed = subprocess.check_output(
        [sys.executable, "-I", "-c", snippet, str(reply_path)], text=True
    ).strip()
    # Then: the initial queue revision is extracted without error from the command envelope.
    assert parsed == "0"
