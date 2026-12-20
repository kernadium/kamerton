"""POSIX execution and path-validation controls for the Network 2 batch-1 reproduction script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from kamerton_quality.docs_site.results.reproduction import template_markdown


def _rendered_batch1_script() -> str:
    example = "\n".join(template_markdown({"preview_forward_network2_batch1_v1"}))
    return example.split("```sh\n", 1)[1].split("\n```", 1)[0]


_FORWARD_BATCH1_STUB_BODY = """\
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
mode = os.environ['STUB_MODE']
with Path(os.environ['STUB_LOG']).open('a', encoding='utf-8') as stream:
    stream.write(json.dumps(args) + '\\n')

def wrap(command, data, status='success'):
    return {
        'schema': 'kamerton.benchmark-command-envelope/v1',
        'command': command,
        'status': status,
        'errors': [],
        'data': data,
    }

answer_marker = Path('build/benchmark/reference-answers/batch1/answer.json')
if args[:2] == ['bench', 'run-routes']:
    route = args[args.index('--route') + 1]
    state_root = Path(args[args.index('--state-root') + 1])
    route_state = state_root / route
    bundle = route_state / 'results' / 'job-final' / 'run' / 'result-final'
    bundle.mkdir(parents=True, exist_ok=True)
    plan_file = bundle / 'plan.json'
    if mode == 'missing-plan':
        pass
    elif mode == 'symlink-plan':
        alt_plan = bundle / 'alt-plan.json'
        alt_plan.write_text('{"plan_id":"final"}', encoding='utf-8')
        plan_file.symlink_to('alt-plan.json')
        if not plan_file.is_file():
            raise SystemExit(9)
    else:
        plan_file.write_text('{"plan_id":"final"}', encoding='utf-8')
    prior_state = state_root / (route + '-attempt-1')
    prior_bundle = prior_state / 'results' / 'job-prior' / 'run' / 'result-prior'
    prior_bundle.mkdir(parents=True, exist_ok=True)
    (prior_bundle / 'plan.json').write_text('{"plan_id":"prior"}', encoding='utf-8')
    s_val = route_state.as_posix()
    b_val = bundle.as_posix()
    if mode == 'escape-state':
        outside = Path('build/benchmark/outside-state')
        outside_bundle = outside / 'results/job-final/run/result-final'
        outside_bundle.mkdir(parents=True, exist_ok=True)
        (outside_bundle / 'plan.json').write_text('{"plan_id":"outside"}', encoding='utf-8')
        s_val = outside.as_posix()
        b_val = outside_bundle.as_posix()
    elif mode == 'symlink-state':
        target = Path('build/benchmark/symlink-state-target')
        (target / 'results/job-final/run/result-final').mkdir(parents=True, exist_ok=True)
        (target / 'results/job-final/run/result-final/plan.json').write_text('{}', encoding='utf-8')
        link = state_root / 'linked-route'
        link.symlink_to(target.resolve())
        s_val = link.as_posix()
        b_val = (link / 'results' / 'job-final' / 'run' / 'result-final').as_posix()
    elif mode == 'escape-bundle':
        b_val = (state_root / 'not-under-results').as_posix()
        Path(b_val).mkdir(parents=True, exist_ok=True)
        (Path(b_val) / 'plan.json').write_text('{}', encoding='utf-8')
    elif mode == 'symlink-bundle':
        target = Path('build/benchmark/symlink-bundle-target')
        target.mkdir(parents=True, exist_ok=True)
        (target / 'plan.json').write_text('{}', encoding='utf-8')
        link = route_state / 'results' / 'linked-bundle'
        link.symlink_to(target.resolve())
        b_val = link.as_posix()
    row = {
        'route_id': 'other-route' if mode == 'wrong-route' else route,
        'status': 'failed' if mode == 'failed-route' else 'succeeded',
        'state_directory': s_val,
        'result_bundle': b_val,
    }
    if mode == 'retry':
        row['prior_attempt'] = {
            'state_directory': prior_state.as_posix(),
            'result_bundle': prior_bundle.as_posix(),
            'status': 'failed',
        }
    routes = [row, dict(row)] if mode == 'duplicate-route' else [row]
    summary = {'schema': 'kamerton.route-run-summary/v1', 'routes': routes}
    (state_root / 'routes-summary.json').write_text(json.dumps(summary), encoding='utf-8')
    print(json.dumps(wrap('run-routes', summary)))
elif args[:2] == ['bench', 'reference-answer']:
    existed = answer_marker.is_file()
    answer_marker.parent.mkdir(parents=True, exist_ok=True)
    answer_marker.write_text('{"ready":true}', encoding='utf-8')
    print(json.dumps(wrap('reference-answer', {'reused': existed})))
elif args[:2] == ['bench', 'reference-check']:
    if mode == 'check-fails':
        err_data = {'outcome': 'exceeds_tolerance'}
        print(json.dumps(wrap('reference-check', err_data, 'error')))
        raise SystemExit(1)
    if not answer_marker.is_file():
        raise SystemExit(2)
    ok_data = {'outcome': 'within_tolerance', 'retained': True}
    print(json.dumps(wrap('reference-check', ok_data)))
"""


def _write_forward_batch1_stub(tmp_path: Path) -> Path:
    log_path = tmp_path / "invocations.jsonl"
    stub = tmp_path / "kamerton"
    stub.write_text(f"#!{sys.executable}\n{_FORWARD_BATCH1_STUB_BODY}", encoding="utf-8")
    stub.chmod(0o700)
    return log_path


def _preview_workspaces(bench_root: Path) -> set[Path]:
    if not bench_root.is_dir():
        return set()
    return {entry for entry in bench_root.iterdir() if entry.name.startswith("preview-forward.")}


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("", id="cpu-without-gpu-path"),
        pytest.param("/sys/device with spaces", id="gpu-path-with-spaces"),
    ],
)
def test_should_run_cold_and_warm_batch1_reproduction_with_exact_argv_when_admitted(
    tmp_path: Path, device: str
) -> None:
    # Given: a fixture ./kamerton CLI with no stored batch-1 answer and the rendered batch-1 script.
    log_path = _write_forward_batch1_stub(tmp_path)
    script = _rendered_batch1_script()
    env = {
        "ROUTE": "selected-route",
        "MACHINE_LOCK": "/a lock",
        "GPU_DEVICE_PATH": device,
        "PATH": "/usr/bin:/bin",
        "STUB_MODE": "ok",
        "STUB_LOG": str(log_path),
    }
    gpu = ["--gpu-device-path", device] if device else []
    workspaces: set[Path] = set()
    expected_runs = 2
    # When: the unmodified script executes cold, then warm in the same repository directory.
    for _ in range(expected_runs):
        bench_root = tmp_path / "build/benchmark"
        before = _preview_workspaces(bench_root)
        log_path.write_text("", encoding="utf-8")
        result = subprocess.run(
            ["/bin/sh", "-c", script],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        # Then: each run creates a fresh on-disk workspace and passes exact CLI argv.
        assert result.returncode == 0, result.stderr
        (workspace,) = _preview_workspaces(bench_root) - before
        assert workspace not in workspaces
        workspaces.add(workspace)
        rel_state_root = (workspace.relative_to(tmp_path) / "state").as_posix()
        expected_state = f"{rel_state_root}/selected-route"
        expected_bundle = f"{expected_state}/results/job-final/run/result-final"
        run_args, answer_args, check_args = map(json.loads, log_path.read_text().splitlines())
        assert run_args == [
            "bench",
            "run-routes",
            "--route",
            "selected-route",
            "--lock",
            "/a lock",
            *gpu,
            "--workload-profile",
            "benchmarks/profiles/network-2-batch1.json",
            "--skip-reference-check",
            "--tuning-store",
            str((workspace / "tuning").resolve()),
            "--state-root",
            rel_state_root,
            "--json",
        ]
        assert answer_args == [
            "bench",
            "reference-answer",
            "--state-root",
            expected_state,
            "--plan",
            f"{expected_bundle}/plan.json",
            "--json",
        ]
        assert check_args == [
            "bench",
            "reference-check",
            "--state-root",
            expected_state,
            "--bundle",
            expected_bundle,
            "--json",
        ]
    assert len(workspaces) == expected_runs
    assert all((ws / "state/routes-summary.json").is_file() for ws in workspaces)
    assert (tmp_path / "build/benchmark/reference-answers/batch1/answer.json").is_file()


def test_should_select_final_attempt_and_propagate_check_failure_when_batch1_script_runs(
    tmp_path: Path,
) -> None:
    # Given: a fixture CLI returning a retried succeeded row and a second mode where check fails.
    log_path = _write_forward_batch1_stub(tmp_path)
    script = _rendered_batch1_script()
    base_env = {
        "ROUTE": "selected-route",
        "MACHINE_LOCK": "/lock",
        "PATH": "/usr/bin:/bin",
        "STUB_LOG": str(log_path),
    }
    # When: the script runs once with a prior_attempt retry and once with a failing reference-check.
    retry_result = subprocess.run(
        ["/bin/sh", "-c", script],
        cwd=tmp_path,
        env={**base_env, "STUB_MODE": "retry"},
        capture_output=True,
        text=True,
        check=False,
    )
    retry_calls = list(map(json.loads, log_path.read_text().splitlines()))
    log_path.write_text("", encoding="utf-8")
    fail_result = subprocess.run(
        ["/bin/sh", "-c", script],
        cwd=tmp_path,
        env={**base_env, "STUB_MODE": "check-fails"},
        capture_output=True,
        text=True,
        check=False,
    )
    fail_calls = list(map(json.loads, log_path.read_text().splitlines()))
    # Then: retry checks only the final bundle (not prior_attempt), and check failure exits nonzero.
    expected_steps = 3
    assert retry_result.returncode == 0, retry_result.stderr
    assert len(retry_calls) == expected_steps
    assert "result-final/plan.json" in retry_calls[1][retry_calls[1].index("--plan") + 1]
    assert "prior" not in retry_calls[1][retry_calls[1].index("--state-root") + 1]
    assert "result-final" in retry_calls[2][retry_calls[2].index("--bundle") + 1]
    assert fail_result.returncode != 0
    assert [call[:2] for call in fail_calls] == [
        ["bench", "run-routes"],
        ["bench", "reference-answer"],
        ["bench", "reference-check"],
    ]


@pytest.mark.parametrize(
    "python_optimize",
    [
        pytest.param("", id="default-env"),
        pytest.param("2", id="isolated-ignores-pythonoptimize"),
    ],
)
@pytest.mark.parametrize(
    ("mode", "expected_stderr"),
    [
        pytest.param("wrong-route", "route did not succeed", id="missing-route-row"),
        pytest.param("duplicate-route", "route did not succeed", id="duplicate-route-rows"),
        pytest.param("failed-route", "route did not succeed", id="failed-route-status"),
        pytest.param("escape-state", "invalid state_directory", id="state-outside-workspace"),
        pytest.param("symlink-state", "invalid state_directory", id="symlink-state-directory"),
        pytest.param("escape-bundle", "invalid result_bundle", id="bundle-outside-results"),
        pytest.param("symlink-bundle", "invalid result_bundle", id="symlink-result-bundle"),
        pytest.param("missing-plan", "missing plan.json", id="missing-plan-json"),
        pytest.param("symlink-plan", "invalid plan.json", id="symlink-plan-json"),
    ],
)
def test_should_stop_before_reference_commands_when_forward_summary_or_paths_are_invalid(
    tmp_path: Path, mode: str, expected_stderr: str, python_optimize: str
) -> None:
    # Given: a fixture CLI whose routes-summary.json has an invalid row, symlink, or escaped path.
    log_path = _write_forward_batch1_stub(tmp_path)
    script = _rendered_batch1_script()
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
    # When: the unmodified batch-1 reproduction script executes under plain /bin/sh.
    result = subprocess.run(
        ["/bin/sh", "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    # Then: the script stops with the exact refusal reason and skips reference commands.
    assert result.returncode != 0
    assert expected_stderr in result.stderr
    invocations = [json.loads(line)[:2] for line in log_path.read_text().splitlines() if line]
    assert invocations == [["bench", "run-routes"]]
