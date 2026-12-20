"""Reviewed POSIX shell reproduction command templates for published benchmark points."""

from __future__ import annotations

from kamerton_benchmark.publication.public_rows.validation import COMMAND_TEMPLATE_BY_POINT

from ..render import heading_slug

_FORWARD = COMMAND_TEMPLATE_BY_POINT[("forward", "diagnostic_network_2_batch1_existing_2a_streams")]
_FORWARD_LARGE = COMMAND_TEMPLATE_BY_POINT[
    ("forward", "diagnostic_network_2_batch16384_existing_2a_streams")
]
_TRAIN_POINT = "network_2_batch16384_adamw32"
_TRAIN = COMMAND_TEMPLATE_BY_POINT[("ordinary_train_session_completed_work_v1", _TRAIN_POINT)]
_GPU_SETUP = (
    "set -eu\n"
    "set --\n"
    'if [ -n "${GPU_DEVICE_PATH:-}" ]; then set -- --gpu-device-path "$GPU_DEVICE_PATH"; fi\n'
)
_PYTHON_SETUP = 'py=.venv/bin/python\nif [ ! -x "$py" ]; then py=python3; fi\n'
_APPLY_ROUTE = '--route "$ROUTE" --lock "$MACHINE_LOCK" "$@"'
_FORWARD_WORKSPACE = (
    "mkdir -p build/benchmark\nworkspace=$(mktemp -d build/benchmark/preview-forward.XXXXXX)\n"
)
_FORWARD_SETUP = _GPU_SETUP + _FORWARD_WORKSPACE
_FORWARD_BATCH1_SETUP = _GPU_SETUP + _PYTHON_SETUP + _FORWARD_WORKSPACE
_FORWARD_STORAGE = (
    '--tuning-store "$(pwd -P)/$workspace/tuning" --state-root "$workspace/state" --json'
)
_TRAIN_STATE = '"$workspace/state"'
_READ_FORWARD_SUMMARY_PY = (
    "import json, sys; from pathlib import Path; "
    "sp = Path(sys.argv[1]); "
    "(sp.is_file() and not sp.is_symlink()) or sys.exit('missing forward summary'); "
    "doc = json.loads(sp.read_bytes()); "
    "route, ws = sys.argv[2], Path(sys.argv[3]); "
    "ws_r = ws.resolve(); "
    "(ws.is_dir() and not ws.is_symlink() and isinstance(doc, dict) "
    "and isinstance(doc.get('routes'), list)) or sys.exit('bad forward summary'); "
    "rows = [r for r in doc['routes'] if isinstance(r, dict) and r.get('route_id') == route]; "
    "(len(rows) == 1 and rows[0].get('status') == 'succeeded') "
    "or sys.exit('route did not succeed'); "
    "raw_s, raw_b = rows[0].get('state_directory'), rows[0].get('result_bundle'); "
    "ok_str = lambda v: isinstance(v, str) and bool(v) "
    "and all(chr(c) not in v for c in (0, 10, 13)); "
    "(ok_str(raw_s) and ok_str(raw_b)) or sys.exit('invalid summary path'); "
    "ps, pb = Path(raw_s), Path(raw_b); "
    "no_sym = lambda base, p: all(not (base / Path(*rel[:i + 1])).is_symlink() "
    "for rel in (p.relative_to(base).parts,) for i in range(len(rel))); "
    "(not ps.is_absolute() and '..' not in ps.parts and ps.is_dir() and ps.is_relative_to(ws) "
    "and ps != ws and no_sym(ws, ps) and ps.resolve().is_relative_to(ws_r) "
    "and ps.resolve() != ws_r) or sys.exit('invalid state_directory'); "
    "res = ps / 'results'; res_r = res.resolve(); "
    "(res.is_dir() and not res.is_symlink() and not pb.is_absolute() and '..' not in pb.parts "
    "and pb.is_dir() and pb.is_relative_to(res) and pb != res and no_sym(res, pb) "
    "and pb.resolve().is_relative_to(res_r) and pb.resolve() != res_r) "
    "or sys.exit('invalid result_bundle'); "
    "plan = pb / 'plan.json'; "
    "plan.is_file() or sys.exit('missing plan.json'); "
    "(not plan.is_symlink() and plan.resolve().is_relative_to(pb.resolve())) "
    "or sys.exit('invalid plan.json'); "
    "print(raw_s); print(raw_b)"
)
_SELECT_PLAN_PY = (
    "import hashlib, json, sys; from pathlib import Path; "
    "idx = json.loads(Path(sys.argv[1]).read_bytes()); "
    "plans = Path(sys.argv[4]).resolve(); "
    "pts = [p for r in idx['routes'] if r.get('route_id') == sys.argv[2] "
    "for p in r.get('points', []) if p.get('point_id') == sys.argv[3]]; "
    "(len(pts) == 1 and pts[0].get('status') == 'admitted') "
    "or sys.exit('training point not admitted'); "
    "ref = pts[0]['plan']; raw = ref['path']; "
    "(isinstance(raw, str) and chr(10) not in raw) or sys.exit('invalid plan path'); "
    "p = Path(raw); "
    "(not p.is_absolute() and '..' not in p.parts and not p.is_symlink() "
    "and p.is_file() and p.resolve().is_relative_to(plans)) "
    "or sys.exit('invalid plan path'); "
    "(hashlib.sha256(p.read_bytes()).hexdigest() == ref['sha256']) "
    "or sys.exit('plan sha256 mismatch'); "
    "print(raw)"
)
_READ_LIST_REV_PY = (
    "import json, sys; from pathlib import Path; "
    "e = json.loads(Path(sys.argv[1]).read_bytes()); "
    "d = e.get('data') if isinstance(e, dict) else None; "
    "r = d.get('revision') if isinstance(d, dict) else None; "
    "(isinstance(e, dict) and e.get('status') == 'success' and isinstance(d, dict) "
    "and d.get('kind') == 'queue_list' and type(r) is int and r >= 0) "
    "or sys.exit('bad queue list'); "
    "print(r)"
)
_READ_ADD_FIELD_PY = (
    "import json, sys; from pathlib import Path; "
    "e = json.loads(Path(sys.argv[1]).read_bytes()); "
    "d = e.get('data') if isinstance(e, dict) else None; "
    "k = sys.argv[2]; v = d.get(k) if isinstance(d, dict) else None; "
    "(isinstance(e, dict) and e.get('status') == 'success' and isinstance(d, dict) "
    "and d.get('kind') == 'queue_add') or sys.exit('bad queue add'); "
    "((isinstance(v, str) and bool(v) and chr(10) not in v) if k == 'job_id' "
    "else (type(v) is int and v >= 0)) or sys.exit('bad queue add field'); "
    "print(v)"
)
_TEMPLATES = {
    _FORWARD: (
        "Reproduce Network 2 forward at batch 1",
        _FORWARD_BATCH1_SETUP
        + (
            f"./kamerton bench run-routes {_APPLY_ROUTE} "
            "--workload-profile benchmarks/profiles/network-2-batch1.json "
            f"--skip-reference-check {_FORWARD_STORAGE}\n"
            f'"$py" -I -c "{_READ_FORWARD_SUMMARY_PY}" '
            '"$workspace/state/routes-summary.json" "$ROUTE" "$workspace/state" '
            '> "$workspace/forward-paths.txt"\n'
            "{ IFS= read -r STATE_DIR && IFS= read -r RESULT_BUNDLE; } "
            '< "$workspace/forward-paths.txt"\n'
            './kamerton bench reference-answer --state-root "$STATE_DIR" '
            '--plan "$RESULT_BUNDLE/plan.json" --json\n'
            './kamerton bench reference-check --state-root "$STATE_DIR" '
            '--bundle "$RESULT_BUNDLE" --json'
        ),
        (
            "Each run makes a new workspace and keeps the earlier ones. The repository stores no "
            "answer for batch 1, so the first command times the route with its check postponed "
            "(`--skip-reference-check`); `bench reference-answer` then computes the reference "
            "answer for that run, and `bench reference-check` compares the run with it. The block "
            "succeeds only if that last check passes; the check is saved separately and does not "
            "change the timed result. The range is the spread within that one run. A rerun on "
            "another day can fall outside it."
        ),
    ),
    _FORWARD_LARGE: (
        "Reproduce Network 2 forward at batch 16,384",
        _FORWARD_SETUP
        + (
            f"./kamerton bench run-routes {_APPLY_ROUTE} "
            "--workload-profile benchmarks/profiles/network-2-batch16384.json "
            f"{_FORWARD_STORAGE}"
        ),
        "",
    ),
    _TRAIN: (
        "Reproduce Network 2 AdamW32 training at batch 16,384",
        _GPU_SETUP
        + _PYTHON_SETUP
        + (
            "mkdir -p build/benchmark\n"
            "workspace=$(mktemp -d build/benchmark/preview-train.XXXXXX)\n"
            f"./kamerton bench prepare-training-plans {_APPLY_ROUTE} --observe-runtime "
            '--output-directory "$workspace/plans" '
            f'--state-root {_TRAIN_STATE} --json > "$workspace/prepare.json"\n'
            f'PLAN_PATH=$("$py" -I -c "{_SELECT_PLAN_PY}" '
            f'"$workspace/plans/training-plans.json" "$ROUTE" "{_TRAIN_POINT}" '
            '"$workspace/plans")\n'
            f"./kamerton bench queue list --state-root {_TRAIN_STATE} --json "
            '> "$workspace/queue-list.json"\n'
            f'QUEUE_REVISION=$("$py" -I -c "{_READ_LIST_REV_PY}" "$workspace/queue-list.json")\n'
            './kamerton bench queue add --plan "$PLAN_PATH" --expected-revision "$QUEUE_REVISION" '
            f'--client-request-id "preview-add-$ROUTE" --state-root {_TRAIN_STATE} --json '
            '> "$workspace/queue-add.json"\n'
            f'JOB_ID=$("$py" -I -c "{_READ_ADD_FIELD_PY}" "$workspace/queue-add.json" job_id)\n'
            f'RESULTING_REVISION=$("$py" -I -c "{_READ_ADD_FIELD_PY}" '
            '"$workspace/queue-add.json" resulting_revision)\n'
            './kamerton bench run --job-id "$JOB_ID" --expected-revision "$RESULTING_REVISION" '
            f'--client-request-id "preview-run-$ROUTE" --state-root {_TRAIN_STATE} --json'
        ),
        (
            "Each invocation creates a fresh workspace and keeps prior workspaces. "
            "The script reads `$workspace/plans/training-plans.json`, selects only point "
            f"`{_TRAIN_POINT}` for `$ROUTE`, verifies its plan SHA-256, derives `PLAN_PATH`, "
            "`QUEUE_REVISION`, `JOB_ID`, and `RESULTING_REVISION` from the fresh JSON replies, "
            "and stops immediately if the point was not admitted or any command fails."
        ),
    ),
}


def template_anchor(identity: str) -> str:
    return heading_slug(_TEMPLATES[identity][0])


def template_markdown(identities: set[str]) -> list[str]:
    if not identities:
        return []
    lines = [
        "Export `ROUTE` as the route shown in the table and `MACHINE_LOCK` as the shared "
        "absolute machine lock path. Export `GPU_DEVICE_PATH` only for GPU routes, as the "
        "verified local device directory. Run from the linked source revision.",
        "",
        "For a GPU route, save the command block as `reproduce.sh`. Export "
        "`KAMERTON_GPU_AUTHORITY` as the absolute path of the existing GPU lock shared "
        "by all jobs on this device. It must be a different file from `MACHINE_LOCK`. "
        'Run `flock --exclusive "$KAMERTON_GPU_AUTHORITY" sh ./reproduce.sh` so the '
        "benchmark inherits the held lock. If your scheduler already gives the script "
        "that exclusive lock descriptor, run the script directly; do not lock it twice. "
        "CPU routes do not need this GPU lock.",
        "",
    ]
    for identity, (heading, command, instructions) in _TEMPLATES.items():
        if identity in identities:
            lines.extend((f"## {heading}", ""))
            if instructions:
                lines.extend((instructions, ""))
            lines.extend(("```sh", command, "```", ""))
    return lines
