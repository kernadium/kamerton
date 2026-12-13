"""Executable fake engine fixture emitting schema-valid ordinary reports for soak tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from kamerton_benchmark.jsonio import JsonObject
from kamerton_benchmark.soak import RouteLaunch

REPO_ROOT = Path(__file__).resolve().parents[4]
FAKE_SOURCE_BINDING: JsonObject = {
    "source_commit": None,
    "source_tree": "0" * 40,
    "source_object_format": "sha1",
    "source_input_paths": ["spec/quality-gates.json"],
    "spec_versions": {"graph": "1.0"},
    "file_format_versions": {"tensorpack": "1.0"},
    "protocol_versions": {"engine": "1.0"},
}

_FAKE_ENGINE_BODY = r"""
import gc, hashlib, json, os, struct, sys, time
from pathlib import Path
from kamerton_canonical.tensorpack import TensorDType, TensorRecord, encode_tensorpack

ID_KEYS = ("name", "contract_id", "media_type", "byte_count", "sha256")
STATE_ROLES = (
    "parameters",
    "optimizer_state_tensorpack",
    "optimizer_state",
    "neuron_reset_ledger",
)

def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def cid(item):
    return {key: item[key] for key in ID_KEYS}

def write_out(decl, payload):
    path = Path(decl["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {**decl, "byte_count": str(len(payload)), "sha256": sha256(payload)}

def base_report(req, req_bytes, outs, provenance):
    return {
        "capabilities": None,
        "contract_id": "kamerton:engine_protocol:1.0",
        "error": None,
        "exit_code": 0,
        "inputs": req["inputs"],
        "outputs": outs,
        "provenance": provenance,
        "refusal": None,
        "request_id": req["request_id"],
        "request_sha256": sha256(req_bytes),
        "requested_execution": req["requested_execution"],
        "resolved_execution": req["requested_execution"],
        "status": "success",
        "verb": req["verb"],
    }

def read_frame():
    hdr = sys.stdin.buffer.read(4)
    if len(hdr) < 4:
        return None
    size = int.from_bytes(hdr, "big")
    buf = bytearray()
    while len(buf) < size:
        chunk = sys.stdin.buffer.read(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return json.loads(bytes(buf))

def send_frame(obj):
    body = canon(obj)
    sys.stdout.buffer.write(len(body).to_bytes(4, "big") + body)
    sys.stdout.buffer.flush()

verb = sys.argv[1]
mode = os.environ.get("FAKE_MODE", "normal")
empty_prov = {
    "snapshots": [],
    "train_steps": [],
    "selftest": None,
    "source_state_configuration_sha256": None,
    "update_evidence": None,
}
if verb == "init":
    req_bytes = Path("request.json").read_bytes()
    req = json.loads(req_bytes)
    outs = [write_out(d, b"state-0") for d in req["expected_outputs"]]
    Path("outputs/report.json").write_bytes(canon(base_report(req, req_bytes, outs, empty_prov)))
elif verb == "forward":
    req_bytes = Path("request.json").read_bytes()
    req = json.loads(req_bytes)
    steps = int(Path("inputs/parameters").read_bytes().decode("ascii").split("-")[1])
    loss_val = (
        25.0 if mode == "explode" and req["request_id"].endswith("end_loss")
        else max(0.25, 2.0 - 0.1 * steps)
    )
    tpk = encode_tensorpack((
        TensorRecord(
            name="loss", dtype=TensorDType.FP32, shape=(), payload=struct.pack("<f", loss_val)
        ),
    ))
    outs = [
        write_out(d, tpk if d["name"] == "loss" else b"out")
        for d in req["expected_outputs"]
    ]
    Path("outputs/report.json").write_bytes(canon(base_report(req, req_bytes, outs, empty_prov)))
elif verb == "train":
    open_msg = read_frame()
    req_bytes = Path("request.json").read_bytes()
    req = open_msg["request"]
    sb = json.loads(Path("source-binding.json").read_bytes())
    sid = open_msg["session_id"]
    if mode == "ready-stall":
        time.sleep(30)
    if mode == "heavy-stderr":
        sys.stderr.buffer.write(b"E" * 160_000)
        sys.stderr.buffer.flush()
    for _step in range(32):
        _warm = json.loads(
            canon({
                "kind": "completed", "sequence": _step, "session_id": sid,
                "completed_work": 1, "completed_total_work": _step,
            })
        )
        del _warm
    gc.collect()
    send_frame({
        "kind": "ready", "sequence": 0, "session_id": sid,
        "initial_request_sha256": sha256(req_bytes),
        "source_binding": sb, "session_work_limit": open_msg["session_work_limit"],
    })
    total = 0
    while True:
        cmd = read_frame()
        if cmd is None:
            sys.exit(2)
        if cmd["kind"] == "run":
            if mode == "stalled" or (mode == "replay-stall" and Path.cwd().name == "warmup_replay"):
                time.sleep(30)
            elif mode == "crash-run":
                sys.exit(3)
            elif mode == "truncated":
                sys.stdout.buffer.write((200).to_bytes(4, "big") + b'{"kin')
                sys.stdout.buffer.flush()
                sys.exit(0)
            elif mode == "oversized":
                sys.stdout.buffer.write((1 << 28).to_bytes(4, "big"))
                sys.stdout.buffer.flush()
                time.sleep(30)
            elif mode == "heavy-stderr":
                sys.stderr.buffer.write(b"S" * 160_000)
                sys.stderr.buffer.flush()
            w = cmd["work_count"]
            total += w
            send_frame({
                "kind": "completed", "sequence": cmd["sequence"], "session_id": sid,
                "completed_work": w, "completed_total_work": total,
            })
        elif cmd["kind"] == "finish":
            by_name = {item["name"]: item for item in req["inputs"]}
            pairs = sum(1 for nm in by_name if nm.startswith("step_") and nm.endswith("_input"))
            outs, after_map = [], {}
            for decl in req["expected_outputs"]:
                out = write_out(decl, f"state-{total}".encode("ascii"))
                outs.append(out)
                after_map[decl["name"].removeprefix("next_")] = cid(out)
            gen0 = sha256(b"gen-0")
            prev_g = gen0 if total == 1 else sha256(f"gen-{total - 1}".encode("ascii"))
            after_g = sha256(f"gen-{total}".encode("ascii"))
            idx = (total - 1) % pairs
            prov = {
                "snapshots": [],
                "selftest": None,
                "source_state_configuration_sha256": sha256(canon(req["configuration"])),
                "train_steps": [{
                    "step_ordinal": f"{idx:08d}",
                    "loss": 0.5,
                    "incoming_parameter_generation_id": prev_g,
                    "outgoing_parameter_generation_id": after_g,
                    "input_artifact_identity": cid(by_name[f"step_{idx:08d}_input"]),
                    "target_artifact_identity": cid(by_name[f"step_{idx:08d}_target"]),
                }],
                "update_evidence": {
                    "before": {
                        "update_count": "0",
                        "parameter_generation_id": gen0,
                        **{role: cid(by_name[role]) for role in STATE_ROLES},
                    },
                    "after": {
                        "update_count": str(total),
                        "parameter_generation_id": after_g,
                        **after_map,
                    },
                    "freeze_selection_artifact_identity": cid(by_name["freeze_selection"]),
                },
            }
            rep_bytes = canon(base_report(req, req_bytes, outs, prov))
            Path("outputs/report.json").write_bytes(rep_bytes)
            send_frame({
                "kind": "finished", "sequence": cmd["sequence"], "session_id": sid,
                "completed_total_work": total,
                "report": {
                    "name": "report", "contract_id": "kamerton:engine_protocol:1.0",
                    "media_type": "application/json", "path": "outputs/report.json",
                    "byte_count": str(len(rep_bytes)), "sha256": sha256(rep_bytes),
                },
            })
            if mode == "lingering-after-finish":
                time.sleep(30)
            break
"""


def write_fake_engine(script_path: Path, *, preamble: str = "") -> Path:
    body = (
        _FAKE_ENGINE_BODY.replace("verb = sys.argv[1]", f"{preamble}verb = sys.argv[1]", 1)
        if preamble
        else _FAKE_ENGINE_BODY
    )
    script_path.write_text(f"#!{Path(sys.executable)}\n{body}", encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def fake_launch(script_path: Path, *, mode: str = "normal") -> RouteLaunch:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        (str(REPO_ROOT / "canonical-reference/src"), str(REPO_ROOT / "tools/test-harness/src"))
    )
    env["FAKE_MODE"] = mode
    return RouteLaunch(
        argv=(str(script_path),),
        env=env,
        requested_execution={
            "engine_id": "dotnet_educational",
            "backend_id": "cpu_scalar",
            "provider_id": "project_owned_scalar",
            "configuration_id": "dotnet_educational_cpu_scalar_bf16",
            "target_id": "cpu",
            "device_id": "host_cpu",
            "master_dtype": "fp32",
            "compute_dtype": "bf16",
            "accumulation_dtype": "fp32",
            "storage_dtype": "bf16",
            "materialization_permission": "forbid",
        },
        source_binding=FAKE_SOURCE_BINDING,
    )
