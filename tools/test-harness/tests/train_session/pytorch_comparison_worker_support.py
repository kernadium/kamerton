"""Synthetic one-output PyTorch comparison worker module for scored train-session tests."""

from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
WORKER_PYTHONPATH: tuple[str, ...] = (
    str(_REPO_ROOT / "canonical-reference/src"),
    str(_REPO_ROOT / "src/python/shared/src"),
    str(_REPO_ROOT / "tools/test-harness/src"),
)

_WORKER_TEMPLATE = """import hashlib, json, math, struct, sys, time
from pathlib import Path

sys.path[:0] = {paths!r}
from kamerton_benchmark.jsonio import canonical_json_bytes as encode
from kamerton_benchmark.storage.completion_bytes import (
    admitted_shape_configuration,
    fp32_parameter_extent,
)
from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
)
from kamerton_python_shared.capability.payloads import (
    CapabilityPayloadCollector,
    CapturedCapabilityEvidence,
)
from kamerton_python_shared.runner.capability_projection import project_public_capabilities
from kamerton_python_shared.runner.ordinary_session import (
    committed_report_reference,
    serve_session,
)
from kamerton_python_shared.runner.session_channels import capture_session_channels

_PRODUCER_PATH = Path({producer_path!r})
_TOPOLOGY_FACTS = (
    ("compute_unit_count", "num_physical_cores"),
    ("wave_width", "warp_size"),
    ("shared_memory_size", "shared_memory_per_block"),
    ("cache_hierarchy.l1.capacity", "l1d_cache_size"),
    ("cache_hierarchy.l1.line_size", "l1d_cache_line_size"),
    ("cache_hierarchy.l2.capacity", "l2_cache_size"),
    ("cache_hierarchy.l2.line_size", "l2_cache_line_size"),
    ("cache_hierarchy.llc.capacity", "llc_cache_size"),
    ("cache_hierarchy.llc.line_size", "llc_cache_line_size"),
)


def _master_pack(request: dict, step_value: int) -> bytes:
    model = admitted_shape_configuration(request["configuration"]).model_configuration
    extent, count, total = fp32_parameter_extent(model)
    word = struct.pack("<f", float(step_value))
    rows = [
        TensorRecord(
            name=part.name.canonical_name,
            dtype=TensorDType.FP32,
            shape=part.shape.dimensions,
            payload=word * math.prod(part.shape.dimensions),
        )
        for part in plan_parameter_shapes(model)
    ]
    return encode_tensor_records(
        sorted(rows, key=lambda row: row.name),
        TensorPackResourceBudget(
            maximum_file_byte_count=extent,
            maximum_tensor_count=count,
            maximum_total_payload_byte_count=total,
        ),
    )


def _run_capabilities() -> int:
    req_path = Path(sys.argv[sys.argv.index("--request") + 1])
    rep_path = Path(sys.argv[sys.argv.index("--report") + 1])
    req_bytes = req_path.read_bytes()
    req = json.loads(req_bytes)
    execution = req["requested_execution"]
    (decl,) = req["expected_outputs"]
    producer = json.loads(_PRODUCER_PATH.read_text(encoding="utf-8"))
    payloads = CapabilityPayloadCollector()
    roster = encode({{"fixtures": []}})
    document = {{
        "schema": "kamerton.python_pytorch_capability_evidence/v1",
        "producer": producer,
        "producer_identity_sha256": hashlib.sha256(encode(producer)).hexdigest(),
        "observations": {{
            "target_identity": {{"scheme": "torch_cpu_capability", "value": "SYNTHETIC_CPU"}},
            "runtime_api": "torch.backends.cpu.get_cpu_capability",
            "runtime_device": "cpu",
            "runtime_target_value": "SYNTHETIC_CPU",
            "dtype_observations": [
                {{
                    "dtype": dtype,
                    "expected_words": ["0x3f800000"],
                    "observed_words": ["0x3f800000"],
                    "storage_witness_passed": True,
                }}
                for dtype in ("bf16", "fp32")
            ],
        }},
        "library_observations": [
            {{"dtype": dtype, "missing_proof": "synthetic worker: no vendor trace"}}
            for dtype in ("bf16", "fp32")
        ],
        "topology_queries": [
            {{
                "fact_id": fact,
                "runtime_api": "torch.cpu.get_capabilities",
                "runtime_property": prop,
                "query_result": "not_exposed",
                "reason_code": "runtime_query_not_exposed",
            }}
            for fact, prop in _TOPOLOGY_FACTS
        ],
        "resident_forward_sequence": [
            {{"resolved_execution": execution, "status": "implemented"}}
        ],
        "prepared_build_roster": {{
            "path": payloads.retain(roster),
            "sha256": hashlib.sha256(roster).hexdigest(),
            "byte_count": str(len(roster)),
        }},
        "prepared_training_state_residency": [
            {{"resolved_execution": execution, "status": "implemented"}}
        ],
    }}
    route = (
        execution["engine_id"],
        execution["backend_id"],
        execution["provider_id"],
        execution["target_id"],
        execution["device_id"],
    )
    projected = project_public_capabilities(
        CapturedCapabilityEvidence(encode(document), payloads.snapshot()),
        route,
        decl["path"],
        tuple(sys.argv),
    )
    out_path = Path(decl["path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(projected.evidence)
    for rel_payload, payload_bytes in projected.payloads.items():
        sidecar = out_path.parent / rel_payload
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_bytes(payload_bytes)
    output = {{
        **decl,
        "byte_count": str(len(projected.evidence)),
        "sha256": hashlib.sha256(projected.evidence).hexdigest(),
    }}
    report = {{
        "capabilities": projected.capabilities,
        "contract_id": req["contract_id"],
        "error": None,
        "exit_code": 0,
        "inputs": req["inputs"],
        "outputs": [output],
        "provenance": {{
            "selftest": None,
            "snapshots": [],
            "source_state_configuration_sha256": None,
            "train_steps": [],
            "update_evidence": None,
        }},
        "refusal": None,
        "request_id": req["request_id"],
        "request_sha256": hashlib.sha256(req_bytes).hexdigest(),
        "requested_execution": execution,
        "resolved_execution": execution,
        "status": "success",
        "verb": "capabilities",
    }}
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_bytes(encode(report))
    return 0


def _run_init() -> int:
    req_path = Path(sys.argv[sys.argv.index("--request") + 1])
    rep_path = Path(sys.argv[sys.argv.index("--report") + 1])
    req_bytes = req_path.read_bytes()
    req = json.loads(req_bytes)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for decl in req["expected_outputs"]:
        if decl["name"] == "initial_parameters":
            data = _master_pack(req, 0)
        elif decl["media_type"] == "application/json":
            data = encode({{"role": decl["name"]}})
        else:
            data = f"init-{{decl['name']}}".encode("ascii")
        out_path = Path(decl["path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        outputs.append({{
            **decl,
            "byte_count": str(len(data)),
            "sha256": hashlib.sha256(data).hexdigest(),
        }})
    report = {{
        "capabilities": None,
        "contract_id": req["contract_id"],
        "error": None,
        "exit_code": 0,
        "inputs": req["inputs"],
        "outputs": outputs,
        "provenance": {{
            "selftest": None,
            "snapshots": [],
            "source_state_configuration_sha256": None,
            "train_steps": [],
            "update_evidence": None,
        }},
        "refusal": None,
        "request_id": req["request_id"],
        "request_sha256": hashlib.sha256(req_bytes).hexdigest(),
        "requested_execution": req["requested_execution"],
        "resolved_execution": req["requested_execution"],
        "status": "success",
        "verb": "init",
    }}
    rep_path.write_bytes(encode(report))
    return 0


def _descriptor_identity(item: dict) -> dict:
    return {{
        key: item[key]
        for key in ("name", "contract_id", "media_type", "byte_count", "sha256")
    }}


class _SyntheticTrainSession:
    allow_partial_finish = True

    def __init__(self, opening, report_path: Path) -> None:
        self._req_bytes = opening.request_bytes
        self._req = json.loads(self._req_bytes)
        self._report_path = report_path
        self.work_limit = opening.work_limit
        self.completed_work = 0
        self.source_binding = json.loads(Path("source-binding.json").read_text(encoding="utf-8"))

    def run(self, count: int) -> None:
        time.sleep(min(0.002 * count, 0.05))
        self.completed_work += count

    def finish(self) -> dict:
        req = self._req
        completed = self.completed_work
        inputs_by_name = {{item["name"]: item for item in req["inputs"]}}
        pair_count = sum(
            1
            for name in inputs_by_name
            if name.startswith("step_") and name.endswith("_input")
        )
        (decl,) = req["expected_outputs"]
        data = _master_pack(req, completed)
        out_path = Path(decl["path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        output = {{
            **decl,
            "byte_count": str(len(data)),
            "sha256": hashlib.sha256(data).hexdigest(),
        }}
        prev_generation = hashlib.sha256(
            b"gen-0" if completed == 1 else f"gen-{{completed - 1}}".encode("ascii")
        ).hexdigest()
        after_generation = hashlib.sha256(f"gen-{{completed}}".encode("ascii")).hexdigest()
        step_index = (completed - 1) % pair_count
        step = {{
            "step_ordinal": f"{{step_index:08d}}",
            "loss": 0.25,
            "incoming_parameter_generation_id": prev_generation,
            "outgoing_parameter_generation_id": after_generation,
            "input_artifact_identity": _descriptor_identity(
                inputs_by_name[f"step_{{step_index:08d}}_input"]
            ),
            "target_artifact_identity": _descriptor_identity(
                inputs_by_name[f"step_{{step_index:08d}}_target"]
            ),
        }}
        report = {{
            "capabilities": None,
            "contract_id": req["contract_id"],
            "error": None,
            "exit_code": 0,
            "inputs": req["inputs"],
            "outputs": [output],
            "provenance": {{
                "selftest": None,
                "snapshots": [],
                "source_state_configuration_sha256": None,
                "train_steps": [step],
                "update_evidence": None,
            }},
            "refusal": None,
            "request_id": req["request_id"],
            "request_sha256": hashlib.sha256(self._req_bytes).hexdigest(),
            "requested_execution": req["requested_execution"],
            "resolved_execution": req["requested_execution"],
            "status": "success",
            "verb": "train",
        }}
        self._report_path.parent.mkdir(parents=True, exist_ok=True)
        self._report_path.write_bytes(encode(report))
        return committed_report_reference(self._report_path, Path.cwd())

    def close(self) -> None:
        return None


def _run_session() -> int:
    report_path = (
        Path(sys.argv[sys.argv.index("--report") + 1])
        if "--report" in sys.argv
        else Path("outputs/report.json")
    )
    with capture_session_channels() as (incoming, outgoing):
        return serve_session(
            incoming,
            outgoing,
            lambda opening: _SyntheticTrainSession(opening, report_path),
        )


if __name__ == "__main__":
    if "--session" in sys.argv:
        raise SystemExit(_run_session())
    if "capabilities" in sys.argv:
        raise SystemExit(_run_capabilities())
    raise SystemExit(_run_init())
"""


def write_comparison_worker_package(repo_root: Path, producer_path: Path) -> None:
    """Write a synthetic kamerton_pytorch package for isolated scored-session protocol tests."""
    pkg_dir = repo_root / "src/python/pytorch/src/kamerton_pytorch"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text('"""Synthetic PyTorch fixture."""\n', encoding="utf-8")
    (pkg_dir / "__main__.py").write_text(
        _WORKER_TEMPLATE.format(paths=list(WORKER_PYTHONPATH), producer_path=str(producer_path)),
        encoding="utf-8",
    )
