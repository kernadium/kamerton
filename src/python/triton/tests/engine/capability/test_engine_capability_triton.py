"""Given/When/Then physical ROCm/Triton capability-query tests."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import rfc8785
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.capability_runtime import TorchCapabilityProbeOperations
from kamerton_triton.engine import EngineCapabilitySnapshot, query_capabilities
from kamerton_triton.engine.capability import capability_query as capability_query_module
from kamerton_triton.engine.capability.capability_identity import (
    PYTHON_TARGET_IDENTITY_SCHEME,
    CapabilitySnapshotError,
)
from kamerton_triton.engine.capability.capability_topology import CapabilityFactState
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor
from tests.runner.capabilities.capability_test_support import capabilities_request

pytestmark = pytest.mark.rocm

# Any AMD GPU ISA name as Torch reports it, for example gfx1151 or gfx90a:sramecc+:xnack-.
_AMD_GPU_ISA = re.compile(r"gfx[0-9a-f]{3,4}(:[a-z0-9+-]+)*")

_PRODUCER_IDENTITY = hashlib.sha256(
    b"python_triton-query-capabilities-review-candidate"
).hexdigest()
_EXPECTED_TORCH_VERSION = "2.15.0+rocm10.2.0"
_EXPECTED_TRITON_VERSION = "3.9.0"
_EXPECTED_TRITON_DISTRIBUTION = "3.9.0+git0a6e13e6.rocm10.2.0"


def _capabilities_process(directory: Path, triton_cache: Path) -> tuple[int, bytes, bytes, bytes]:
    """Answer one capabilities request as a separate process on the given Triton cache."""

    directory.mkdir()
    (directory / "request.json").write_bytes(json.dumps(capabilities_request(directory)).encode())
    completed = subprocess.run(
        (
            sys.executable,
            "-m",
            "kamerton_triton.runner",
            "capabilities",
            "--request",
            "request.json",
            "--report",
            "outputs/report.json",
        ),
        cwd=directory,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TRITON_CACHE_DIR": str(triton_cache),
        },
        capture_output=True,
        check=False,
    )
    # A failing child writes no report; its exit code and stderr say why.
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    report = (directory / "outputs/report.json").read_bytes()
    return completed.returncode, completed.stdout, completed.stderr, report


class WhenCapabilitiesAreQueriedOnThePhysicalGpu:
    def should_retain_exact_probe_evidence_for_the_complete_snapshot(
        self,
        tmp_path: Path,
    ) -> None:
        # Given: the exact ROCm 10 Torch/Triton stack and an authenticated AMD GPU device anchor
        anchor = require_gpu_anchor()
        triton_module = importlib.import_module("triton")
        selected_device = torch_backend.logical_tensor(anchor).device
        runtime_target_identity = torch.cuda.get_device_properties(selected_device).gcnArchName
        assert torch.__version__ == _EXPECTED_TORCH_VERSION
        assert triton_module.__dict__["__version__"] == _EXPECTED_TRITON_VERSION
        assert importlib.metadata.version("triton") == _EXPECTED_TRITON_DISTRIBUTION

        # When: all capability kernels and runtime topology queries execute on that device
        snapshot = query_capabilities(
            anchor, _PRODUCER_IDENTITY, probe_operations=TorchCapabilityProbeOperations()
        )

        # Then: only directly observed predicates/topology are claimed; ISA proof stays missing.
        assert type(snapshot) is EngineCapabilitySnapshot
        assert PYTHON_TARGET_IDENTITY_SCHEME == "torch_gcn_arch_name"
        assert snapshot.device_identity.target_identity.scheme == PYTHON_TARGET_IDENTITY_SCHEME
        assert snapshot.device_identity.target_identity.value == runtime_target_identity
        assert _AMD_GPU_ISA.fullmatch(runtime_target_identity) is not None
        assert tuple(
            (
                row.dtype.identifier,
                row.type_present,
                row.library_accelerated,
                row.native_matrix_core_on_this_device,
            )
            for row in snapshot.dtype_capabilities
        ) == (
            ("bf16", True, "not_claimed", "not_claimed"),
            ("fp32", True, "not_claimed", "not_claimed"),
        )
        assert snapshot.instruction_routes == ()
        assert all(
            row.library_accelerated_missing_proof and row.native_matrix_core_missing_proof
            for row in snapshot.dtype_capabilities
        )
        assert snapshot.provider_predicates.vector_instruction_route_present
        assert snapshot.provider_predicates.software_managed_shared_memory_route_present
        assert snapshot.topology.compute_unit_count.value == "20"
        assert snapshot.topology.wave_width.value == "32"
        assert snapshot.topology.shared_memory_size.value == "65536"
        cache_slots = (
            snapshot.topology.cache_hierarchy.l1.capacity,
            snapshot.topology.cache_hierarchy.l1.line_size,
            snapshot.topology.cache_hierarchy.l2.capacity,
            snapshot.topology.cache_hierarchy.l2.line_size,
            snapshot.topology.cache_hierarchy.llc.capacity,
            snapshot.topology.cache_hierarchy.llc.line_size,
        )
        assert all(slot.state is CapabilityFactState.NOT_EXPOSED for slot in cache_slots)

        artifact = snapshot.evidence_artifact
        retained_path = tmp_path / "capability-evidence.json"
        assert retained_path.write_bytes(artifact.canonical_bytes) == artifact.byte_count
        retained = retained_path.read_bytes()
        assert hashlib.sha256(retained).hexdigest() == artifact.sha256
        decoded = cast(dict[str, object], json.loads(retained))
        assert rfc8785.dumps(cast(Any, decoded)) == retained
        kernel_probes = cast(list[dict[str, object]], decoded["kernel_probes"])
        for row in kernel_probes:
            vector = cast(dict[str, object], row["vector_alu"])
            gemm = cast(dict[str, object], row["gemm"])
            assert vector["executed"] is True
            assert cast(int, vector["shared_memory_bytes"]) > 0
            assert vector["wave_width"] == 32
            assert gemm["executed"] is True
            assert gemm["matrix_instruction_non_k_dimension"] == 0
            assert vector["contraction_policy"] == gemm["contraction_policy"] == "forbid"
        topology_queries = cast(list[dict[str, object]], decoded["topology_queries"])
        assert topology_queries[4]["query_result"] == "not_exposed"
        assert topology_queries[4]["observed_incomplete_total_bytes"] == "2097152"

    def should_leave_the_anchor_reusable_after_private_publication_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: successful physical probes followed by an injected private artifact refusal
        anchor = require_gpu_anchor()
        anchor_identity = anchor.descriptor.storage_identity
        original_artifact = capability_query_module._artifact
        published: EngineCapabilitySnapshot | None = None

        def refuse_artifact(*_arguments: object) -> object:
            raise CapabilitySnapshotError("injected private artifact refusal")

        monkeypatch.setattr(capability_query_module, "_artifact", refuse_artifact)

        # When: query composition reaches that injected failure after executing the kernels
        with pytest.raises(CapabilitySnapshotError, match="injected private artifact refusal"):
            published = query_capabilities(
                anchor, _PRODUCER_IDENTITY, probe_operations=TorchCapabilityProbeOperations()
            )

        # Then: no partial snapshot escaped and the same authenticated anchor retries exactly once
        assert published is None
        assert anchor.descriptor.storage_identity == anchor_identity
        monkeypatch.setattr(capability_query_module, "_artifact", original_artifact)
        retry = query_capabilities(
            anchor, _PRODUCER_IDENTITY, probe_operations=TorchCapabilityProbeOperations()
        )
        assert type(retry) is EngineCapabilitySnapshot
        selected_device = torch_backend.logical_tensor(anchor).device
        assert (
            retry.device_identity.target_identity.value
            == torch.cuda.get_device_properties(selected_device).gcnArchName
        )


class WhenTheFirstProcessCompilesIntoAColdTritonCache:
    def should_keep_both_streams_silent_and_publish_the_warm_report_bytes(
        self, tmp_path: Path
    ) -> None:
        # Given: a physical device, an empty Triton cache and two identical capabilities requests
        if not torch.cuda.is_available():
            pytest.skip("an executable Torch CUDA/ROCm device is required")
        triton_cache = tmp_path / "triton-cache"
        triton_cache.mkdir()

        # When: the first process compiles into the cold cache and a second one runs warm
        cold = _capabilities_process(tmp_path / "cold", triton_cache)
        compiled = sorted(path.name for path in triton_cache.iterdir())
        warm = _capabilities_process(tmp_path / "warm", triton_cache)

        # Then: the cold run really compiled, both runs are silent, and the report bytes agree
        assert compiled
        assert cold[:3] == warm[:3] == (0, b"", b"")
        assert cold[3] == warm[3]
