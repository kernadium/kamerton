"""Actual ordinary init publication with explicit CPU storage standing, never GPU evidence."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from engine.parameters.initialization_authority_test_support import initialization_input
from kamerton_canonical.configuration import model_sha256
from kamerton_canonical.configuration.initialization_input import initialization_input_bytes
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    decode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
)
from kamerton_canonical.runner.protocol.initialization_record import decode_initialization_record
from optimizer.state.optimizer_state_test_support import optimizer_configuration

from kamerton_jax._internal import jax_backend, ordinary_runtime
from kamerton_jax.configuration import (
    OptimizerVariant,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_jax.runner.ordinary_init import execute_ordinary_init


def _document(directory: Path, variant: OptimizerVariant | str | None) -> dict[str, Any]:
    configuration = replace(
        optimizer_configuration(variant or "adamw32"), workload_configuration=None
    )
    if variant is None:
        configuration = replace(configuration, optimizer_configuration=None)
    execution = replace(
        configuration.execution_configuration,
        engine_id="python_jax",
        backend_id="gpu_jax",
        provider_id="project_owned_jax",
        target_id="gpu",
        device_id="hip_gpu0",
        configuration_id="jax_grad",
    )
    configuration = replace(configuration, execution_configuration=execution)
    seed = initialization_input_bytes(17)
    (directory / "seed.json").write_bytes(seed)
    formats = {
        "initial_parameters": (
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
        ),
        "initialization_record": ("kamerton:initialization:1.0", "application/json"),
    }
    if variant is not None:
        formats.update(
            {
                "initial_optimizer_state_tensorpack": formats["initial_parameters"],
                "initial_neuron_reset_ledger": (
                    "kamerton:optimizer_state:1.0",
                    "application/json",
                ),
                "initial_optimizer_state": ("kamerton:optimizer_state:1.0", "application/json"),
            }
        )
    return {
        "contract_id": "kamerton:engine_protocol:1.0",
        "request_id": "current_jax_init",
        "verb": "init",
        "output_directory": "outputs",
        "requested_execution": asdict(execution),
        "allow_substitution": False,
        "configuration": json.loads(serialize_configuration(configuration)),
        "inputs": [
            {
                "name": "initialization_input",
                "contract_id": "kamerton:engine_protocol:1.0",
                "media_type": "application/json",
                "path": "seed.json",
                "byte_count": str(len(seed)),
                "sha256": hashlib.sha256(seed).hexdigest(),
            }
        ],
        "expected_outputs": [
            {
                "name": name,
                "contract_id": contract,
                "media_type": media,
                "path": f"outputs/{name}.bin",
            }
            for name, (contract, media) in formats.items()
        ],
    }


class WhenOrdinaryInitializationRunsTheCurrentSource:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(None, id="no-optimizer"),
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid-blockwise-adamw8bit"),
        ),
    )
    def should_publish_complete_bound_artifacts_when_private_native_initialization_finishes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        variant: OptimizerVariant | str | None,
    ) -> None:
        # Given: a real request and separately authenticated seed, with only GPU selection doubled
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        monkeypatch.setattr(
            ordinary_runtime,
            "create_device_anchor",
            lambda: jax_backend.admit_host_array(np.empty((1,), dtype=np.float32)),
        )
        document = _document(tmp_path, variant)
        report_path = tmp_path / "outputs/report.json"

        # When: the owned runner admits, executes and publishes the complete ordinary init
        report = execute_ordinary_init(json.dumps(document).encode(), tmp_path, report_path)

        # Then: the report is committed, every exact reference authenticates, and lineage is acyclic
        assert report.exit_code == 0 and report_path.is_file()
        assert len(report.outputs) == (2 if variant is None else 5)
        references = {item.name: item for item in report.outputs}
        payloads = {name: (tmp_path / item.path).read_bytes() for name, item in references.items()}
        for name, payload in payloads.items():
            assert references[name].byte_count == str(len(payload))
            assert references[name].sha256 == hashlib.sha256(payload).hexdigest()
        lineage = decode_initialization_record(
            payloads["initialization_record"],
            expected_byte_count=len(payloads["initialization_record"]),
            expected_sha256=references["initialization_record"].sha256,
        )
        assert lineage.parameter_seed == "0x0000000000000011"
        assert lineage.parameter_tensorpack.sha256 == references["initial_parameters"].sha256
        configuration = optimizer_configuration(variant or "adamw32")
        assert lineage.model_sha256 == model_sha256(configuration.model_configuration)
        assert initialization_input(17).parameter_seed == 17
        if variant is not None:
            descriptor = decode_optimizer_state_artifact(
                payloads["initial_optimizer_state"],
                expected_byte_count=len(payloads["initial_optimizer_state"]),
                expected_sha256=references["initial_optimizer_state"].sha256,
            )
            ledger = decode_neuron_reset_generation_ledger(
                plan_parameter_shapes(configuration.model_configuration),
                payloads["initial_neuron_reset_ledger"],
            )
            assert (
                ledger.initialization_event_identity_sha256
                == references["initialization_record"].sha256
            )
            assert not ledger.neuron_reset_generation_entries
            assert descriptor.parameter_generation_id == lineage.parameter_generation_id
            assert (
                descriptor.state_tensorpack.sha256
                == references["initial_optimizer_state_tensorpack"].sha256
            )

    def should_publish_only_failure_report_when_original_seed_bytes_are_tampered(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Given: complete declarations but changed seed bytes after their identity was formed
        document = _document(tmp_path, "adamw32")
        (tmp_path / "seed.json").write_bytes(initialization_input_bytes(18))
        monkeypatch.setattr(
            ordinary_runtime,
            "create_device_anchor",
            lambda: pytest.fail("tampered input allocated"),
        )

        # When: bounded authentication observes the original request digest
        report = execute_ordinary_init(
            json.dumps(document).encode(), tmp_path, tmp_path / "outputs/report.json"
        )

        # Then: no output artifacts are exposed, only the honest report-first format failure
        assert report.exit_code == 4 and not report.outputs
        assert tuple(path.name for path in (tmp_path / "outputs").iterdir()) == ("report.json",)
