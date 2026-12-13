"""Retain first-witness bytes/provenance; no tolerance, verdict or calibration fields."""

import hashlib
import platform
import sys
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import torch

from kamerton_canonical.runner.artifacts.content_store import ContentAddressedBundle
from kamerton_canonical.runner.suite.generation_source import generation_source_record
from kamerton_canonical.tensorpack import TensorDType, TensorRecord
from witnesses.pytorch_lifecycle.pytorch_lifecycle_codec import SIGNED_DIGEST, UNSIGNED_DIGEST
from witnesses.pytorch_lifecycle.pytorch_lifecycle_records import StoredArray
from witnesses.pytorch_lifecycle.pytorch_lifecycle_state import LifecycleState
from witnesses.pytorch_lifecycle.pytorch_lifecycle_training import TrainingWitnessStep
from witnesses.pytorch_lifecycle.pytorch_lifecycle_transport import tensor_reference
from witnesses.pytorch_witnesses.pytorch_environment import (
    PYTORCH_ENVIRONMENT_ID,
    PYTORCH_WHEEL_SHA256,
    require_pinned_runtime,
)
from witnesses.pytorch_witnesses.pytorch_graph import WitnessTensorRecord


def _record(bundle: ContentAddressedBundle, value: StoredArray) -> dict[str, object]:
    return {
        **tensor_reference(
            bundle,
            TensorRecord(
                name=value.name,
                dtype=TensorDType[value.dtype.upper()],
                shape=value.shape,
                payload=value.payload,
            ),
        ),
        "record_identity": value.sha256,
    }


def _graph_record(bundle: ContentAddressedBundle, value: WitnessTensorRecord) -> dict[str, object]:
    return tensor_reference(
        bundle,
        TensorRecord(
            name=value.name,
            dtype=TensorDType[value.storage_dtype.upper()],
            shape=value.shape,
            payload=value.payload,
        ),
    )


def _state(bundle: ContentAddressedBundle, value: LifecycleState) -> dict[str, object]:
    return {
        "identity": value.identity,
        "configuration_identity": value.configuration_identity,
        "initialization_identity": value.initialization_identity,
        "update_count": str(value.update_count),
        "records": [_record(bundle, record) for record in value.records],
        "decoded_logical_moments": [
            _record(bundle, record) for record in value.logical_moment_records
        ],
    }


def _step(bundle: ContentAddressedBundle, value: TrainingWitnessStep) -> dict[str, object]:
    return {
        "training_input_identity": value.input_identity,
        "optimizer_input_identity": value.apply.input_identity,
        "before_state_identity": value.apply.before_identity,
        "frozen_cohorts": [str(ordinal) for ordinal in value.apply.frozen],
        "graph_leg": value.graph.leg_identity,
        "forward": [
            _graph_record(bundle, record) for record in value.graph.forward_stored.values()
        ],
        "backward": [
            _graph_record(bundle, record) for record in value.graph.backward_stored.values()
        ],
        "state": _state(bundle, value.apply.state),
    }


def runtime_provenance() -> dict[str, object]:
    require_pinned_runtime()
    return {
        "environment_id": PYTORCH_ENVIRONMENT_ID,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "byte_order": sys.byteorder,
        "installed_distribution_versions": sorted(
            {(str(value.metadata["Name"]), value.version) for value in distributions()}
        ),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "torch_wheel_sha256": PYTORCH_WHEEL_SHA256,
        "torch_build_configuration": torch.__config__.show(),
        "intraop_threads": str(torch.get_num_threads()),
        "interop_threads": str(torch.get_num_interop_threads()),
        "device": "cpu",
        "cuda_build": torch.version.cuda,
        "hip_build": torch.version.hip,
    }


def source_provenance(workspace_root: Path) -> dict[str, object]:
    lock = workspace_root / "pylock.toml"
    if lock.is_symlink() or not lock.is_file():
        raise ValueError(
            "Witness dependency lock is unavailable or redirected. Restore the declared "
            "regular lockfile; do not substitute a symlink or an unstated dependency. "
            "Dependency integrity is non-waivable."
        )
    return {
        **generation_source_record(workspace_root),
        "runtime_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "shared_format_payloads": {"signed_q8": SIGNED_DIGEST, "unsigned_q8": UNSIGNED_DIGEST},
        "shared_dependencies": [
            "canonical configuration/representation types and validators, not numerical kernels",
            "retained exact Q8 table payloads; independent table generation is not claimed",
            "supplied authenticated initialization/reset material; "
            "PRNG implementation is not claimed",
            "existing Torch graph/autograd witness; reusing it is one evaluator, not another vote",
            "NumPy representation materialization and pinned CPU Torch/ATen numerical libraries",
            "existing create-once witness evidence writer and graph-source closure",
        ],
    }
