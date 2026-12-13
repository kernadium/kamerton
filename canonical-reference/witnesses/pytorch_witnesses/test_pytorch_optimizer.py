"""Compact evidence for the pinned CPU PyTorch AdamW witness."""

import hashlib
from collections.abc import Iterator, Mapping
from copy import deepcopy, replace
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
)
from kamerton_canonical.data_type import FloatTensor
from tests.configuration.optimizer_configuration_support import (
    optimizer_configuration as _optimizer_configuration,
)
from witnesses.pytorch_witnesses.pytorch_forward import WitnessDtype, WitnessEnvironmentError
from witnesses.pytorch_witnesses.pytorch_optimizer import (
    OptimizerDiagnosticDeltaRecord,
    PytorchOptimizerSnapshot,
    _build_torch_optimizer,
    diagnostic_optimizer_delta_record,
    pytorch_adamw_steps,
)
from witnesses.pytorch_witnesses.pytorch_optimizer_provenance import optimizer_source_identity

type TestParameterKind = Literal["matrix_weight", "normalization_scale", "bias"]
type ComparisonInputMutation = Literal["graph", "optimizer", "parameter", "gradient"]

_SHA256_HEX_LENGTH = 64
_COMPARISON_INPUT_SHA256 = {
    1: "0de62ecc11b967ec14a73800fba31c9cee79e4186ba11aaa61f048991376c2d0",
    2: "68576becd2a37ce0da3a3133eb982d7e6e05d962e821182b81914d70142a9906",
}
_DELTA_HEX = {
    1: (
        *("0x0.0p+0", "0x1.fc34864000000p-27", "0x1.fc34864000000p-27"),
        *("0x0.0p+0", "0x1.0000000000000p-23", "0x1.0000000000000p-23"),
        *("0x0.0p+0", "0x1.c000000000000p-26", "0x1.c000000000000p-26"),
    ),
    2: (
        *("0x1.8000000000000p-26", "0x1.11b3493000000p-25", "0x1.11b3493000000p-25"),
        *("0x1.0000000000000p-23", "0x1.73d70c8000000p-23", "0x1.deb84e0000000p-24"),
        *("0x1.0000000000000p-25", "0x1.dae1820000000p-25", "0x1.dae1820000000p-25"),
    ),
}

# Contract: the tiny witness inventory is independent of production parameter_specs().
_PARAMETER_CASES: tuple[tuple[str, tuple[int, ...], TestParameterKind], ...] = (
    ("input_projection.weight", (2, 2), "matrix_weight"),
    ("blocks.00000000.normalization_scale", (2,), "normalization_scale"),
    ("blocks.00000000.up_projection.weight", (3, 2), "matrix_weight"),
    ("blocks.00000000.gate_projection.weight", (3, 2), "matrix_weight"),
    ("blocks.00000000.down_projection.weight", (2, 3), "matrix_weight"),
    ("final_normalization.normalization_scale", (2,), "normalization_scale"),
    ("output_projection.weight", (2, 2), "matrix_weight"),
    ("output_projection.bias", (2,), "bias"),
)


def _configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _parameter_value(shape: tuple[int, ...], ordinal: int) -> FloatTensor:
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    return (values + np.float32(1.0 + ordinal)) * np.float32(0.03125)


def _parameters() -> dict[str, FloatTensor]:
    return {
        name: _parameter_value(shape, ordinal)
        for ordinal, (name, shape, _kind) in enumerate(_PARAMETER_CASES)
    }


def _gradients(step_number: int) -> dict[str, FloatTensor]:
    scale = np.float32(0.25 if step_number == 1 else -0.0625)
    return {
        name: (
            np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            + np.float32(1 + 16 * ordinal)
        )
        * scale
        for ordinal, (name, shape, _kind) in enumerate(_PARAMETER_CASES)
    }


def _registry_bytes(registry: Mapping[str, FloatTensor]) -> tuple[tuple[str, bytes], ...]:
    return tuple((name, tensor.tobytes(order="C")) for name, tensor in registry.items())


def _torch_registry_sha256(registry: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in registry.items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(tensor.detach().numpy().tobytes(order="C"))
    return digest.hexdigest()


def _run_snapshot(
    parameters: Mapping[str, FloatTensor],
    gradients: tuple[Mapping[str, FloatTensor], ...],
    dtype_identity: WitnessDtype,
    optimizer: OptimizerConfiguration | None = None,
) -> PytorchOptimizerSnapshot:
    return pytorch_adamw_steps(
        configuration=_configuration(),
        optimizer_configuration=optimizer or _optimizer_configuration(),
        parameter_registry=parameters,
        gradient_registries=gradients,
        dtype_identity=dtype_identity,
    )


class _ReadOnceMapping(Mapping[str, FloatTensor]):
    def __init__(self, source: Mapping[str, FloatTensor]) -> None:
        self._source = source
        self._seen: set[str] = set()

    def __getitem__(self, name: str) -> FloatTensor:
        assert name not in self._seen, f"caller mapping was reread at {name}"
        self._seen.add(name)
        return self._source[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._source)

    def __len__(self) -> int:
        return len(self._source)


class WhenThePytorchOptimizerWitnessRuns:
    @pytest.mark.parametrize(
        ("step_count", "dtype_identity"),
        ((1, "float32"), (1, "float64"), (2, "float32"), (2, "float64")),
        ids=("one-fp32", "one-f64", "two-fp32", "two-f64"),
    )
    def should_publish_complete_finite_state_for_the_requested_leg(
        self, step_count: int, dtype_identity: WitnessDtype
    ) -> None:
        # Given: the tiny complete registry and one or two fixed gradient registries
        parameters = _parameters()
        gradients = tuple(_gradients(step) for step in range(1, step_count + 1))

        # When: pinned CPU torch.optim.AdamW consumes the gradients directly
        snapshot = _run_snapshot(parameters, gradients, dtype_identity)

        # Then: all three maps share the complete identity, shape, dtype, and finiteness
        expected_names = tuple(name for name, _shape, _kind in _PARAMETER_CASES)
        expected_dtype = torch.float32 if dtype_identity == "float32" else torch.float64
        assert snapshot.pytorch_optimizer_witness_id == "pytorch_2_15_0_cpu_adamw_diagnostic_v1"
        assert len(snapshot.comparison_input_sha256) == _SHA256_HEX_LENGTH
        assert snapshot.step_count == step_count
        assert tuple(snapshot.parameter_registry) == expected_names
        assert tuple(snapshot.first_moment) == expected_names
        assert tuple(snapshot.second_moment) == expected_names
        for registry in (
            snapshot.parameter_registry,
            snapshot.first_moment,
            snapshot.second_moment,
        ):
            for tensor in registry.values():
                assert tensor.dtype == expected_dtype
                assert tensor.device.type == "cpu"
                assert bool(torch.isfinite(tensor).all())
        for name, shape, _kind in _PARAMETER_CASES:
            assert tuple(snapshot.parameter_registry[name].shape) == shape
            assert tuple(snapshot.first_moment[name].shape) == shape
            assert tuple(snapshot.second_moment[name].shape) == shape

    def should_leave_every_caller_owned_registry_byte_unchanged(self) -> None:
        # Given: mutable parameter and two-gradient registries with captured source bytes
        parameter_source = _parameters()
        gradient_sources = (_gradients(1), _gradients(2))
        before = (
            _registry_bytes(parameter_source),
            *(_registry_bytes(gradient_registry) for gradient_registry in gradient_sources),
        )
        parameters = _ReadOnceMapping(parameter_source)
        gradients = tuple(_ReadOnceMapping(registry) for registry in gradient_sources)

        # When: the reporter snapshots once before running all three legs
        diagnostic_optimizer_delta_record(
            configuration=_configuration(),
            optimizer_configuration=_optimizer_configuration(),
            parameter_registry=parameters,
            gradient_registries=gradients,
        )

        # Then: it neither rereads a mapping nor mutates caller-owned tensor storage
        assert before == (
            _registry_bytes(parameter_source),
            *(_registry_bytes(gradient_registry) for gradient_registry in gradient_sources),
        )


class WhenThePytorchMomentStateAdvancesTwice:
    @pytest.mark.parametrize("dtype_identity", ("float32", "float64"), ids=("fp32", "f64"))
    def should_map_exp_avg_and_exp_avg_sq_to_their_named_moments(
        self, dtype_identity: WitnessDtype
    ) -> None:
        # Given: per-parameter-distinct gradients and beta values that are exact binary fractions
        parameters = {
            name: np.zeros(shape, dtype=np.float32) for name, shape, _kind in _PARAMETER_CASES
        }
        gradients = (_gradients(1), _gradients(2))
        optimizer = replace(
            _optimizer_configuration(),
            learning_rate=0.125,
            beta_one=0.5,
            beta_two=0.25,
            optimizer_epsilon=0.125,
            weight_decay=0.0,
        )

        # When: Torch AdamW consumes the two fixed nonzero gradient registries
        snapshot = _run_snapshot(parameters, gradients, dtype_identity, optimizer)

        # Then: each named state map and the updated parameters match independent exact arithmetic
        for name, _shape, _kind in _PARAMETER_CASES:
            dtype = snapshot.first_moment[name].dtype
            first_gradient = torch.from_numpy(gradients[0][name]).to(dtype)
            second_gradient = torch.from_numpy(gradients[1][name]).to(dtype)
            assert torch.equal(
                snapshot.first_moment[name],
                first_gradient * 0.25 + second_gradient * 0.5,
            )
            assert torch.equal(
                snapshot.second_moment[name],
                first_gradient.square() * 0.1875 + second_gradient.square() * 0.75,
            )
        assert (
            _torch_registry_sha256(snapshot.parameter_registry)
            == {
                "float32": "056536a47170173069d784de1e4e75267f000dbf643346512af88302a5cebdc4",
                "float64": "452bd7cadc40f244cbb25d23bc5e6217394367794194331d486067fe340ba64f",
            }[dtype_identity]
        )


class WhenZeroGradientsReachThePytorchDecayGroups:
    def should_decay_matrices_and_norm_scales_but_not_the_output_bias(self) -> None:
        # Given: every parameter is one, every gradient is zero, and decay fraction is one eighth
        parameters = {
            name: np.ones(shape, dtype=np.float32) for name, shape, _kind in _PARAMETER_CASES
        }
        gradients = ({name: np.zeros_like(tensor) for name, tensor in parameters.items()},)
        optimizer = replace(_optimizer_configuration(), learning_rate=0.25, weight_decay=0.5)

        # When: Torch AdamW applies its independently grouped decay-first step
        snapshot = _run_snapshot(parameters, gradients, "float32", optimizer)

        # Then: the canonical kind policy selects only the head bias for no decay
        for name, _shape, kind in _PARAMETER_CASES:
            expected = 1.0 if kind == "bias" else 0.875
            assert torch.equal(
                snapshot.parameter_registry[name],
                torch.full_like(snapshot.parameter_registry[name], expected),
            )


class WhenTheTorchAdamWRouteIsConstructed:
    def should_pin_complete_kwargs_and_ordered_two_group_membership(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: independently named Torch parameters and a constructor spy
        configuration = _configuration()
        optimizer_configuration = _optimizer_configuration()
        parameters = {
            name: torch.nn.Parameter(torch.from_numpy(value.copy()))
            for name, value in _parameters().items()
        }
        constructor = Mock(wraps=torch.optim.AdamW)
        monkeypatch.setattr(torch.optim, "AdamW", constructor)

        # When: the witness constructs its exact AdamW route
        optimizer = _build_torch_optimizer(configuration, optimizer_configuration, parameters)

        # Then: every constructor option and both ordered groups are pinned
        call = constructor.call_args
        assert call.kwargs == {
            "lr": optimizer_configuration.learning_rate,
            "betas": (optimizer_configuration.beta_one, optimizer_configuration.beta_two),
            "eps": optimizer_configuration.optimizer_epsilon,
            "weight_decay": optimizer_configuration.weight_decay,
            **dict.fromkeys(
                ("amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused"),
                False,
            ),
        }
        names_by_identity = {id(parameter): name for name, parameter in parameters.items()}
        expected_decay = tuple(name for name, _shape, kind in _PARAMETER_CASES if kind != "bias")
        assert tuple(names_by_identity[id(value)] for value in call.args[0]) == expected_decay
        observed_groups = tuple(
            (
                group["weight_decay"],
                tuple(names_by_identity[id(value)] for value in group["params"]),
            )
            for group in optimizer.param_groups
        )
        assert observed_groups == (
            (optimizer_configuration.weight_decay, expected_decay),
            (0.0, ("output_projection.bias",)),
        )


class WhenTheOptimizerWitnessRuntimeDrifts:
    def should_reuse_the_pinned_cpu_attestation_before_stepping(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: complete inputs in a process reporting a different Torch version
        parameters = _parameters()
        gradients = (_gradients(1),)
        monkeypatch.setattr(torch, "__version__", "2.12.0+cpu")

        # When: the optimizer witness loads private parameters through the shared attestation
        # Then: it refuses before constructing or stepping torch.optim.AdamW
        with pytest.raises(WitnessEnvironmentError, match=r"requires Torch 2\.15\.0\+cpu"):
            _run_snapshot(parameters, gradients, "float32")


class WhenThreeOptimizerLegsAreCompared:
    @pytest.mark.parametrize("step_count", (1, 2), ids=("one-step", "two-steps"))
    def should_report_all_pairwise_deltas_without_a_tolerance_verdict(
        self, step_count: int
    ) -> None:
        # Given: one configuration, initial registry, and exact fixed-gradient sequence
        configuration = _configuration()
        optimizer = _optimizer_configuration()
        parameters = _parameters()
        gradients = tuple(_gradients(step) for step in range(1, step_count + 1))
        # When: the reporter itself runs the canonical, Torch-fp32, and Torch-f64 legs
        record = diagnostic_optimizer_delta_record(
            configuration=configuration,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
            gradient_registries=gradients,
        )
        # Then: provenance and finite three-way distances are present, with no adjudication field
        assert isinstance(record, OptimizerDiagnosticDeltaRecord)
        assert record.optimizer_variant == "adamw32"
        assert record.canonical_numerics_id == "canonical_r32_pinned_numpy_2_5_5_v1"
        assert (
            record.source_commit,
            record.source_dirty,
        ) == optimizer_source_identity()
        assert record.pytorch_optimizer_witness_id == ("pytorch_2_15_0_cpu_adamw_diagnostic_v1")
        assert record.pytorch_wheel_sha256 == (
            "f089c94912c955269a20e5fee6b6a371209b610849c9ece26e908a748d87a723"
        )
        assert record.comparison_input_sha256 == _COMPARISON_INPUT_SHA256[step_count]
        assert record.step_count == step_count
        observed_delta_hex = tuple(
            value.hex()
            for deltas in (
                record.parameter_registry_deltas,
                record.first_moment_deltas,
                record.second_moment_deltas,
            )
            for value in (
                deltas.canonical_to_pytorch_float32,
                deltas.canonical_to_pytorch_float64,
                deltas.pytorch_float32_to_float64,
            )
        )
        assert observed_delta_hex == _DELTA_HEX[step_count]
        assert not any(hasattr(record, name) for name in ("passed", "tolerance", "verdict"))


class WhenAComparisonInputChanges:
    @pytest.mark.parametrize(
        "mutation",
        ("graph", "optimizer", "parameter", "gradient"),
        ids=("graph", "optimizer", "parameter", "gradient"),
    )
    def should_change_the_bound_input_digest(self, mutation: ComparisonInputMutation) -> None:
        # Given: a baseline comparison and private copies of each input class
        configuration = _configuration()
        optimizer = _optimizer_configuration()
        parameters = _parameters()
        gradients = (_gradients(1),)
        baseline = diagnostic_optimizer_delta_record(
            configuration=configuration,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
            gradient_registries=gradients,
        )
        changed_configuration = configuration
        changed_optimizer = optimizer
        changed_parameters = deepcopy(parameters)
        changed_gradients = deepcopy(gradients)
        if mutation == "graph":
            changed_configuration = replace(configuration, rms_epsilon=1.0e-5)
        elif mutation == "optimizer":
            changed_optimizer = replace(optimizer, weight_decay=0.2)
        elif mutation == "parameter":
            changed_parameters["output_projection.weight"][0, 0] += np.float32(0.125)
        else:
            changed_gradients[0]["output_projection.weight"][0, 0] += np.float32(0.125)

        # When: the reporter reruns from the adjacent changed request
        changed = diagnostic_optimizer_delta_record(
            configuration=changed_configuration,
            optimizer_configuration=changed_optimizer,
            parameter_registry=changed_parameters,
            gradient_registries=changed_gradients,
        )

        # Then: the report identity distinguishes the two computations before any delta verdict
        assert changed.comparison_input_sha256 != baseline.comparison_input_sha256
