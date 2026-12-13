"""Native transaction lineage, separate from exact parameter storage fingerprints."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import final

import rfc8785

from ...configuration import OptimizerConfiguration
from ...configuration.codec import _optimizer_document, canonical_bytes
from ...data_type import FloatTensor
from ..ports import OptimizerError, OptimizerParameterRegistryPort, _require_sha256


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerPhaseContext:
    """Carry runner-authenticated original content identities across native phase composition.

    These are pre-execution logical artifact identities, not rounded operands, batch labels or
    whole-verb request identities. This internal record does not add a process wire authority.
    """

    configuration_sha256: str
    input_sha256: str
    target_sha256: str

    def __post_init__(self) -> None:
        for role, value in (
            ("configuration", self.configuration_sha256),
            ("input", self.input_sha256),
            ("target", self.target_sha256),
        ):
            _require_sha256(value, f"phase {role}", OptimizerError)


@final
@dataclass(frozen=True, slots=True)
class OptimizerOnlyContext:
    """Explicitly request native operator-only binding, with graph origin absent.

    Apply binds the actual authenticated parameter/gradient bytes and optimizer configuration.
    This is not a graph phase context and cannot establish apply/train process composition.
    """


def _generation(domain: str, fields: tuple[str, ...]) -> str:
    digest = hashlib.sha256(b"kamerton.canonical.parameter-transaction-generation/v1\0")
    for value in (domain, *fields):
        payload = value.encode("utf-8")
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def apply_generation(
    prior_generation: str,
    context: OptimizerPhaseContext,
    gradient_fingerprint: str,
    freeze_sha256: str,
) -> str:
    """Chain one apply/train transaction from the same authenticated phase-stable inputs."""

    _require_sha256(prior_generation, "prior generation", OptimizerError)
    if type(context) is not OptimizerPhaseContext:
        raise OptimizerError("phase_context must be an exact OptimizerPhaseContext")
    try:
        context = replace(context)
    except AttributeError as error:
        raise OptimizerError("phase_context must be complete") from error
    return _generation(
        "apply",
        (
            prior_generation,
            context.configuration_sha256,
            context.input_sha256,
            context.target_sha256,
            gradient_fingerprint,
            freeze_sha256,
        ),
    )


def optimizer_only_generation(
    prior_generation: str,
    configuration: OptimizerConfiguration,
    parameter_fingerprint: str,
    gradient_fingerprint: str,
    freeze_sha256: str,
) -> str:
    """Bind diagnostic-only arithmetic to its actual authenticated local inputs."""

    configuration_payload = canonical_bytes(_optimizer_document(configuration))
    return _generation(
        "optimizer-only",
        (
            prior_generation,
            hashlib.sha256(configuration_payload).hexdigest(),
            parameter_fingerprint,
            gradient_fingerprint,
            freeze_sha256,
        ),
    )


def next_apply_generation(
    lineage: tuple[str, OptimizerPhaseContext | OptimizerOnlyContext],
    configuration: OptimizerConfiguration,
    port: OptimizerParameterRegistryPort,
    operands: tuple[Mapping[str, FloatTensor], Mapping[str, FloatTensor]],
    frozen_cohorts: frozenset[int],
) -> str:
    """Bind validated gradient bytes and the exact canonical freeze-selection authority."""

    prior_generation, context = lineage
    parameters, gradients = operands
    freeze_payload = rfc8785.dumps(
        {"frozen_cohort_ordinals": [str(value) for value in sorted(frozen_cohorts)]}
    )
    freeze_sha256 = hashlib.sha256(freeze_payload).hexdigest()
    gradient_fingerprint = port.fingerprint(gradients)
    if type(context) is OptimizerOnlyContext:
        return optimizer_only_generation(
            prior_generation,
            configuration,
            port.fingerprint(parameters),
            gradient_fingerprint,
            freeze_sha256,
        )
    if type(context) is not OptimizerPhaseContext:
        raise OptimizerError("phase_context must be an exact native context")
    return apply_generation(prior_generation, context, gradient_fingerprint, freeze_sha256)
