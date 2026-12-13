"""Actual fixed-profile stored outputs and input receipts, without admission claims."""

import hashlib
from dataclasses import dataclass
from typing import Literal

from ...tensorpack import TensorRecord
from ..suite.suite_case_material import CaseInputMaterial

type CollectedToleranceProfile = Literal["A", "P", "F", "T", "H2"]
COLLECTED_TOLERANCE_PROFILES: tuple[CollectedToleranceProfile, ...] = ("A", "P", "F", "T", "H2")


@dataclass(frozen=True, slots=True)
class CollectedTolerancePhase:
    """Actual stored records and input receipts, not calibration or control dispositions."""

    profile: CollectedToleranceProfile
    phase_id: str
    families: tuple[tuple[str, tuple[TensorRecord, ...]], ...]
    input_sha256s: tuple[tuple[str, str], ...]
    payloads: tuple[tuple[str, bytes], ...] = ()


def material_input_identities(material: CaseInputMaterial) -> tuple[tuple[str, str], ...]:
    """Bind actual effective/logical operands and the separately encoded initial registry."""
    return tuple(
        (role, hashlib.sha256(payload).hexdigest())
        for role, payload in material_input_payloads(material)
    )


def material_input_payloads(material: CaseInputMaterial) -> tuple[tuple[str, bytes], ...]:
    """Keep actual numerical input bytes; fingerprints alone cannot compare calibration data."""
    return (
        ("configuration", material.configuration_payload),
        ("logical_input", material.logical_input_payload),
        ("logical_target", material.logical_target_payload),
        ("effective_input", material.effective_input_payload),
        ("effective_target", material.effective_target_payload),
        ("initial_parameters", material.initial_parameters_payload),
    )
