"""Source-owned semantic compatibility without protected-rule digest equality."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast, final

from ..errors import CanonicalReferenceError
from .codec import canonical_bytes
from .optimizer import OptimizerVariant, _is_muon_variant, _require_optimizer_variant

VERSION_CATEGORIES: Final = ("spec_versions", "file_format_versions", "protocol_versions")
SOURCE_VERSION_PATH: Final = "spec/assets/consumed-versions.json"
_OPAQUE_DIGEST: Final = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z", re.ASCII)
_GIT_IDENTITY: Final = re.compile(r"[0-9a-f]{40}\Z", re.ASCII)
_PAIR_SIZE: Final = 2  # Derived: one meaning name and one semantic identifier.


def require_generation_metadata(tree: object, public_commit: object, versions: object) -> None:
    """Validate source identity syntax without treating a private commit as public."""
    if type(tree) is not str or _GIT_IDENTITY.fullmatch(tree) is None:
        raise CanonicalReferenceError("reference_source_tree must be a lowercase Git tree identity")
    if public_commit is not None and (
        type(public_commit) is not str or _GIT_IDENTITY.fullmatch(public_commit) is None
    ):
        raise CanonicalReferenceError(
            "reference_public_commit must be null or lowercase Git identity"
        )
    if type(versions) is not ConsumedVersions:
        raise CanonicalReferenceError("generation requires exact consumed semantic version maps")


def _identifier(value: object) -> bool:
    return (
        type(value) is str and bool(value) and all("!" <= character <= "~" for character in value)
    )


def _require_pairs(value: object) -> None:
    if type(value) is not tuple:
        raise CanonicalReferenceError("consumed versions must be immutable ordered pairs")
    for pair in value:
        if type(pair) is not tuple or len(pair) != _PAIR_SIZE or not all(map(_identifier, pair)):
            raise CanonicalReferenceError("consumed versions require explicit semantic identifiers")
        meaning = cast(str, pair[1])
        if meaning.isdecimal() or _OPAQUE_DIGEST.fullmatch(meaning):
            raise CanonicalReferenceError("rule revisions and digests are not semantic identifiers")
    if value != tuple(sorted(set(value))) or len({pair[0] for pair in value}) != len(value):
        raise CanonicalReferenceError("consumed version meanings must be ordered and unique")


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ConsumedVersions:
    """Capture explicit immutable maps of accepted source-owned meanings."""

    spec_versions: tuple[tuple[str, str], ...]
    file_format_versions: tuple[tuple[str, str], ...]
    protocol_versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        for values in (self.spec_versions, self.file_format_versions, self.protocol_versions):
            _require_pairs(values)

    def document(self) -> dict[str, dict[str, str]]:
        """Render only the three closed semantic categories."""
        return {
            "spec_versions": dict(self.spec_versions),
            "file_format_versions": dict(self.file_format_versions),
            "protocol_versions": dict(self.protocol_versions),
        }


def consumed_versions_from_document(value: object) -> ConsumedVersions:
    """Refuse unknown categories, missing meanings and non-string identifiers."""
    if type(value) is not dict or set(value) != set(VERSION_CATEGORIES):
        raise CanonicalReferenceError("consumed version categories differ")
    document = cast(dict[str, object], value)
    fields: dict[str, tuple[tuple[str, str], ...]] = {}
    for category in VERSION_CATEGORIES:
        mapping = document[category]
        if type(mapping) is not dict or any(
            type(key) is not str or type(item) is not str for key, item in mapping.items()
        ):
            raise CanonicalReferenceError("consumed version maps must contain strings")
        fields[category] = tuple(sorted(cast(dict[str, str], mapping).items()))
    return ConsumedVersions(**fields)


def current_consumed_versions() -> ConsumedVersions:
    """Read the package-adjacent consumed semantic version declaration."""
    path = Path(__file__).with_name("consumed-versions.json")
    if path.is_symlink() or not path.is_file():
        raise CanonicalReferenceError("source-owned consumed version declaration is missing")
    payload = path.read_bytes()
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise CanonicalReferenceError(
            "source-owned consumed version declaration is invalid"
        ) from error
    if canonical_bytes(value) != payload:
        raise CanonicalReferenceError("source-owned consumed version declaration is not canonical")
    return consumed_versions_from_document(value)


def require_consumed_versions(value: object, expected: ConsumedVersions) -> None:
    """Require all and only the meanings actually interpreted by this consumer."""
    if consumed_versions_from_document(value) != expected:
        raise CanonicalReferenceError("consumed semantic, file format or protocol version differs")


def _record_versions(spec_keys: tuple[str, ...], format_keys: tuple[str, ...]) -> ConsumedVersions:
    core = current_consumed_versions().document()
    try:
        return consumed_versions_from_document(
            {
                "spec_versions": {key: core["spec_versions"][key] for key in spec_keys},
                "file_format_versions": {
                    key: core["file_format_versions"][key] for key in format_keys
                },
                "protocol_versions": {"engine": core["protocol_versions"]["engine"]},
            }
        )
    except KeyError as error:
        raise CanonicalReferenceError("record semantic declaration is incomplete") from error


def initialization_record_versions() -> ConsumedVersions:
    """Return the uniform meanings interpreted by every initialization record reader."""
    return _record_versions(
        ("graph", "initialization", "parameter_roles"),
        ("configuration", "initialization_record", "tensorpack"),
    )


def neuron_reset_event_versions(
    optimizer_variant: OptimizerVariant = "adamw32",
) -> ConsumedVersions:
    """Return the uniform meanings interpreted by every neuron reset event reader."""
    versions = _record_versions(
        (
            "graph",
            "initialization",
            "optimizer_age",
            "parameter_roles",
            "neuron_reset_prng",
            "update_cohorts",
        ),
        (
            "configuration",
            "initialization_record",
            "optimizer_fp32",
            "optimizer_q8",
            "optimizer_state",
            "neuron_reset_event",
            "neuron_reset_generation_ledger",
            "tensorpack",
        ),
    )
    _require_optimizer_variant(optimizer_variant)
    if not _is_muon_variant(optimizer_variant):
        return versions
    document = versions.document()
    document["spec_versions"].update(
        optimizer_algorithm="muon_exponential_moving_average_nesterov_newton_schulz_five_fp32_adamw_remainder_v1",
        optimizer_role_assignment="residual_swiglu_mlp_muon_hybrid_parameter_roles_v1",
        optimizer_age="muon_hybrid_cohort_products_freeze_reset_v1",
    )
    # Muon does not consume the dynamic AdamW q8 map; its remainder is always FP32.
    document["file_format_versions"].pop("optimizer_q8")
    if optimizer_variant == "muon_hybrid32":
        document["file_format_versions"]["optimizer_muon_fp32"] = (
            "muon_fp32_momentum_adamw_fp32_moments_v1"
        )
    else:
        document["file_format_versions"]["optimizer_muon_q8"] = (
            "muon_cohort_linear_q8_momentum_adamw_fp32_v1"
        )
    return consumed_versions_from_document(document)


def snapshot_record_versions(value: object, expected: ConsumedVersions) -> ConsumedVersions:
    """Revalidate an immutable record's exact semantic roster before admitting it."""
    if type(value) is not ConsumedVersions:
        raise CanonicalReferenceError("record requires exact consumed semantic version maps")
    try:
        snapshot = ConsumedVersions(
            spec_versions=value.spec_versions,
            file_format_versions=value.file_format_versions,
            protocol_versions=value.protocol_versions,
        )
    except AttributeError as error:
        raise CanonicalReferenceError("record semantic version maps are incomplete") from error
    if snapshot != expected:
        raise CanonicalReferenceError("record semantic, file format or protocol version differs")
    return snapshot
