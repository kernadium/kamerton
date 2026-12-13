"""Create-once numeric projection bundles; not installable calibration/control evidence."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import rfc8785

from kamerton_canonical.kernels.tolerance_arithmetic import TOLERANCE_PROFILES
from kamerton_canonical.runner.artifacts.content_store import (
    ContentAddressedBundle,
    ContentObjectIdentity,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import (
    JoinedProjectionRole,
    ProjectedNumericRole,
    ProjectionIdentity,
    project_numeric_roles,
)
from kamerton_canonical.tensorpack import TensorDType, encode_tensorpack


@dataclass(frozen=True, slots=True)
class GeneratedNumericProjection:
    """An existing CAS image over the supplied stores and determined pure numeric data."""

    bundle: ContentAddressedBundle
    report_reference: ContentObjectIdentity


def _row(bundle: ContentAddressedBundle, role: ProjectedNumericRole) -> dict[str, object]:
    unavailable = ["authenticated_control_outcomes", "current_inventory_admission"]
    if role.records[1][1].dtype is TensorDType.BF16:
        unavailable.append("owning_asset_permitted_count_and_current_count_admission")
    return {
        "identity": list(role.identity),
        "records": {
            label: asdict(bundle.add_object(encode_tensorpack((record,))))
            for label, record in role.records
        },
        "allowance": None if role.allowance is None else asdict(role.allowance),
        "baseline_distance": asdict(role.baseline_distance),
        "exact_kind": role.exact_kind,
        "exact_profile_stores_equal": role.exact_profile_stores_equal,
        "row_bounds": [asdict(bound) for bound in role.row_bounds],
        "bf16_variant_mismatch_counts": role.bf16_variant_mismatch_counts,
        "permitted_count": None,
        "control_screen_met": None,
        "control_evidence_status": "unavailable",
        "admission_status": "not_admitted",
        "unavailable_evidence": unavailable,
    }


def generate_numeric_projection(
    declared_roles: tuple[ProjectionIdentity, ...], inputs: tuple[JoinedProjectionRole, ...]
) -> GeneratedNumericProjection:
    """Project actual supplied stores without model evaluation, stored answers or admission."""
    roles = project_numeric_roles(declared_roles, inputs)
    bundle = ContentAddressedBundle()
    document = {
        "evidence_kind": "fixed_profile_numeric_projection",
        "status": "derived/not_admitted",
        "claim_boundary": "pure determined-law data over supplied joined raw records; "
        "capture/source/declaration authentication, owning-asset counts, control outcomes, "
        "registration and admission remain separate; not an admitted calibration registry",
        "center": "H1",
        "profiles": list(TOLERANCE_PROFILES),
        "declared_roles": [list(identity) for identity in declared_roles],
        "rows": [_row(bundle, role) for role in roles],
    }
    payload = rfc8785.dumps(cast(Any, document))
    return GeneratedNumericProjection(bundle, bundle.add_object(payload))


def write_numeric_projection(
    declared_roles: tuple[ProjectionIdentity, ...],
    inputs: tuple[JoinedProjectionRole, ...],
    output: Path,
) -> ContentObjectIdentity:
    """Publish only a new CAS image, never an installed selector or pre-existing asset."""
    if output.exists() or output.is_symlink():
        raise ValueError("numeric projection destination must be absent")
    generated = generate_numeric_projection(declared_roles, inputs)
    generated.bundle.publish(output)
    return generated.report_reference
