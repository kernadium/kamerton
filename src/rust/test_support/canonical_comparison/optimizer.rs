//! Shared test-only state transport into the existing canonical optimizer judge.

use super::transport::{OptimizerComparisonScope, judge_with_interpreter, optimizer_request};
use kamerton_contracts::v1::ProtocolJsonValue;
use std::path::Path;

pub(super) const COMPARE: &str = r#"
from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.optimizer.ports import optimizer_parameter_specifications
from kamerton_canonical.optimizer.tolerance.tolerance_asset_codec import decode_optimizer_tolerance_asset
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    OPTIMIZER_MEMBERS, compare_stored_optimizer_case, compare_stored_optimizer_case_roles, optimizer_configuration,
)

require(set(request) == {'manifest_reference', 'numeric_mode', 'phase', 'include_roles', 'members'}, 'optimizer request fields differ')
phase = request['phase']
candidate = [observed(item) for item in request['members']]
require(len(candidate) == 4, 'optimizer candidate member count differs')
scope = CalibratedToleranceScope(source_root=source, calibration_data_directory=answer_directory(source, "docs/evidence/goldens/tolerance-calibration"), case_id=manifest.case_id, roster_id=manifest.roster_id, case_manifest_sha256=reference['sha256'], phase_id=phase, numeric_mode=manifest.numeric_mode, manifest_payload=retained(reference))
observed_map = dict(zip(OPTIMIZER_MEMBERS, candidate, strict=True))
def match_master_role_identities(parameter_specs, master_parameters):
    require(len(parameter_specs) == len(master_parameters), f'master parameter count differs: expected {len(parameter_specs)}, got {len(master_parameters)}')
    matched = {}
    for spec, row in zip(parameter_specs, master_parameters, strict=True):
        expected_id = f'{spec.name}.master_parameter'
        require(row.comparison_id == expected_id, f'master parameter comparison_id {row.comparison_id!r} disagrees with expected {expected_id!r}')
        matched[row.comparison_id] = ('masters', spec.name)
    return matched

if request['include_roles']:
    comparison = compare_stored_optimizer_case_roles(read_artifact=lambda role: retained(artifacts[role]), observed=observed_map, scope=scope, route_bindings=())
    asset_payload = retained(artifacts[phase + '_optimizer_tolerance'])
    asset = decode_optimizer_tolerance_asset(asset_payload, expected_byte_count=len(asset_payload), expected_sha256=hashlib.sha256(asset_payload).hexdigest())
    parameter_specs = optimizer_parameter_specifications(plan_parameter_shapes(optimizer_configuration(retained(artifacts['configuration'])).model_configuration))
    role_identities = {
        **match_master_role_identities(parameter_specs, asset.master_parameters),
        **{row.comparison_id: ('moments', row.comparison_id) for row in (*asset.first_moments, *asset.second_moments)},
        asset.first_beta_product.comparison_id: ('cohort', asset.first_beta_product.comparison_id),
        asset.second_beta_product.comparison_id: ('cohort', asset.second_beta_product.comparison_id),
    }
    result = {
        'phase': phase,
        'manifest_sha256': reference['sha256'],
        'observed_sha256': [hashlib.sha256(item).hexdigest() for item in candidate],
        'exact_failure_reason_ids': list(comparison.exact_failure_reason_ids),
        'result': dataclasses.asdict(comparison.whole_asset_result),
        'roles': [{'comparison_id': name, 'family': role_identities[name][0], 'role': role_identities[name][1], 'result': dataclasses.asdict(item)} for name, item in comparison.comparisons],
    }
else:
    result = compare_stored_optimizer_case(read_artifact=lambda role: retained(artifacts[role]), observed=observed_map, scope=scope)
print(json.dumps(result, allow_nan=False, separators=(',',':')))
"#;

/// Sends actual optimizer members to the same judge through an explicitly supplied interpreter.
/// The owner fixture root, canonical source authentication and judge body are unchanged.
///
/// # Errors
/// Refuses missing interpreter, source/fixture authentication or invalid judge response.
pub(crate) fn compare_optimizer_with_mode(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    members: &[Vec<u8>; 4],
    scope: OptimizerComparisonScope,
    interpreter: &Path,
) -> Result<ProtocolJsonValue, String> {
    judge_with_interpreter(
        COMPARE,
        optimizer_request(
            manifest_reference,
            numeric_mode,
            apply_number,
            members,
            scope,
        ),
        interpreter,
    )
}
