//! Shared retained-role transport into canonical graph comparison, never a new numerical checker.

use super::transport::{bytes, judge_with_interpreter, string};
use kamerton_contracts::v1::ProtocolJsonValue;
use std::path::Path;

const COMPARE: &str = r#"
import math
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import compare_native_graph_roles
from kamerton_canonical.runner.artifacts.phase_artifacts import phase_comparison_id

def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value

require(set(request) == {'manifest_reference', 'numeric_mode', 'phase_id', 'forward', 'backward'}, 'graph request fields differ')
phase_id = request['phase_id']
results = []
for phase in ('forward','backward'):
    own = artifacts[phase_id + '_' + phase + '_tolerance']
    asset = decode_tolerance_asset(retained(own), expected_byte_count=int(own['byte_count']), expected_sha256=own['sha256'])
    candidate = observed(request[phase])
    scope = CalibratedToleranceScope(source_root=source, calibration_data_directory=answer_directory(source, "docs/evidence/goldens/tolerance-calibration"), case_id=manifest.case_id, roster_id=manifest.roster_id, case_manifest_sha256=reference['sha256'], phase_id=phase_id, numeric_mode=manifest.numeric_mode, manifest_payload=retained(reference))
    golden = records(retained(artifacts[phase_id + '_expected_' + phase]))
    judgments = compare_native_graph_roles(asset=asset, canonical_records=golden, observed_records=records(candidate), comparison_ids={item.name:phase_comparison_id(item.name, phase=phase) for item in golden}, scope=scope, route_bindings=(), envelope_catalog=canonical_elementary_envelope_catalog())
    results.append({'phase':phase, 'manifest_sha256':reference['sha256'], 'owning_asset_sha256':own['sha256'], 'observed_sha256':hashlib.sha256(candidate).hexdigest(), 'roles':[_json_safe(dataclasses.asdict(item)) for item in judgments]})
print(json.dumps(results, allow_nan=False, separators=(',',':')))
"#;

/// Sends one phase's actual graph stores to the existing canonical judge without producing work.
///
/// # Errors
/// Refuses missing interpreter, source/fixture authentication or invalid judge response.
pub(crate) fn compare_graph_phase(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    phase_id: &str,
    forward: &[u8],
    backward: &[u8],
    interpreter: &Path,
) -> Result<ProtocolJsonValue, String> {
    judge_with_interpreter(
        COMPARE,
        ProtocolJsonValue::Object(
            vec![
                ("manifest_reference".into(), manifest_reference.clone()),
                ("numeric_mode".into(), string(numeric_mode)),
                ("phase_id".into(), string(phase_id)),
                ("forward".into(), bytes(forward)),
                ("backward".into(), bytes(backward)),
            ]
            .into(),
        ),
        interpreter,
    )
}
