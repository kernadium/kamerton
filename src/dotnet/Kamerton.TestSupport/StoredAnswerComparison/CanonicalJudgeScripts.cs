namespace Kamerton.TestSupport.StoredAnswerComparison;

/// <summary>
/// Python invocation scripts delegating all stored-answer judging to kamerton_canonical.
/// Every check uses explicit runtime errors (never Python assert statements) and rejects symlinks.
/// </summary>
internal static class CanonicalJudgeScripts
{
    private const string Helpers =
        @"
import dataclasses, hashlib, json, math, sys
from pathlib import Path
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest
from kamerton_canonical.tensorpack import TensorPackResourceBudget, decode_tensorpack

source, root = map(Path, sys.argv[1:])
request = json.load(sys.stdin)
fixture_root = answer_directory(root, 'docs/evidence/goldens/v1')
def require(condition, message):
    if not condition:
        raise RuntimeError(message)
def safe_json(val):
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, dict):
        return {key: safe_json(item) for key, item in val.items()}
    if isinstance(val, list):
        return [safe_json(item) for item in val]
    return val
def require_regular_retained(relative_path):
    require(isinstance(relative_path, str) and len(relative_path) > 0, 'retained path must be nonempty')
    relative = Path(relative_path)
    require(not relative.is_absolute() and '..' not in relative.parts and '.' not in relative.parts,
            'retained path escapes owner')
    require(not fixture_root.is_symlink() and fixture_root.is_dir(), 'fixture root is not a regular directory')
    current = fixture_root
    for part in relative.parts:
        current = current / part
        require(not current.is_symlink(), 'retained path must not traverse a symlink')
    require(current.is_file(), 'retained input is not a regular file')
    require(current.resolve().is_relative_to(fixture_root.resolve()), 'retained path escaped owner')
    return current
def retained(ref):
    relative = ref['path']
    expected = 'objects/sha256/' + ref['sha256'][:2] + '/' + ref['sha256']
    require(relative == expected, 'retained path differs from CAS address')
    path = require_regular_retained(relative)
    data = path.read_bytes()
    require(len(data) == int(ref['byte_count']), 'retained byte count differs')
    require(hashlib.sha256(data).hexdigest() == ref['sha256'], 'retained sha256 differs')
    return data
def observed(pkt):
    require(set(pkt) == {'payload_hex', 'byte_count', 'sha256'}, 'observed packet fields differ')
    data = bytes.fromhex(pkt['payload_hex'])
    require(len(data) == int(pkt['byte_count']), 'observed packet extent differs')
    require(hashlib.sha256(data).hexdigest() == pkt['sha256'], 'observed packet identity differs')
    return data
def records(data):
    budget = TensorPackResourceBudget(
        maximum_file_byte_count=len(data),
        maximum_tensor_count=len(data),
        maximum_total_payload_byte_count=len(data),
    )
    return decode_tensorpack(data, expected_sha256=hashlib.sha256(data).hexdigest(), resource_budget=budget)
";

    private const string ReferencePrelude =
        Helpers
        + @"
reference = request['manifest_reference']
manifest_bytes = retained(reference)
manifest = decode_case_manifest(
    manifest_bytes, expected_byte_count=int(reference['byte_count']), expected_sha256=reference['sha256']
)
artifacts = {item.role: dataclasses.asdict(item) for item in manifest.artifacts}
require(manifest.numeric_mode == request['numeric_mode'], 'manifest numeric mode differs')
";

    internal const string Graph =
        ReferencePrelude
        + @"
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import compare_native_graph_roles
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.runner.artifacts.phase_artifacts import phase_comparison_id

phase_id = request['phase_id']
calibration_dir = answer_directory(source, 'docs/evidence/goldens/tolerance-calibration')
results = []
for direction in ('forward', 'backward'):
    owning = artifacts[phase_id + '_' + direction + '_tolerance']
    asset = decode_tolerance_asset(
        retained(owning), expected_byte_count=int(owning['byte_count']), expected_sha256=owning['sha256']
    )
    candidate_bytes = observed(request[direction])
    golden_records = records(retained(artifacts[phase_id + '_expected_' + direction]))
    scope = CalibratedToleranceScope(
        source_root=source, calibration_data_directory=calibration_dir, case_id=manifest.case_id,
        roster_id=manifest.roster_id, case_manifest_sha256=reference['sha256'],
        phase_id=phase_id, numeric_mode=manifest.numeric_mode, manifest_payload=manifest_bytes,
    )
    judgments = compare_native_graph_roles(
        asset=asset, canonical_records=golden_records, observed_records=records(candidate_bytes),
        comparison_ids={item.name: phase_comparison_id(item.name, phase=direction) for item in golden_records},
        scope=scope, route_bindings=(), envelope_catalog=canonical_elementary_envelope_catalog(),
    )
    results.append({
        'phase': direction, 'manifest_sha256': reference['sha256'],
        'observed_sha256': hashlib.sha256(candidate_bytes).hexdigest(),
        'roles': [dataclasses.asdict(item) for item in judgments],
    })
print(json.dumps(safe_json(results), allow_nan=False, separators=(',', ':')))
";

    internal const string Phase01Capture =
        Helpers
        + @"
from kamerton_canonical.configuration import parse_configuration, validate_configuration
from kamerton_canonical.diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from kamerton_canonical.diagnostics.native_graph_comparison import compare_native_graph_roles
from kamerton_canonical.diagnostics.tolerance_asset_codec import decode_tolerance_asset
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.runner.artifacts.phase_artifacts import phase_comparison_id

require(set(request) == {'manifest', 'forward', 'backward'}, 'graph transport fields differ')
manifest_packet = request['manifest']
manifest_bytes = observed(manifest_packet)
manifest = decode_case_manifest(
    manifest_bytes, expected_byte_count=len(manifest_bytes), expected_sha256=manifest_packet['sha256']
)
artifacts = {item.role: dataclasses.asdict(item) for item in manifest.artifacts}
config_ref = artifacts['configuration']
configuration = validate_configuration(
    parse_configuration(retained(config_ref), expected_byte_count=int(config_ref['byte_count']),
                        expected_sha256=config_ref['sha256'])
)
require(configuration.workload_configuration is not None, 'graph workload is absent')
calibration_dir = answer_directory(source, 'docs/evidence/goldens/tolerance-calibration')
results = []
for direction in ('forward', 'backward'):
    owning = artifacts['phase01_' + direction + '_tolerance']
    asset = decode_tolerance_asset(
        retained(owning), expected_byte_count=int(owning['byte_count']), expected_sha256=owning['sha256']
    )
    candidate_bytes = observed(request[direction])
    golden_records = records(retained(artifacts['phase01_expected_' + direction]))
    candidate_records = records(candidate_bytes)
    if direction == 'forward' and configuration.workload_configuration.loss_identity == 'softmax_cross_entropy':
        require(sum(item.name == 'prediction' for item in candidate_records) == 1,
                'native graph output is absent or repeated')
        candidate_records = tuple(
            dataclasses.replace(item, name='logits') if item.name == 'prediction' else item
            for item in candidate_records
        )
    scope = CalibratedToleranceScope(
        source_root=source, calibration_data_directory=calibration_dir, case_id=manifest.case_id,
        roster_id=manifest.roster_id, case_manifest_sha256=manifest_packet['sha256'],
        phase_id='phase01', numeric_mode=manifest.numeric_mode, manifest_payload=manifest_bytes,
    )
    judgments = compare_native_graph_roles(
        asset=asset, canonical_records=golden_records, observed_records=candidate_records,
        comparison_ids={item.name: phase_comparison_id(item.name, phase=direction) for item in golden_records},
        scope=scope, route_bindings=(), envelope_catalog=canonical_elementary_envelope_catalog(),
    )
    results.append({
        'phase': direction, 'manifest_sha256': manifest_packet['sha256'],
        'owning_asset_sha256': owning['sha256'],
        'observed_sha256': hashlib.sha256(candidate_bytes).hexdigest(),
        'roles': [dataclasses.asdict(item) for item in judgments],
    })
print(json.dumps(safe_json(results), allow_nan=False, separators=(',', ':')))
";

    internal const string Optimizer =
        ReferencePrelude
        + @"
from kamerton_canonical.diagnostics.tolerance_calibration import CalibratedToleranceScope
from kamerton_canonical.runner.optimizer_composition.optimizer_stored_comparison import (
    OPTIMIZER_MEMBERS, compare_stored_optimizer_case_roles,
)

phase_id = request['phase']
candidate_members = [observed(item) for item in request['members']]
require(len(candidate_members) == 4, 'optimizer comparison requires four members')
calibration_dir = answer_directory(source, 'docs/evidence/goldens/tolerance-calibration')
scope = CalibratedToleranceScope(
    source_root=source, calibration_data_directory=calibration_dir, case_id=manifest.case_id,
    roster_id=manifest.roster_id, case_manifest_sha256=reference['sha256'],
    phase_id=phase_id, numeric_mode=manifest.numeric_mode, manifest_payload=manifest_bytes,
)
comparison = compare_stored_optimizer_case_roles(
    read_artifact=lambda role: retained(artifacts[role]),
    observed=dict(zip(OPTIMIZER_MEMBERS, candidate_members, strict=True)),
    scope=scope, route_bindings=(),
)
payload = {
    'phase': phase_id, 'manifest_sha256': reference['sha256'],
    'exact_failure_reason_ids': list(comparison.exact_failure_reason_ids),
    'result': dataclasses.asdict(comparison.whole_asset_result),
    'roles': [
        {'comparison_id': name, 'result': dataclasses.asdict(item)} for name, item in comparison.comparisons
    ],
}
print(json.dumps(safe_json(payload), allow_nan=False, separators=(',', ':')))
";

    // Reads registered calibration rows directly through kamerton_canonical; uses _registry_payload
    // until kamerton_canonical exposes a public calibrated-inventory reader.
    internal const string Inventory =
        @"
import json, sys
from pathlib import Path
from kamerton_canonical.diagnostics.tolerance_calibration import _registry_payload, comparison_policy
from kamerton_canonical.diagnostics.tolerance_calibration_store import registered_calibration_rows

source = Path(sys.argv[1])
policy = comparison_policy(source)
selected = {tuple(row) for row in policy['normative_value']['scope']['calibrated_inventory']}
rows = registered_calibration_rows(_registry_payload(source))
if set(rows) != selected:
    raise RuntimeError('calibrated inventory identity differs')
entries = [
    {
        'case_id': key[0], 'roster_id': key[1], 'numeric_mode': key[2],
        'phase_id': key[3], 'family': key[4], 'role': key[5],
        'comparison_id': value['comparison_id'], 'control_screen_met': bool(value['control_screen_met']),
    }
    for key, value in sorted(rows.items())
    if key[2] == 'bf16'
]
print(json.dumps(entries, allow_nan=False, separators=(',', ':')))
";
}
