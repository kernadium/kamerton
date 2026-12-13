//! Test-only finite observations through the existing authenticated canonical transport.

use super::{
    authentication,
    transport::{bytes, judge_with_interpreter, string},
};
use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json};
use kamerton_cryptography::sha256_hex;
use std::path::Path;

#[cfg(test)]
#[path = "optimizer_elementary/when_elementary_request_is_identified_tests.rs"]
mod when_elementary_request_is_identified_tests;

// Checking-only callback: reference arithmetic never produces an engine result or allowance.
const OBSERVE_ELEMENTARY: &str = r#"
import struct
from kamerton_canonical.random_number_generation import CanonicalNormalMath

require(set(request) == {'manifest_reference', 'numeric_mode', 'phase', 'observations'}, 'elementary request fields differ')
require(request['phase'] in ('apply01', 'apply02', 'apply03', 'apply04'), 'elementary phase differs')
payload = observed(request['observations'])
rows = json.loads(payload)
require(type(rows) is list and bool(rows), 'actual elementary observations are absent')
provider = CanonicalNormalMath()
roles = ('corrected_first.divide', 'corrected_second.divide', 'root_second.sqrt', 'adaptive_direction.divide')
matched = total = 0
mismatches = []
reference_digest = hashlib.sha256()
for parameter, operation, operands, result_bits, count in rows:
    require(type(parameter) is str and bool(parameter), 'elementary parameter name differs')
    require(operation in roles and type(count) is int and count > 0, 'elementary operation or count differs')
    require(type(operands) is list and len(operands) == (1 if operation == 'root_second.sqrt' else 2), 'elementary operand count differs')
    raw = [int(value, 16) for value in operands]
    values = [struct.unpack('<f', struct.pack('<I', value))[0] for value in raw]
    expected = provider.sqrt32(values[0]) if operation == 'root_second.sqrt' else provider.div32(*values)
    expected_bits = struct.unpack('<I', struct.pack('<f', expected))[0]
    observed_bits = int(result_bits, 16)
    reference_digest.update(struct.pack('<I', expected_bits))
    total += count
    if observed_bits == expected_bits:
        matched += count
    elif len(mismatches) < 8:
        mismatches.append({'parameter':parameter, 'operation':operation, 'operands':operands, 'observed_bits':result_bits, 'reference_bits':f'{expected_bits:08x}', 'count':count})
print(json.dumps({'manifest_sha256':reference['sha256'], 'phase':request['phase'], 'observation_sha256':hashlib.sha256(payload).hexdigest(), 'reference_identity':provider.identity, 'reference_bits_sha256':reference_digest.hexdigest(), 'unique_rows':len(rows), 'total_operations':total, 'exact_reference_matches':matched, 'mismatches':mismatches, 'scope':'finite_observation_only/not_route_admission'}, allow_nan=False, separators=(',',':')))
"#;

/// Check captured binary32 optimizer operands/results with the existing strict-math witness.
/// This reports finite observations only; it never constructs or admits a route envelope.
///
/// # Errors
/// Refuses missing interpreter, fixture/source authentication or unsupported reference inputs.
pub(crate) fn compare_optimizer_elementary_with_interpreter(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    observations: &[u8],
    interpreter: &Path,
) -> Result<ProtocolJsonValue, String> {
    judge_with_interpreter(
        OBSERVE_ELEMENTARY,
        request(
            manifest_reference,
            numeric_mode,
            apply_number,
            bytes(observations),
        ),
        interpreter,
    )
}

/// Identify one elementary judge question: the judge's own script, the manifest, mode, apply
/// and the exact observation bytes (by SHA-256 and length). Equal identities ask the same
/// question of the same judge, so a run may keep one verdict per identity.
///
/// # Errors
/// Refuses a request that has no canonical JSON form.
pub(crate) fn optimizer_elementary_request_sha256(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    observations: &[u8],
) -> Result<String, String> {
    let observation = ProtocolJsonValue::Object(
        vec![
            ("byte_count".into(), string(observations.len().to_string())),
            ("sha256".into(), string(sha256_hex(observations))),
        ]
        .into(),
    );
    let identity = ProtocolJsonValue::Object(
        vec![
            (
                "judge_sha256".into(),
                string(sha256_hex(
                    format!("{}\n{OBSERVE_ELEMENTARY}", authentication::PRELUDE).as_bytes(),
                )),
            ),
            (
                "request".into(),
                request(manifest_reference, numeric_mode, apply_number, observation),
            ),
        ]
        .into(),
    );
    Ok(sha256_hex(
        &canonicalize_protocol_json(&identity).map_err(|error| error.to_string())?,
    ))
}

fn request(
    manifest_reference: &ProtocolJsonValue,
    numeric_mode: &str,
    apply_number: u64,
    observations: ProtocolJsonValue,
) -> ProtocolJsonValue {
    ProtocolJsonValue::Object(
        vec![
            ("manifest_reference".into(), manifest_reference.clone()),
            ("numeric_mode".into(), string(numeric_mode)),
            ("phase".into(), string(format!("apply{apply_number:02}"))),
            ("observations".into(), observations),
        ]
        .into(),
    )
}
