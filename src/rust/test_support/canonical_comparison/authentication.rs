//! One test-only Python transport prelude; all numerical decisions stay in canonical modules.

pub(super) const PRELUDE: &str = r#"
import dataclasses, hashlib, json, sys
from pathlib import Path
from kamerton_canonical.runner.protocol.artifact_identity import decode_case_manifest
from kamerton_canonical.runner.current_answers.placement import answer_directory
from kamerton_canonical.tensorpack import decode_tensorpack, TensorPackResourceBudget

source, root = map(Path, sys.argv[1:])
request = json.load(sys.stdin)
fixture_root = answer_directory(root, 'docs/evidence/goldens/v1')
def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def retained(reference):
    path = (fixture_root/reference['path']).resolve()
    require(path.is_relative_to(fixture_root.resolve()), 'retained path escaped owner')
    payload = path.read_bytes()
    require(len(payload) == int(reference['byte_count']) and hashlib.sha256(payload).hexdigest() == reference['sha256'], 'retained identity differs')
    return payload

def observed(packet):
    require(set(packet) == {'payload_hex', 'byte_count', 'sha256'}, 'observed packet fields differ')
    payload = bytes.fromhex(packet['payload_hex'])
    require(len(payload) == int(packet['byte_count']) and hashlib.sha256(payload).hexdigest() == packet['sha256'], 'observed transport identity differs')
    return payload

def records(payload):
    return decode_tensorpack(payload, expected_sha256=hashlib.sha256(payload).hexdigest(), resource_budget=TensorPackResourceBudget(maximum_file_byte_count=len(payload), maximum_tensor_count=len(payload), maximum_total_payload_byte_count=len(payload)))

reference = request['manifest_reference']
manifest = decode_case_manifest(retained(reference), expected_byte_count=int(reference['byte_count']), expected_sha256=reference['sha256'])
artifacts = {item.role: dataclasses.asdict(item) for item in manifest.artifacts}
require(manifest.numeric_mode == request['numeric_mode'], 'manifest numeric mode differs')
"#;
