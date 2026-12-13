"""Exact diagnostic neuron, weight, layer, and provenance known answers."""

from std.collections import List
from std.testing import (
    assert_equal,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.diagnostics import (
    DiagnosticEvidenceDisposition,
    DiagnosticField,
    DiagnosticInspection,
)
from tests.diagnostic.diagnostic_inspection_support import (
    _CONFIGURATION_SHA256,
    _ENGINE_IDENTITY,
    _OPTIMIZER_IDENTITY,
    _metric,
    _raw_bits,
)


def _expected_snapshot_identity() raises -> String:
    # Independent runtime wire frame over this test's semantic input identities;
    # never call the production framing helper or pin a repository-file digest.
    var fields: List[String] = [
        "kamerton.diagnostic-snapshot/v1",
        _CONFIGURATION_SHA256,
        _ENGINE_IDENTITY,
        _OPTIMIZER_IDENTITY,
    ]
    var bytes = List[UInt8]()
    for field in fields:
        for byte in field.as_bytes():
            bytes.append(byte)
        bytes.append(UInt8(0))
    return _sha256_hex(bytes)


def _assert_inspection_identity_and_neuron_formulas(
    inspection: DiagnosticInspection,
) raises:
    assert_equal(
        inspection.registry_version(),
        "kamerton:diagnostics-raw-fields:1.0",
    )
    assert_equal(inspection.configuration_sha256(), _CONFIGURATION_SHA256)
    # Runtime KAT independently derived with Node crypto/OpenSSL over the
    # explicit NUL-delimited current-domain fixture frame above, not observed output.
    var expected_snapshot_identity = _expected_snapshot_identity()
    assert_equal(
        expected_snapshot_identity,
        "21b9ebebd1e5f4874d9a8ee752cc164af69a800d53a0b463a2a0e16bf2c5d166",
    )
    assert_equal(
        inspection.snapshot_identity_sha256(),
        expected_snapshot_identity,
    )
    assert_equal(inspection.metric_count(), UInt64(63))
    var activation = _metric(
        inspection, "per_neuron:0:0", DiagnosticField.activation_statistics
    )
    assert_equal(_raw_bits(activation, 0), UInt64(0x3FF5555555555555))
    assert_equal(_raw_bits(activation, 1), UInt64(0x3FF3F49C0B9AD4DC))
    assert_equal(_raw_bits(activation, 2), UInt64(0))
    assert_equal(_raw_bits(activation, 3), UInt64(0x4008000000000000))
    var gradient = _metric(
        inspection, "per_neuron:0:0", DiagnosticField.gradient_statistics
    )
    assert_equal(_raw_bits(gradient, 0), UInt64(0x3FD5555555555555))
    assert_equal(_raw_bits(gradient, 1), UInt64(0x3FFB31DC7EC2EA9E))
    assert_equal(_raw_bits(gradient, 2), UInt64(0x4008000000000000))
    assert_equal(
        _raw_bits(
            _metric(
                inspection,
                "per_neuron:0:0",
                DiagnosticField.contribution_score,
            ),
            0,
        ),
        UInt64(0x401AAAAAAAAAAAAA),
    )
    assert_equal(
        _raw_bits(
            _metric(
                inspection,
                "per_neuron:0:0",
                DiagnosticField.error_correlation_score,
            ),
            0,
        ),
        UInt64(0x3FE924924924924A),
    )
    var gate = _metric(
        inspection, "per_neuron:0:0", DiagnosticField.gate_open_rate
    )
    assert_equal(_raw_bits(gate, 0), UInt64(0x3FF0000000000000))
    assert_equal(_raw_bits(gate, 1), UInt64(0x3FEFFFA0CB346F89))


def _assert_weight_and_layer_formulas(
    inspection: DiagnosticInspection,
) raises:
    var weight = _metric(
        inspection, "per_weight_block:0:0", DiagnosticField.absolute_mean
    )
    assert_equal(_raw_bits(weight, 0), UInt64(0x3FFC000000000000))
    assert_equal(_raw_bits(weight, 1), UInt64(0x3FF0000000000000))
    var moments = _metric(
        inspection, "per_weight_block:0:0", DiagnosticField.moment_norms
    )
    assert_equal(_raw_bits(moments, 0), UInt64(0x4008000000000000))
    assert_equal(_raw_bits(moments, 1), UInt64(0x4010000000000000))
    assert_equal(
        _metric(
            inspection,
            "per_weight_block:0:0",
            DiagnosticField.quantization_error,
        )
        .disposition()
        .identifier(),
        DiagnosticEvidenceDisposition.observed.identifier(),
    )
    var layer_activation = _metric(
        inspection, "per_layer:0", DiagnosticField.activation_norm
    )
    assert_equal(_raw_bits(layer_activation, 0), UInt64(0x4000547666079BA7))
    assert_equal(
        _raw_bits(
            _metric(inspection, "per_layer:0", DiagnosticField.weight_norm),
            0,
        ),
        UInt64(0x401C48C6001F0AC0),
    )
    assert_equal(
        _raw_bits(
            _metric(
                inspection, "per_layer:0", DiagnosticField.dead_neuron_count
            ),
            0,
        ),
        UInt64(1),
    )
    assert_equal(
        _raw_bits(
            _metric(
                inspection, "per_layer:0", DiagnosticField.saturation_count
            ),
            0,
        ),
        UInt64(2),
    )
    var update = _metric(
        inspection,
        "per_weight_block:0:0",
        DiagnosticField.update_to_weight_ratio,
    )
    assert_equal(
        update.provenance_identity_sha256(),
        inspection.snapshot_identity_sha256(),
    )
