_diagnostic_is_sha256(value) =
    value isa AbstractString && occursin(r"^[0-9a-f]{64}\z", value)

function _diagnostic_hash_text!(digest, value)
    SHA.update!(digest, codeunits(String(value)))
    SHA.update!(digest, UInt8[0])
    return nothing
end

function _diagnostic_hash_raw!(digest, value::DiagnosticRawValue)
    bits =
        value.numeric_kind === :unsigned_count ? value.count :
        reinterpret(UInt64, value.number)
    bytes = Vector{UInt8}(undef, 8)
    for offset = 0:7
        bytes[offset+1] = UInt8((bits >> (8 * offset)) & 0xff)
    end
    SHA.update!(digest, bytes)
    return nothing
end

function _diagnostic_snapshot_identity(configuration_sha, engine_sha, optimizer_sha)
    digest = SHA.SHA2_256_CTX()
    _diagnostic_hash_text!(digest, "kamerton.diagnostic-snapshot/v1")
    _diagnostic_hash_text!(digest, configuration_sha)
    _diagnostic_hash_text!(digest, engine_sha)
    _diagnostic_hash_text!(digest, something(optimizer_sha, "no_optimizer_snapshot"))
    return bytes2hex(SHA.digest!(digest))
end

_diagnostic_disposition_text(value) =
    value === :observed ? "Observed" :
    value === :no_evidence ? "NoEvidence" :
    throw(DiagnosticError(:invalid_formula_result, "diagnostic disposition is invalid"))

_diagnostic_numeric_kind_text(value) =
    value === :finite_number ? "FiniteNumber" :
    value === :unsigned_count ? "UnsignedCount" :
    throw(DiagnosticError(:invalid_formula_result, "diagnostic numeric kind is invalid"))

function _diagnostic_evaluation_identity(
    configuration_sha,
    snapshot_sha,
    subject,
    field,
    disposition,
    raw_numbers,
    provenance,
    unavailable,
)
    digest = SHA.SHA2_256_CTX()
    for value in (
        "kamerton.diagnostic-formula-evaluation/v1",
        configuration_sha,
        snapshot_sha,
        subject.canonical_identity,
        field.field_id,
        field.formula_id,
        _diagnostic_disposition_text(disposition),
        provenance === nothing ? "no_evidence" : provenance.identity_sha256,
        unavailable === nothing ? "evidence_available" : unavailable.reason_code,
        unavailable === nothing ? "evidence_available" : unavailable.message,
    )
        _diagnostic_hash_text!(digest, value)
    end
    for index in eachindex(field.components)
        component = field.components[index]
        _diagnostic_hash_text!(digest, component.identity)
        _diagnostic_hash_text!(
            digest,
            _diagnostic_numeric_kind_text(component.numeric_kind),
        )
        raw_numbers === nothing || _diagnostic_hash_raw!(digest, raw_numbers.values[index])
    end
    return bytes2hex(SHA.digest!(digest))
end

function _diagnostic_inspection_identity(configuration_sha, snapshot_sha, metrics)
    digest = SHA.SHA2_256_CTX()
    for value in (
        "kamerton.diagnostic-inspection/v1",
        _DIAGNOSTIC_FIELD_CONTRACT_ID,
        configuration_sha,
        snapshot_sha,
    )
        _diagnostic_hash_text!(digest, value)
    end
    for metric in metrics
        _diagnostic_hash_text!(digest, metric.subject_id.canonical_identity)
        _diagnostic_hash_text!(digest, metric.field.field_id)
        _diagnostic_hash_text!(digest, metric.evaluation_identity_sha256)
    end
    return bytes2hex(SHA.digest!(digest))
end
