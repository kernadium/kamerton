using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Closed provenance-class union resolving one capability fact.</summary>
public sealed class CapabilityEvidenceReference
{
    private CapabilityEvidenceReference(
        string provenanceClass,
        string evidencePath,
        string evidenceMediaType,
        string evidenceByteCount,
        string evidenceSha256,
        string evidenceJsonPointer,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256
    )
    {
        ProvenanceClass = provenanceClass;
        EvidencePath = CapabilityContractValidation.RequireEvidencePath(evidencePath, nameof(evidencePath));
        EvidenceMediaType = CapabilityContractValidation.RequireIdentity(evidenceMediaType, nameof(evidenceMediaType));
        EvidenceByteCount = CapabilityContractValidation.RequirePositiveUInt64(
            evidenceByteCount,
            nameof(evidenceByteCount)
        );
        EvidenceSha256 = CapabilityContractValidation.RequireSha256(evidenceSha256, nameof(evidenceSha256));
        EvidenceJsonPointer = CapabilityContractValidation.RequireJsonPointer(
            evidenceJsonPointer,
            nameof(evidenceJsonPointer)
        );
        ProducerArgv = CaptureArgv(producerArgv);
        ProducerExitCode = 0;
        ProducerIdentitySha256 = CapabilityContractValidation.RequireSha256(
            producerIdentitySha256,
            nameof(producerIdentitySha256)
        );
    }

    /// <summary>Gets the selected provenance class.</summary>
    [JsonPropertyName("provenance_class"), JsonPropertyOrder(0)]
    public string ProvenanceClass { get; }

    /// <summary>Gets the canonical output-directory-relative evidence path.</summary>
    [JsonPropertyName("evidence_path"), JsonPropertyOrder(1)]
    public string EvidencePath { get; }

    /// <summary>Gets the retained evidence media type.</summary>
    [JsonPropertyName("evidence_media_type"), JsonPropertyOrder(2)]
    public string EvidenceMediaType { get; }

    /// <summary>Gets the canonical positive-u64 evidence byte count.</summary>
    [JsonPropertyName("evidence_byte_count"), JsonPropertyOrder(3)]
    public string EvidenceByteCount { get; }

    /// <summary>Gets the lowercase SHA-256 of the retained evidence bytes.</summary>
    [JsonPropertyName("evidence_sha256"), JsonPropertyOrder(4)]
    public string EvidenceSha256 { get; }

    /// <summary>Gets the RFC 6901 pointer resolving the exact reported value.</summary>
    [JsonPropertyName("evidence_json_pointer"), JsonPropertyOrder(5)]
    public string EvidenceJsonPointer { get; }

    /// <summary>Gets the shell-free producer argument vector.</summary>
    [JsonPropertyName("producer_argv"), JsonPropertyOrder(6)]
    public IReadOnlyList<string> ProducerArgv { get; }

    /// <summary>Gets the required successful producer exit code.</summary>
    [JsonPropertyName("producer_exit_code"), JsonPropertyOrder(7)]
    public int ProducerExitCode { get; }

    /// <summary>Gets the lowercase SHA-256 of the producer source or build identity.</summary>
    [JsonPropertyName("producer_identity_sha256"), JsonPropertyOrder(8)]
    public string ProducerIdentitySha256 { get; }

    /// <summary>Gets the runtime-query identity for runtime evidence.</summary>
    [JsonPropertyName("query_id"), JsonPropertyOrder(9)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? QueryId { get; private init; }

    /// <summary>Gets the exact executed device key for runtime evidence.</summary>
    [JsonPropertyName("executed_device_identity"), JsonPropertyOrder(10)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CapabilityDeviceKey? ExecutedDeviceIdentity { get; private init; }

    /// <summary>Gets the exact closed target identity for compile-target evidence.</summary>
    [JsonPropertyName("target_identity"), JsonPropertyOrder(11)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public TargetIdentity? TargetIdentity { get; private init; }

    /// <summary>Gets the predicate evaluation bound by compile-target evidence.</summary>
    [JsonPropertyName("capability_predicate"), JsonPropertyOrder(12)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CapabilityPredicateReference? CapabilityPredicate { get; private init; }

    /// <summary>Gets the named measured-target identity.</summary>
    [JsonPropertyName("named_target_id"), JsonPropertyOrder(13)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? NamedTargetId { get; private init; }

    /// <summary>Gets the measurement identity for named-target evidence.</summary>
    [JsonPropertyName("measurement_id"), JsonPropertyOrder(14)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? MeasurementId { get; private init; }

    /// <summary>Gets the owner of the measured target fact.</summary>
    [JsonPropertyName("owner"), JsonPropertyOrder(15)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Owner { get; private init; }

    /// <summary>Gets the canonical RFC 3339 UTC expiry.</summary>
    [JsonPropertyName("expiry"), JsonPropertyOrder(16)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Expiry { get; private init; }

    /// <summary>Gets the registered hardware-debt entry identity.</summary>
    [JsonPropertyName("hardware_debt_registry_entry"), JsonPropertyOrder(17)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? HardwareDebtRegistryEntry { get; private init; }

    /// <summary>Creates an executed runtime-query evidence reference.</summary>
    public static CapabilityEvidenceReference RuntimeQuery(
        string evidencePath,
        string evidenceMediaType,
        string evidenceByteCount,
        string evidenceSha256,
        string evidenceJsonPointer,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256,
        string queryId,
        CapabilityDeviceKey executedDeviceIdentity
    )
    {
        ArgumentNullException.ThrowIfNull(executedDeviceIdentity);
        return new CapabilityEvidenceReference(
            "runtime_query",
            evidencePath,
            evidenceMediaType,
            evidenceByteCount,
            evidenceSha256,
            evidenceJsonPointer,
            producerArgv,
            producerIdentitySha256
        )
        {
            QueryId = CapabilityContractValidation.RequireIdentity(queryId, nameof(queryId)),
            ExecutedDeviceIdentity = executedDeviceIdentity,
        };
    }

    /// <summary>Creates a compile-target evidence reference.</summary>
    public static CapabilityEvidenceReference CompileTarget(
        string evidencePath,
        string evidenceMediaType,
        string evidenceByteCount,
        string evidenceSha256,
        string evidenceJsonPointer,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256,
        TargetIdentity targetIdentity,
        CapabilityPredicateReference capabilityPredicate
    )
    {
        ArgumentNullException.ThrowIfNull(targetIdentity);
        ArgumentNullException.ThrowIfNull(capabilityPredicate);
        return new CapabilityEvidenceReference(
            "compile_target",
            evidencePath,
            evidenceMediaType,
            evidenceByteCount,
            evidenceSha256,
            evidenceJsonPointer,
            producerArgv,
            producerIdentitySha256
        )
        {
            TargetIdentity = targetIdentity,
            CapabilityPredicate = capabilityPredicate,
        };
    }

    /// <summary>Creates a measured-for-named-target evidence reference.</summary>
    public static CapabilityEvidenceReference MeasuredForNamedTarget(
        string evidencePath,
        string evidenceMediaType,
        string evidenceByteCount,
        string evidenceSha256,
        string evidenceJsonPointer,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256,
        string namedTargetId,
        string measurementId,
        string owner,
        string expiry,
        string hardwareDebtRegistryEntry
    )
    {
        return new CapabilityEvidenceReference(
            "measured_for_named_target",
            evidencePath,
            evidenceMediaType,
            evidenceByteCount,
            evidenceSha256,
            evidenceJsonPointer,
            producerArgv,
            producerIdentitySha256
        )
        {
            NamedTargetId = CapabilityContractValidation.RequireIdentity(namedTargetId, nameof(namedTargetId)),
            MeasurementId = CapabilityContractValidation.RequireIdentity(measurementId, nameof(measurementId)),
            Owner = CapabilityContractValidation.RequireIdentity(owner, nameof(owner)),
            Expiry = CapabilityContractValidation.RequireRfc3339Utc(expiry, nameof(expiry)),
            HardwareDebtRegistryEntry = CapabilityContractValidation.RequireIdentity(
                hardwareDebtRegistryEntry,
                nameof(hardwareDebtRegistryEntry)
            ),
        };
    }

    private static ReadOnlyCollection<string> CaptureArgv(IReadOnlyList<string> producerArgv)
    {
        ArgumentNullException.ThrowIfNull(producerArgv);
        if (producerArgv.Count == 0)
        {
            throw new ArgumentException("Producer argv must be nonempty.", nameof(producerArgv));
        }

        string[] captured = new string[producerArgv.Count];
        for (int argumentIndex = 0; argumentIndex < producerArgv.Count; argumentIndex++)
        {
            captured[argumentIndex] = CapabilityContractValidation.RequireIdentity(
                producerArgv[argumentIndex],
                nameof(producerArgv)
            );
        }

        return Array.AsReadOnly(captured);
    }
}
