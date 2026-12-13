using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

/// <summary>The sixteen ordered LAYOUT-001 record fields before record-digest binding.</summary>
internal sealed class TensorMaterializationRecordFields
{
    internal TensorMaterializationRecordFields(
        string materializationId,
        ulong sequence,
        string operatorId,
        string inputRole,
        TensorMaterializationReason reasonId,
        string permissionBinding,
        TensorViewDescriptor sourceDescriptor,
        StorageIdentity sourceStorageIdentity,
        TensorViewDescriptor destinationDescriptor,
        StorageIdentity destinationStorageIdentity,
        TensorViewClass requestedLayoutClass,
        TensorViewClass resolvedLayoutClass,
        ulong bytesCopied,
        string? sourceDigest,
        string? destinationDigest,
        string phaseIdentity
    )
    {
        MaterializationId = TensorMaterializationContract.RequireToken(materializationId, nameof(materializationId));
        Sequence = sequence;
        OperatorId = TensorMaterializationContract.RequireToken(operatorId, nameof(operatorId));
        InputRole = TensorMaterializationContract.RequireToken(inputRole, nameof(inputRole));
        _ = TensorMaterializationReasonContract.GetId(reasonId);
        ReasonId = reasonId;
        PermissionBinding = TensorMaterializationContract.RequireToken(permissionBinding, nameof(permissionBinding));
        SourceDescriptor = sourceDescriptor
            ?? throw new DataTypeException("Source materialization descriptor is missing.");
        SourceStorageIdentity = sourceStorageIdentity
            ?? throw new DataTypeException("Source materialization storage identity is missing.");
        DestinationDescriptor = destinationDescriptor
            ?? throw new DataTypeException("Destination materialization descriptor is missing.");
        DestinationStorageIdentity = destinationStorageIdentity
            ?? throw new DataTypeException("Destination materialization storage identity is missing.");
        RequestedLayoutClass = requestedLayoutClass;
        ResolvedLayoutClass = resolvedLayoutClass;
        BytesCopied = bytesCopied;
        SourceDigest = TensorMaterializationContract.RequireOptionalLowerSha256(sourceDigest, nameof(sourceDigest));
        DestinationDigest = TensorMaterializationContract.RequireOptionalLowerSha256(
            destinationDigest,
            nameof(destinationDigest)
        );
        PhaseIdentity = TensorMaterializationContract.RequireToken(phaseIdentity, nameof(phaseIdentity));
        ValidateDescriptors();
        ValidateLayout();
        ValidateByteCount();
    }

    internal string MaterializationId { get; }

    internal ulong Sequence { get; }

    internal string OperatorId { get; }

    internal string InputRole { get; }

    internal TensorMaterializationReason ReasonId { get; }

    internal string PermissionBinding { get; }

    internal TensorViewDescriptor SourceDescriptor { get; }

    internal StorageIdentity SourceStorageIdentity { get; }

    internal TensorViewDescriptor DestinationDescriptor { get; }

    internal StorageIdentity DestinationStorageIdentity { get; }

    internal TensorViewClass RequestedLayoutClass { get; }

    internal TensorViewClass ResolvedLayoutClass { get; }

    internal ulong BytesCopied { get; }

    internal string? SourceDigest { get; }

    internal string? DestinationDigest { get; }

    internal string PhaseIdentity { get; }

    private void ValidateByteCount()
    {
        ulong expected;
        try
        {
            expected = checked(
                DestinationDescriptor.Shape.ElementCount
                * checked((ulong)ElementDTypeContract.GetByteCount(DestinationDescriptor.ElementDType))
            );
        }
        catch (OverflowException error)
        {
            throw new DataTypeException("Materialization byte count overflows checked arithmetic.", error);
        }

        if (BytesCopied != expected)
        {
            throw new DataTypeException("Materialization byte count must equal element count times dtype width.");
        }
    }

    private void ValidateDescriptors()
    {
        if (!SourceStorageIdentity.Equals(SourceDescriptor.StorageIdentity))
        {
            throw new DataTypeException("Source storage identity must match the source descriptor.");
        }

        if (!DestinationStorageIdentity.Equals(DestinationDescriptor.StorageIdentity))
        {
            throw new DataTypeException("Destination storage identity must match the destination descriptor.");
        }

        if (!HaveEqualShape(SourceDescriptor, DestinationDescriptor))
        {
            throw new DataTypeException("Materialized destination must preserve the source logical shape.");
        }

        if (SourceDescriptor.ElementDType != DestinationDescriptor.ElementDType)
        {
            throw new DataTypeException("Materialized destination must preserve the source element dtype.");
        }

        if (SourceStorageIdentity.Equals(DestinationStorageIdentity))
        {
            throw new DataTypeException("Materialized destination must use distinct fresh storage.");
        }
    }

    private void ValidateLayout()
    {
        TensorViewClassAdmission.RequireRegistered(RequestedLayoutClass);
        TensorViewClassAdmission.RequireRegistered(ResolvedLayoutClass);
        if (RequestedLayoutClass != TensorViewClass.ContiguousZeroOffsetRowMajor)
        {
            throw new DataTypeException("Requested materialization layout must be canonical row-major.");
        }

        if (ResolvedLayoutClass != RequestedLayoutClass || DestinationDescriptor.ViewClass != ResolvedLayoutClass)
        {
            throw new DataTypeException("Resolved materialization layout must match request and destination.");
        }
    }

    private static bool HaveEqualShape(TensorViewDescriptor left, TensorViewDescriptor right)
    {
        return left.Shape == right.Shape;
    }
}

/// <summary>Complete immutable LAYOUT-001 materialization record.</summary>
internal sealed class TensorMaterializationRecord
{
    private readonly TensorMaterializationRecordFields fields;

    internal TensorMaterializationRecord(TensorMaterializationRecordFields fields, string recordDigest)
    {
        this.fields = fields ?? throw new DataTypeException("Materialization record fields are missing.");
        RecordDigest = TensorMaterializationContract.RequireLowerSha256(recordDigest, nameof(recordDigest));
    }

    internal string MaterializationId => fields.MaterializationId;

    internal ulong Sequence => fields.Sequence;

    internal string OperatorId => fields.OperatorId;

    internal string InputRole => fields.InputRole;

    internal TensorMaterializationReason ReasonId => fields.ReasonId;

    internal string PermissionBinding => fields.PermissionBinding;

    internal TensorViewDescriptor SourceDescriptor => fields.SourceDescriptor;

    internal StorageIdentity SourceStorageIdentity => fields.SourceStorageIdentity;

    internal TensorViewDescriptor DestinationDescriptor => fields.DestinationDescriptor;

    internal StorageIdentity DestinationStorageIdentity => fields.DestinationStorageIdentity;

    internal TensorViewClass RequestedLayoutClass => fields.RequestedLayoutClass;

    internal TensorViewClass ResolvedLayoutClass => fields.ResolvedLayoutClass;

    internal ulong BytesCopied => fields.BytesCopied;

    internal string? SourceDigest => fields.SourceDigest;

    internal string? DestinationDigest => fields.DestinationDigest;

    internal string PhaseIdentity => fields.PhaseIdentity;

    internal string RecordDigest { get; }
}

/// <summary>Fresh materialized view joined to its complete evidence record.</summary>
internal sealed class MaterializedTensorView
{
    internal MaterializedTensorView(TensorView destination, TensorMaterializationRecord record)
    {
        Destination = destination ?? throw new DataTypeException("Materialized destination is missing.");
        Record = record ?? throw new DataTypeException("Materialization record is missing.");
        if (
            record.DestinationDescriptor != destination.Descriptor
            || !record.DestinationStorageIdentity.Equals(destination.StorageIdentity)
            || record.ResolvedLayoutClass != destination.ViewClass
        )
        {
            throw new DataTypeException("Materialization record does not identify the returned destination.");
        }
    }

    internal TensorView Destination { get; }

    internal TensorMaterializationRecord Record { get; }
}
