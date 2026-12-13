using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.DataType;

/// <summary>Separately locatable permission-bound LAYOUT-001 copy behavior.</summary>
internal static class TensorViewMaterialization
{
    internal static MaterializedTensorView MaterializeTensorView(
        TensorView source,
        TensorMaterializationRequest request,
        MaterializationAuthorizationCapability authorization,
        IMaterializationRecordDigestAuthority recordDigestAuthority
    )
    {
        if (source is null)
        {
            throw new DataTypeException("Materialization source TensorView is missing.");
        }

        if (request is null)
        {
            throw DataTypeBindingTokens.AuthenticationFailure("Materialization request is missing.");
        }

        if (authorization is null)
        {
            throw DataTypeBindingTokens.AuthenticationFailure("Materialization authorization is missing or denied.");
        }

        if (recordDigestAuthority is null)
        {
            throw new DataTypeException("Materialization record-digest authority is missing.");
        }
        string permissionBinding = authorization.Authenticate(request);
        TensorViewClassAdmission.RequireRegistered(source.ViewClass);
        ulong bytesCopied = CheckedByteCount(source);

        TensorView destination = CopyToCanonicalDestination(source);
        TensorViewDescriptor sourceDescriptor = source.Descriptor;
        TensorViewDescriptor destinationDescriptor = destination.Descriptor;
        TensorMaterializationRecordFields fields = new(
            request.MaterializationId,
            request.Sequence,
            request.OperatorId,
            request.InputRole,
            request.ReasonId,
            permissionBinding,
            sourceDescriptor,
            sourceDescriptor.StorageIdentity,
            destinationDescriptor,
            destinationDescriptor.StorageIdentity,
            request.RequestedLayoutClass,
            destination.ViewClass,
            bytesCopied,
            sourceDigest: null,
            destinationDigest: null,
            request.PhaseIdentity
        );
        string recordDigest = recordDigestAuthority.DigestMaterializationRecord(fields);
        TensorMaterializationRecord record = new(fields, recordDigest);
        return new MaterializedTensorView(destination, record);
    }

    private static ulong CheckedByteCount(TensorView destination)
    {
        try
        {
            return checked(
                destination.Shape.ElementCount
                * checked((ulong)ElementDTypeContract.GetByteCount(destination.ElementDType))
            );
        }
        catch (OverflowException error)
        {
            throw new DataTypeException("Materialization byte count overflows checked arithmetic.", error);
        }
    }

    private static TensorView CopyToCanonicalDestination(TensorView source)
    {
        return source.ElementDType switch
        {
            ElementDType.Binary16 => CopyTyped<Half>(source),
            ElementDType.BFloat16 => CopyTyped<BFloat16>(source),
            ElementDType.Binary32 => CopyTyped<float>(source),
            ElementDType.Binary64 => CopyTyped<double>(source),
            ElementDType.Unsigned8 => CopyTyped<byte>(source),
            ElementDType.Signed8 => CopyTyped<sbyte>(source),
            ElementDType.Unsigned32 => CopyTyped<uint>(source),
            ElementDType.Unsigned64 => CopyTyped<ulong>(source),
            _ => throw new DataTypeException("Materialization source dtype is outside the closed set."),
        };
    }

    private static TensorView CopyTyped<TElement>(TensorView source)
        where TElement : unmanaged
    {
        int elementCount = RequireArrayLength(source.Shape.ElementCount);
        TElement[] destinationStorage;
        try
        {
            destinationStorage = new TElement[elementCount];
        }
        catch (OutOfMemoryException error)
        {
            throw new DataTypeException("Materialization destination allocation failed.", error);
        }

        ReadOnlySpan<TElement> sourceStorage = source.GetReadOnlyStorage<TElement>();
        Span<ulong> logicalIndices = stackalloc ulong[source.Shape.Rank];
        logicalIndices.Clear();
        for (int destinationIndex = 0; destinationIndex < destinationStorage.Length; destinationIndex++)
        {
            destinationStorage[destinationIndex] = sourceStorage[source.GetStorageIndex(logicalIndices)];
            AdvanceLogicalIndices(logicalIndices, source.Shape);
        }

        TensorView destination = TensorView.AdmitContiguous(destinationStorage, source.Shape, source.ElementDType);
        if (
            !(
                destination.ViewClass == TensorViewClass.ContiguousZeroOffsetRowMajor
                && !destination.StorageIdentity.Equals(source.StorageIdentity)
            )
        )
        {
            throw new DataTypeException("Materialized destination is not fresh canonical row-major storage.");
        }

        return destination;
    }

    private static int RequireArrayLength(ulong elementCount)
    {
        try
        {
            return checked((int)elementCount);
        }
        catch (OverflowException error)
        {
            throw new DataTypeException("Materialization destination extent exceeds the CLR array limit.", error);
        }
    }

    private static void AdvanceLogicalIndices(Span<ulong> logicalIndices, TensorShape shape)
    {
        for (int axis = logicalIndices.Length - 1; axis >= 0; axis--)
        {
            logicalIndices[axis]++;
            if (logicalIndices[axis] < shape[axis])
            {
                return;
            }

            logicalIndices[axis] = 0;
        }
    }
}
