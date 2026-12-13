using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Applies the runtime's real managed-array ceiling to optimizer-owned storage.</summary>
internal static class OptimizerArrayAllocation
{
    internal static TElement[] Allocate<TElement>(ulong elementCount, string role)
    {
        int length = RequireLength(elementCount, role);
        try
        {
            return new TElement[length];
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException($"Optimizer {role} allocation failed.", error);
        }
    }

    internal static TElement[] AllocateUninitialized<TElement>(ulong elementCount, string role)
        where TElement : unmanaged
    {
        int length = RequireLength(elementCount, role);
        try
        {
            return GC.AllocateUninitializedArray<TElement>(length);
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException($"Optimizer {role} allocation failed.", error);
        }
    }

    internal static int RequireLength(ulong elementCount, string role)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(role);

        // Runtime query: Array.MaxLength is the BCL's actual single-array element ceiling.
        // Passing this check does not promise that the host has enough available memory.
        return elementCount <= (ulong)Array.MaxLength
            ? checked((int)elementCount)
            : throw new OptimizerException($"Optimizer {role} cannot be represented by one managed array.");
    }
}
