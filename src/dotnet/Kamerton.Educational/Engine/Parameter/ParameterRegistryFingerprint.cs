using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.Educational.Engine.Parameter;

internal static class ParameterRegistryFingerprint
{
    internal static ParameterGenerationId Compute(ReadOnlySpan<ParameterRegistryEntry> entries)
    {
        using ParameterGenerationFingerprint fingerprint = new();
        foreach (ParameterRegistryEntry entry in entries)
        {
            fingerprint.Append(entry.Name.CanonicalName, entry.Tensor.Shape, entry.Tensor.GetReadOnlyStorage<float>());
        }

        return fingerprint.Complete(entries.Length);
    }
}
