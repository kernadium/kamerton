using System;
using System.Collections;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Engine;

/// <summary>One engine-produced gradient tensor awaiting complete registry admission.</summary>
internal sealed class GradientRegistryCandidate
{
    internal GradientRegistryCandidate(ParameterName name, TensorView tensor)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        Tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
    }

    internal ParameterName Name { get; }

    internal TensorView Tensor { get; }
}

/// <summary>One immutable name-to-owned-gradient entry in canonical GRAPH-001 order.</summary>
internal sealed class GradientRegistryEntry
{
    internal GradientRegistryEntry(ParameterName name, TensorView tensor)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        Tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
    }

    internal ParameterName Name { get; }

    internal TensorView Tensor { get; }
}

/// <summary>Complete engine-owned fp32 gradients bound to their source parameter generation.</summary>
internal sealed class GradientRegistry : IReadOnlyList<GradientRegistryEntry>
{
    private readonly GradientRegistryEntry[] entries;
    private readonly Dictionary<string, int> indicesByName;

    private GradientRegistry(GradientRegistryEntry[] entries, ParameterGenerationId sourceParameterGenerationId)
    {
        this.entries = entries;
        SourceParameterGenerationId = sourceParameterGenerationId;
        indicesByName = new Dictionary<string, int>(entries.Length, StringComparer.Ordinal);
        for (int parameterIndex = 0; parameterIndex < entries.Length; parameterIndex++)
        {
            indicesByName.Add(entries[parameterIndex].Name.CanonicalName, parameterIndex);
        }
    }

    public int Count => entries.Length;

    public GradientRegistryEntry this[int index] => entries[index];

    internal ParameterGenerationId SourceParameterGenerationId { get; }

    internal static GradientRegistry Create(
        ParameterRegistry sourceParameterRegistry,
        IReadOnlyList<GradientRegistryCandidate> gradientCandidates
    )
    {
        ArgumentNullException.ThrowIfNull(sourceParameterRegistry);
        ArgumentNullException.ThrowIfNull(gradientCandidates);
        GradientRegistryCandidate[] capturedCandidates = CaptureCandidates(
            sourceParameterRegistry.Count,
            gradientCandidates
        );
        GradientRegistryEntry[] completeEntries = BuildCompleteEntries(sourceParameterRegistry, capturedCandidates);
        return new GradientRegistry(completeEntries, sourceParameterRegistry.ParameterGenerationId);
    }

    internal TensorView GetTensor(ParameterName name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return indicesByName.TryGetValue(name.CanonicalName, out int parameterIndex)
            ? entries[parameterIndex].Tensor
            : throw new KeyNotFoundException($"Gradient registry does not contain {name.CanonicalName}.");
    }

    public IEnumerator<GradientRegistryEntry> GetEnumerator()
    {
        return ((IEnumerable<GradientRegistryEntry>)entries).GetEnumerator();
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return entries.GetEnumerator();
    }

    private static GradientRegistryCandidate[] CaptureCandidates(
        int expectedCount,
        IReadOnlyList<GradientRegistryCandidate> candidates
    )
    {
        int initialCount = candidates.Count;
        if (initialCount != expectedCount)
        {
            throw new GradientRegistryException(
                "Gradient candidate count does not match the source parameter registry."
            );
        }

        GradientRegistryCandidate[] captured = new GradientRegistryCandidate[initialCount];
        try
        {
            for (int parameterIndex = 0; parameterIndex < captured.Length; parameterIndex++)
            {
                captured[parameterIndex] = candidates[parameterIndex]
                    ?? throw new GradientRegistryException("Gradient candidate cannot be null.");
            }
        }
        catch (Exception error) when (error is ArgumentOutOfRangeException or IndexOutOfRangeException)
        {
            throw new GradientRegistryException("Gradient candidate collection changed during capture.", error);
        }

        return candidates.Count == initialCount
            ? captured
            : throw new GradientRegistryException("Gradient candidate count changed during capture.");
    }

    private static GradientRegistryEntry[] BuildCompleteEntries(
        ParameterRegistry sourceParameterRegistry,
        GradientRegistryCandidate[] candidates
    )
    {
        GradientRegistryEntry[] completeEntries = new GradientRegistryEntry[candidates.Length];
        for (int parameterIndex = 0; parameterIndex < candidates.Length; parameterIndex++)
        {
            ParameterRegistryEntry expected = sourceParameterRegistry[parameterIndex];
            GradientRegistryCandidate candidate = candidates[parameterIndex];
            ValidateCandidateRelationship(expected, candidate);
            float[] ownedValues = Allocate(candidate.Tensor.Shape.ElementCount);
            candidate.Tensor.CopyLogicalBinary32To(ownedValues);
            ValidateFiniteValues(ownedValues, candidate.Name.CanonicalName);
            completeEntries[parameterIndex] = new GradientRegistryEntry(
                expected.Name,
                TensorView.AdmitContiguous(ownedValues, expected.Tensor.Shape, ElementDType.Binary32)
            );
        }

        return completeEntries;
    }

    private static void ValidateCandidateRelationship(
        ParameterRegistryEntry expected,
        GradientRegistryCandidate candidate
    )
    {
        if (
            !string.Equals(expected.Name.CanonicalName, candidate.Name.CanonicalName, StringComparison.Ordinal)
            || !expected.Tensor.Shape.Equals(candidate.Tensor.Shape)
        )
        {
            throw new GradientRegistryException("Gradient candidate name, order, or shape does not match parameters.");
        }

        if (candidate.Tensor.ElementDType != ElementDType.Binary32)
        {
            throw new GradientRegistryException("Gradient candidates must use exact fp32 storage.");
        }
    }

    private static float[] Allocate(ulong elementCount)
    {
        try
        {
            return new float[checked((int)elementCount)];
        }
        catch (Exception error) when (error is OverflowException or OutOfMemoryException)
        {
            throw new GradientRegistryException("Gradient storage extent cannot be represented by this engine.", error);
        }
    }

    private static void ValidateFiniteValues(float[] values, string parameterName)
    {
        foreach (float value in values)
        {
            DataTypeOperations.ValidateFinite(value, $"Gradient candidate {parameterName}");
        }
    }
}

/// <summary>Signals invalid input at the complete gradient-registry boundary.</summary>
internal sealed class GradientRegistryException : ArgumentException
{
    internal GradientRegistryException(string message, Exception? innerException = null)
        : base(message, innerException) { }
}
