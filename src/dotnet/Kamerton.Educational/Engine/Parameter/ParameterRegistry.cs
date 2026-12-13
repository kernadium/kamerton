using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;

namespace Kamerton.Educational.Engine.Parameter;

/// <summary>One caller-supplied random matrix awaiting complete registry admission.</summary>
internal sealed class InitialMatrixCandidate
{
    internal InitialMatrixCandidate(ParameterName name, TensorView tensor)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        Tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
    }

    internal ParameterName Name { get; }

    internal TensorView Tensor { get; }
}

/// <summary>One immutable name-to-owned-tensor entry in canonical GRAPH-001 order.</summary>
internal sealed class ParameterRegistryEntry : INamedParameterEntry
{
    internal ParameterRegistryEntry(ParameterName name, TensorView tensor)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        Tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
    }

    public ParameterName Name { get; }

    internal TensorView Tensor { get; }
}

/// <summary>
/// Complete engine-owned GRAPH-001 parameters, exact content fingerprint and separate retained generation.
/// </summary>
internal sealed partial class ParameterRegistry : IndexedParameterRegistry<ParameterRegistryEntry>
{
    private readonly ActivationCacheRegistry activationCaches = new();

    private ParameterRegistry(
        ParameterRegistryEntry[] entries,
        ParameterGenerationId parameterGenerationId,
        ParameterGenerationId fingerprint
    )
        : base(entries)
    {
        ParameterGenerationId = parameterGenerationId;
        Fingerprint = fingerprint;
    }

    private ParameterRegistry(
        ParameterRegistry source,
        ParameterGenerationId parameterGenerationId,
        ParameterGenerationId fingerprint
    )
        : base(source)
    {
        ParameterGenerationId = parameterGenerationId;
        Fingerprint = fingerprint;
    }

    internal ParameterGenerationId ParameterGenerationId { get; }

    internal ParameterGenerationId Fingerprint { get; }

    /// <summary>
    /// Adopts the separately authenticated persisted generation without changing any owned parameter bit.
    /// </summary>
    internal ParameterRegistry RestoreGeneration(ParameterGenerationId generation)
    {
        ArgumentNullException.ThrowIfNull(generation);
        return new ParameterRegistry(this, generation, Fingerprint);
    }

    internal static ParameterRegistry CreateInitial(
        ModelConfiguration modelConfiguration,
        IReadOnlyList<InitialMatrixCandidate> matrixCandidates
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        ArgumentNullException.ThrowIfNull(matrixCandidates);
        ParameterShapePlan plan = ParameterShapePlan.Create(modelConfiguration);
        InitialMatrixCandidate[] capturedCandidates = CaptureMatrixCandidates(plan, matrixCandidates);
        ValidateMatrixCandidates(plan, capturedCandidates);

        ParameterRegistryEntry[] completeEntries = BuildCompleteEntries(plan, capturedCandidates);
        ParameterGenerationId generationId = ParameterRegistryFingerprint.Compute(completeEntries);
        return new ParameterRegistry(completeEntries, generationId, generationId);
    }

    internal static ParameterRegistry CreateUpdated(ParameterRegistryEntry[] completeEntries)
    {
        ArgumentNullException.ThrowIfNull(completeEntries);
        ParameterRegistryEntry[] capturedEntries = (ParameterRegistryEntry[])completeEntries.Clone();
        ParameterGenerationId generationId = ParameterRegistryFingerprint.Compute(capturedEntries);
        return new ParameterRegistry(capturedEntries, generationId, generationId);
    }

    internal TensorView GetTensor(ParameterName name)
    {
        ArgumentNullException.ThrowIfNull(name);
        return GetByCanonicalName(name.CanonicalName).Tensor;
    }

    /// <summary>Registers every graph cache against this exact registry instance.</summary>
    internal void RegisterActivationCache(ActivationCache cache)
    {
        ArgumentNullException.ThrowIfNull(cache);
        cache.RequireLiveGeneration(ParameterGenerationId);
        activationCaches.Register(cache);
    }

    /// <summary>Closes this registry's unforgeable cache epoch.</summary>
    internal void InvalidateActivationCaches()
    {
        activationCaches.Close();
    }

    private static InitialMatrixCandidate[] CaptureMatrixCandidates(
        ParameterShapePlan plan,
        IReadOnlyList<InitialMatrixCandidate> candidates
    )
    {
        int candidateCount = candidates.Count;
        if (candidateCount != plan.MatrixCount)
        {
            throw new ParameterRegistryException(
                "Random-matrix candidate count does not match the configuration-owned plan."
            );
        }

        InitialMatrixCandidate[] captured = new InitialMatrixCandidate[candidateCount];
        try
        {
            for (int matrixIndex = 0; matrixIndex < captured.Length; matrixIndex++)
            {
                captured[matrixIndex] = candidates[matrixIndex]
                    ?? throw new ParameterRegistryException("Random-matrix candidate cannot be null.");
            }
        }
        catch (Exception error) when (error is ArgumentOutOfRangeException or IndexOutOfRangeException)
        {
            throw new ParameterRegistryException("Random-matrix candidate collection changed during capture.", error);
        }

        return captured;
    }

    private static void ValidateMatrixCandidates(ParameterShapePlan plan, InitialMatrixCandidate[] candidates)
    {
        for (int matrixIndex = 0; matrixIndex < candidates.Length; matrixIndex++)
        {
            InitialMatrixCandidate candidate = candidates[matrixIndex];
            ParameterShapeDescriptor expected = plan.GetMatrixDescriptor(matrixIndex);
            ValidateCandidateRelationship(expected, candidate);
            ValidateFiniteMatrix(candidate.Tensor, candidate.Name.CanonicalName);
        }
    }

    private static void ValidateCandidateRelationship(
        ParameterShapeDescriptor expected,
        InitialMatrixCandidate candidate
    )
    {
        if (
            !string.Equals(expected.Name.CanonicalName, candidate.Name.CanonicalName, StringComparison.Ordinal)
            || !expected.Shape.Equals(candidate.Tensor.Shape)
        )
        {
            throw new ParameterRegistryException(
                "Random-matrix candidate name, order, or shape does not match the plan."
            );
        }

        if (candidate.Tensor.ElementDType != ElementDType.Binary32)
        {
            throw new ParameterRegistryException("Random-matrix candidates must use exact fp32 storage.");
        }
    }

    private static void ValidateFiniteMatrix(TensorView tensor, string parameterName)
    {
        Span<ulong> indices = stackalloc ulong[2];
        for (ulong row = 0; row < tensor.Shape[0]; row++)
        {
            indices[0] = row;
            for (ulong column = 0; column < tensor.Shape[1]; column++)
            {
                indices[1] = column;
                if (!float.IsFinite(tensor.ReadValue<float>(indices)))
                {
                    throw new ParameterRegistryException(
                        $"Random-matrix candidate {parameterName} contains a nonfinite value."
                    );
                }
            }
        }
    }

    private static ParameterRegistryEntry[] BuildCompleteEntries(
        ParameterShapePlan plan,
        InitialMatrixCandidate[] candidates
    )
    {
        ParameterRegistryEntry[] completeEntries = new ParameterRegistryEntry[plan.Count];
        int matrixIndex = 0;
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = plan[parameterIndex];
            float[] ownedValues = descriptor.Kind switch
            {
                ParameterKind.MatrixWeight => CopyMatrix(candidates[matrixIndex++].Tensor),
                ParameterKind.NormalizationScale => CreateNormalizationScale(descriptor.Shape),
                ParameterKind.Bias => CreatePositiveZeroBias(descriptor.Shape),
                _ => throw new ParameterRegistryException("Parameter plan contains an unknown parameter kind."),
            };
            ValidateFiniteOwnedValues(ownedValues, descriptor.Name.CanonicalName);
            TensorView ownedTensor = TensorView.AdmitContiguous(ownedValues, descriptor.Shape, ElementDType.Binary32);
            completeEntries[parameterIndex] = new ParameterRegistryEntry(descriptor.Name, ownedTensor);
        }

        return matrixIndex == candidates.Length
            ? completeEntries
            : throw new ParameterRegistryException(
                "Complete registry construction did not consume every matrix candidate."
            );
    }

    private static float[] CopyMatrix(TensorView source)
    {
        float[] owned = Allocate(source.Shape.ElementCount);
        source.CopyLogicalBinary32To(owned);
        return owned;
    }

    private static float[] CreateNormalizationScale(TensorShape shape)
    {
        float[] values = Allocate(shape.ElementCount);
        Array.Fill(values, 1.0F);
        return values;
    }

    private static float[] CreatePositiveZeroBias(TensorShape shape)
    {
        // CLR zero-initialization is all-zero IEEE-754 bits, therefore exact positive fp32 zero.
        return Allocate(shape.ElementCount);
    }

    private static float[] Allocate(ulong elementCount)
    {
        try
        {
            return new float[checked((int)elementCount)];
        }
        catch (OverflowException error)
        {
            throw new ParameterRegistryException(
                "Parameter storage extent cannot be represented by this engine.",
                error
            );
        }
    }

    private static void ValidateFiniteOwnedValues(float[] values, string parameterName)
    {
        foreach (float value in values)
        {
            if (!float.IsFinite(value))
            {
                throw new ParameterRegistryException(
                    $"Privately captured parameter {parameterName} contains a nonfinite value."
                );
            }
        }
    }
}
