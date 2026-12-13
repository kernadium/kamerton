using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using ConfigurationRecord = Kamerton.Optimized.Configuration.ConfigurationRecord;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Engine.Parameter;

/// <summary>One complete-registry candidate supplied by initialization or state loading.</summary>
internal sealed record OptimizedParameterCandidate(ParameterName Name, TensorViewBinding Tensor);

/// <summary>One immutable canonical-name binding to engine-owned parameter storage.</summary>
internal sealed record OptimizedParameterEntry(ParameterName Name, TensorViewBinding Tensor) : INamedParameterEntry;

/// <summary>Complete dotnet_optimized primary parameters in GRAPH-001 canonical order.</summary>
internal sealed class OptimizedParameterRegistry : IndexedParameterRegistry<OptimizedParameterEntry>
{
    internal const string TransactionDomain = "kamerton.dotnet_optimized.parameter-transaction/v1";
    private readonly ModelConfiguration modelConfiguration;

    private OptimizedParameterRegistry(
        ModelConfiguration modelConfiguration,
        OptimizedParameterEntry[] entries,
        ParameterGenerationId parameterGenerationId,
        ParameterGenerationId fingerprint
    )
        : base(entries)
    {
        this.modelConfiguration = modelConfiguration;
        ParameterGenerationId = parameterGenerationId;
        Fingerprint = fingerprint;
    }

    private OptimizedParameterRegistry(
        OptimizedParameterRegistry source,
        ParameterGenerationId parameterGenerationId,
        ParameterGenerationId fingerprint
    )
        : base(source)
    {
        modelConfiguration = source.modelConfiguration;
        ParameterGenerationId = parameterGenerationId;
        Fingerprint = fingerprint;
    }

    internal ParameterGenerationId ParameterGenerationId { get; }

    internal ParameterGenerationId Fingerprint { get; }

    internal static OptimizedParameterRegistry Create(
        ConfigurationRecord configuration,
        IReadOnlyList<OptimizedParameterCandidate> candidates
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(candidates);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        if (candidates.Count != plan.Count)
        {
            throw new ArgumentException(
                "Parameter candidate count does not match the canonical plan.",
                nameof(candidates)
            );
        }

        OptimizedParameterCandidate[] captured = CaptureCandidates(candidates, plan.Count);
        OptimizedParameterEntry[] entries = new OptimizedParameterEntry[plan.Count];
        using ParameterGenerationFingerprint fingerprint = new();
        for (int index = 0; index < entries.Length; index++)
        {
            ParameterShapeDescriptor expected = plan[index];
            FloatTensor owned = CaptureCandidate(expected, captured[index]);
            entries[index] = new OptimizedParameterEntry(expected.Name, TensorViewBinding.Create(owned));
            fingerprint.Append(expected.Name.CanonicalName, expected.Shape, owned.Values);
        }

        ParameterGenerationId contentIdentity = fingerprint.Complete(entries.Length);
        return new OptimizedParameterRegistry(
            configuration.ModelConfiguration,
            entries,
            contentIdentity,
            contentIdentity
        );
    }

    internal TensorViewBinding Get(string canonicalName)
    {
        return GetByCanonicalName(canonicalName).Tensor;
    }

    internal static OptimizedParameterRegistry CreateUpdated(
        OptimizedParameterRegistry source,
        OptimizedParameterEntry[] replacements,
        string? transactionIdentity = null,
        ParameterGenerationId? resetGeneration = null,
        ParameterGenerationId? precomputedContentIdentity = null
    )
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(replacements);
        if (replacements.Length != source.Count)
        {
            throw new ArgumentException("Updated parameters must cover the complete registry.");
        }

        OptimizedParameterEntry[] captured = (OptimizedParameterEntry[])replacements.Clone();
        ParameterGenerationId contentIdentity = ValidateAndFingerprintReplacements(
            source,
            captured,
            precomputedContentIdentity
        );
        return new OptimizedParameterRegistry(
            source.modelConfiguration,
            captured,
            resetGeneration
                ?? ParameterTransactionGeneration.Derive(
                    TransactionDomain,
                    source.ParameterGenerationId,
                    contentIdentity,
                    transactionIdentity
                ),
            contentIdentity
        );
    }

    private static ParameterGenerationId ValidateAndFingerprintReplacements(
        OptimizedParameterRegistry source,
        OptimizedParameterEntry[] captured,
        ParameterGenerationId? precomputedContentIdentity
    )
    {
        using ParameterGenerationFingerprint? fingerprint = precomputedContentIdentity is null
            ? new ParameterGenerationFingerprint()
            : null;
        for (int index = 0; index < captured.Length; index++)
        {
            FloatTensor tensor = ValidateReplacementEntry(captured[index], source[index]);
            if (fingerprint is not null)
            {
                KernelGuard.RequireFinite(tensor, "Updated parameter");
                fingerprint.Append(captured[index].Name.CanonicalName, tensor.Shape, tensor.Values);
            }
        }

        return precomputedContentIdentity ?? fingerprint!.Complete(captured.Length);
    }

    private static FloatTensor ValidateReplacementEntry(OptimizedParameterEntry? next, OptimizedParameterEntry prior)
    {
        OptimizedParameterEntry entry = next ?? throw new ArgumentException("Updated parameter is missing.");
        if (
            entry.Name != prior.Name
            || entry.Tensor.Descriptor.Shape != prior.Tensor.Descriptor.Shape
            || entry.Tensor.Descriptor.ElementDType != ElementDType.Binary32
            || entry.Tensor.Descriptor.ViewClass != TensorViewClass.ContiguousZeroOffsetRowMajor
        )
        {
            throw new ArgumentException("Updated parameter name, shape, or storage is invalid.");
        }

        FloatTensor tensor = entry.Tensor.BindDirectBinary32("Updated parameter");
        if (tensor.StorageIdentity == prior.Tensor.BindDirectBinary32("Source parameter").StorageIdentity)
        {
            throw new ArgumentException("Updated parameter storage must not alias its source.");
        }

        return tensor;
    }

    internal OptimizedParameterRegistry RestoreGeneration(ParameterGenerationId generation)
    {
        ArgumentNullException.ThrowIfNull(generation);
        return new OptimizedParameterRegistry(this, generation, Fingerprint);
    }

    internal void RequireBinding(ConfigurationRecord configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        if (configuration.ModelConfiguration != modelConfiguration)
        {
            throw new ArgumentException(
                "Parameter registry belongs to another model configuration.",
                nameof(configuration)
            );
        }
    }

    private static OptimizedParameterCandidate[] CaptureCandidates(
        IReadOnlyList<OptimizedParameterCandidate> candidates,
        int expectedCount
    )
    {
        OptimizedParameterCandidate[] captured = new OptimizedParameterCandidate[expectedCount];
        try
        {
            for (int index = 0; index < captured.Length; index++)
            {
                captured[index] = candidates[index]
                    ?? throw new ArgumentException("Parameter candidate cannot be null.", nameof(candidates));
            }
        }
        catch (Exception error) when (error is ArgumentOutOfRangeException or IndexOutOfRangeException)
        {
            throw new ArgumentException(
                "Parameter candidate collection changed during capture.",
                nameof(candidates),
                error
            );
        }

        return captured;
    }

    private static FloatTensor CaptureCandidate(
        ParameterShapeDescriptor expected,
        OptimizedParameterCandidate candidate
    )
    {
        ArgumentNullException.ThrowIfNull(candidate.Name);
        ArgumentNullException.ThrowIfNull(candidate.Tensor);
        TensorViewDescriptor descriptor = candidate.Tensor.Descriptor;
        if (
            candidate.Name != expected.Name
            || descriptor.Shape != expected.Shape
            || descriptor.ElementDType != ElementDType.Binary32
            || descriptor.ViewClass != TensorViewClass.ContiguousZeroOffsetRowMajor
        )
        {
            throw new ArgumentException(
                "Parameter name, order, shape, dtype, or layout contradicts the canonical plan.",
                nameof(candidate)
            );
        }

        FloatTensor source = candidate.Tensor.BindDirectBinary32($"Parameter {candidate.Name.CanonicalName}");
        FloatTensor owned = FloatTensor.Create(source.Values, source.Shape);
        KernelGuard.RequireFinite(owned, $"Parameter {candidate.Name.CanonicalName}");
        return owned;
    }
}
