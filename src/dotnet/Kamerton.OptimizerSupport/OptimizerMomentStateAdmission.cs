using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.OptimizerSupport;

/// <summary>Borrowed immutable state authority; the engine owns the payload and state object.</summary>
internal interface IOptimizerStateAuthority
{
    OptimizerVariant OptimizerVariant { get; }
    OptimizerVariant PayloadVariant { get; }
    OptimizerParameterGenerationId ParameterGenerationId { get; }
}

/// <summary>Common shape, representation, value and capture checks; engines own variant authority.</summary>
internal static class OptimizerMomentStateAdmission
{
    internal static void RequireAuthority<TDescriptor>(
        IReadOnlyList<TDescriptor> plan,
        OptimizerVariant expectedVariant,
        OptimizerParameterGenerationId expectedGenerationId,
        IOptimizerStateAuthority state
    )
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(expectedGenerationId);
        ArgumentNullException.ThrowIfNull(state);
        _ = OptimizerVariantContract.GetId(expectedVariant);
        _ = OptimizerVariantContract.GetId(state.OptimizerVariant);
        if (state.OptimizerVariant != expectedVariant || state.PayloadVariant != expectedVariant)
        {
            throw new OptimizerException("Optimizer state variant does not match the expected variant.");
        }
        if (!state.ParameterGenerationId.Equals(expectedGenerationId))
        {
            throw new OptimizerException(
                "Optimizer state parameter generation does not match the expected generation."
            );
        }
    }

    internal static void RequirePayloadCount(int observedCount, int expectedCount)
    {
        if (observedCount != expectedCount)
        {
            throw new OptimizerException("Optimizer state does not match the configuration-owned parameter plan.");
        }
    }

    internal static UpdateCohortAgeState CaptureCohortAges(ulong cohortCount, UpdateCohortAgeState source)
    {
        return UpdateCohortAgeState.CreateAuthenticated(
            cohortCount,
            source.FirstBetaProduct,
            source.SecondBetaProduct,
            source.UpdateCount
        );
    }

    internal static void RequireAdvancedBetaProduct(float value, string role)
    {
        DataTypeOperations.ValidateFinite(value, role);
        if (value < 0.0F || value >= 1.0F || BitConverter.SingleToInt32Bits(value) == int.MinValue)
        {
            throw new OptimizerException($"{role} must be a positive-zero value in [0,1) after advancement.");
        }
    }

    internal static OptimizerParameterMomentState[] CapturePayloadEntries<TDescriptor>(
        IReadOnlyList<TDescriptor> parameterPlan,
        OptimizerParameterMomentState[] entries
    )
        where TDescriptor : IParameterShape
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(entries);
        if (entries.Length != parameterPlan.Count)
        {
            throw new OptimizerException("Optimizer payload count does not match the parameter plan.");
        }
        OptimizerParameterMomentState[] captured = (OptimizerParameterMomentState[])entries.Clone();
        for (int index = 0; index < captured.Length; index++)
        {
            OptimizerParameterMomentState entry = captured[index]
                ?? throw new OptimizerException("Optimizer payload entry is missing.");
            TDescriptor expected = parameterPlan[index];
            if (
                !string.Equals(expected.Name.CanonicalName, entry.Name.CanonicalName, StringComparison.Ordinal)
                || !expected.Shape.Equals(entry.FirstMoment.Shape)
            )
            {
                throw new OptimizerException(
                    "Optimizer payload name, order, or shape does not match the parameter plan."
                );
            }
        }
        return captured;
    }

    internal static void RequirePayload<TDescriptor, TStoragePolicy>(
        IReadOnlyList<TDescriptor> plan,
        OptimizerVariant variant,
        IReadOnlyList<OptimizerParameterMomentState> payload
    )
        where TDescriptor : IParameterShape
        where TStoragePolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    {
        if (payload.Count != plan.Count)
        {
            throw new OptimizerException("Optimizer state does not match the configuration-owned parameter plan.");
        }
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            TDescriptor descriptor = plan[parameterIndex];
            OptimizerParameterMomentState source = payload[parameterIndex]
                ?? throw new OptimizerException("Optimizer-state parameter entry is missing.");
            if (!string.Equals(descriptor.Name.CanonicalName, source.Name.CanonicalName, StringComparison.Ordinal))
            {
                throw new OptimizerException("Optimizer-state parameter name or order does not match the plan.");
            }
            OptimizerMomentStorageKind expectedStorage = TStoragePolicy.GetMomentStorageKind(variant, descriptor);
            if (expectedStorage == OptimizerMomentStorageKind.EngineOwned)
            {
                OptimizerOwnedState.RequireState(descriptor, source);
                TStoragePolicy.RequireOwnedParameterState(variant, descriptor, source);
                continue;
            }
            if (!source.HasSecondMoment)
            {
                throw new OptimizerException("Shared parameter state requires two moments.");
            }
            RequireMoment(descriptor, expectedStorage, OptimizerMomentKind.First, source.FirstMoment);
            RequireMoment(descriptor, expectedStorage, OptimizerMomentKind.Second, source.SecondMoment);
        }
    }

    private static void RequireMoment(
        IParameterShape descriptor,
        OptimizerMomentStorageKind expectedStorage,
        OptimizerMomentKind momentKind,
        OptimizerMomentStorage source
    )
    {
        ArgumentNullException.ThrowIfNull(source);
        if (!source.Shape.Equals(descriptor.Shape) || source.StorageKind != expectedStorage)
        {
            throw new OptimizerException("Optimizer-state moment shape or storage does not match the parameter plan.");
        }
        switch (expectedStorage)
        {
            case OptimizerMomentStorageKind.Binary32:
                RequireBinary32Moment(descriptor, momentKind, source);
                break;
            case OptimizerMomentStorageKind.BlockwiseQ8:
                RequireQ8Moment(descriptor, momentKind, source);
                break;
            default:
                throw new OptimizerException("Optimizer moment storage is outside the closed representation set.");
        }
    }

    private static void RequireBinary32Moment(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        OptimizerMomentStorage source
    )
    {
        int elementCount = OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "moment tensor");
        if (source is not Binary32MomentStorage binary32 || binary32.Values.Length != elementCount)
        {
            throw new OptimizerException("Optimizer-state moment representation does not match its storage rule.");
        }
        Binary32MomentStorage.RequireValues(momentKind, binary32.Values);
    }

    private static void RequireQ8Moment(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        OptimizerMomentStorage source
    )
    {
        int elementCount = OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "moment tensor");
        int scaleCount = OptimizerArrayAllocation.RequireLength(
            OptimizerMomentShape.GetScaleCount(descriptor.Shape),
            "moment scale"
        );
        if (
            source is not BlockwiseQ8MomentStorage blockwiseQ8
            || blockwiseQ8.MomentKind != momentKind
            || blockwiseQ8.Codes.Length != elementCount
            || blockwiseQ8.Scales.Length != scaleCount
        )
        {
            throw new OptimizerException("Optimizer-state moment representation does not match its storage rule.");
        }
        OptimizerQ8Codebooks.EnsureAuthenticated();
        BlockwiseQ8MomentStorage.RequireBlocks(momentKind, blockwiseQ8.Codes, blockwiseQ8.Scales);
    }

    internal static void RequireCohortAges(ulong cohortCount, UpdateCohortAgeState cohortAges)
    {
        ArgumentNullException.ThrowIfNull(cohortAges);
        int expectedLength = OptimizerArrayAllocation.RequireLength(cohortCount, "cohort product");
        if (
            cohortAges.FirstBetaProduct.Length != expectedLength
            || cohortAges.SecondBetaProduct.Length != expectedLength
        )
        {
            throw new OptimizerException("Cohort product length does not match OPT-AGE-001.");
        }
        UpdateCohortAgeState.RequireProduct(cohortAges.FirstBetaProduct);
        UpdateCohortAgeState.RequireProduct(cohortAges.SecondBetaProduct);
    }

    internal static OptimizerParameterMomentState[] CreateAuthenticatedEntries<TDescriptor, TStoragePolicy>(
        IReadOnlyList<TDescriptor> plan,
        OptimizerVariant variant,
        IReadOnlyList<OptimizerParameterMomentState> payload
    )
        where TDescriptor : IParameterShape
        where TStoragePolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    {
        OptimizerParameterMomentState[] entries = OptimizerArrayAllocation.Allocate<OptimizerParameterMomentState>(
            (ulong)plan.Count,
            "authenticated state"
        );
        for (int parameterIndex = 0; parameterIndex < entries.Length; parameterIndex++)
        {
            TDescriptor descriptor = plan[parameterIndex];
            OptimizerParameterMomentState source = payload[parameterIndex];
            if (TStoragePolicy.GetMomentStorageKind(variant, descriptor) == OptimizerMomentStorageKind.EngineOwned)
            {
                OptimizerParameterMomentState captured = OptimizerOwnedState.RequireState(
                    descriptor,
                    TStoragePolicy.CaptureOwnedParameterState(descriptor, source)
                );
                if (ReferenceEquals(captured, source) || ReferenceEquals(captured.FirstMoment, source.FirstMoment))
                {
                    throw new OptimizerException("Owned state capture must create independent storage.");
                }
                TStoragePolicy.RequireOwnedParameterState(variant, descriptor, captured);
                entries[parameterIndex] = captured;
                continue;
            }
            entries[parameterIndex] = new OptimizerParameterMomentState(
                descriptor.Name,
                AuthenticateMoment(descriptor, OptimizerMomentKind.First, source.FirstMoment),
                AuthenticateMoment(descriptor, OptimizerMomentKind.Second, source.SecondMoment)
            );
        }
        return entries;
    }

    private static OptimizerMomentStorage AuthenticateMoment(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        OptimizerMomentStorage source
    )
    {
        return source switch
        {
            Binary32MomentStorage binary32 => Binary32MomentStorage.CreateAuthenticated(
                descriptor.Shape,
                momentKind,
                binary32.Values
            ),
            BlockwiseQ8MomentStorage blockwiseQ8 => BlockwiseQ8MomentStorage.CreateAuthenticated(
                descriptor,
                momentKind,
                blockwiseQ8.Codes,
                blockwiseQ8.Scales
            ),
            _ => throw new OptimizerException("Optimizer moment storage is outside the closed representation set."),
        };
    }
}
