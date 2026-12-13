using System;
using System.Collections;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer.State;

/// <summary>Closed complete optimizer payload in GRAPH-001 parameter order.</summary>
internal abstract class OptimizerStatePayload : IReadOnlyList<OptimizerParameterMomentState>
{
    private readonly OptimizerParameterMomentState[] entries;

    private protected OptimizerStatePayload(ParameterShapePlan parameterPlan, OptimizerParameterMomentState[] entries)
    {
        this.entries = OptimizerMomentStateAdmission.CapturePayloadEntries(parameterPlan, entries);
    }

    public int Count => entries.Length;

    public OptimizerParameterMomentState this[int index] => entries[index];

    internal abstract OptimizerVariant OptimizerVariant { get; }

    public IEnumerator<OptimizerParameterMomentState> GetEnumerator()
    {
        return ((IEnumerable<OptimizerParameterMomentState>)entries).GetEnumerator();
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return entries.GetEnumerator();
    }
}

/// <summary>AdamW32 payload with fp32 moments for every parameter.</summary>
internal sealed class AdamW32StatePayload : OptimizerStatePayload
{
    internal AdamW32StatePayload(ParameterShapePlan parameterPlan, OptimizerParameterMomentState[] entries)
        : base(parameterPlan, entries)
    {
        foreach (OptimizerParameterMomentState entry in this)
        {
            if (entry.FirstMoment is not Binary32MomentStorage || entry.SecondMoment is not Binary32MomentStorage)
            {
                throw new OptimizerException("AdamW32 payload moments must all use fp32 storage.");
            }
        }
    }

    internal override OptimizerVariant OptimizerVariant => OptimizerVariant.AdamW32;
}

/// <summary>Hybrid payload with role-derived q8 and fp32 moment representations.</summary>
internal sealed class HybridBlockwiseAdamW8BitStatePayload : OptimizerStatePayload
{
    internal HybridBlockwiseAdamW8BitStatePayload(
        ParameterShapePlan parameterPlan,
        OptimizerParameterMomentState[] entries
    )
        : base(parameterPlan, entries)
    {
        for (int index = 0; index < Count; index++)
        {
            RequireEligibleMomentPair(parameterPlan[index], this[index]);
        }
    }

    internal override OptimizerVariant OptimizerVariant => OptimizerVariant.HybridBlockwiseAdamW8Bit;

    private static void RequireEligibleMomentPair(
        ParameterShapeDescriptor descriptor,
        OptimizerParameterMomentState entry
    )
    {
        OptimizerMomentStorageKind expected = OptimizerParameterSemantics.GetMomentStorageKind(
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            descriptor
        );
        switch (expected)
        {
            case OptimizerMomentStorageKind.Binary32
                when entry.FirstMoment is Binary32MomentStorage && entry.SecondMoment is Binary32MomentStorage:
                return;
            case OptimizerMomentStorageKind.BlockwiseQ8 when HasOrderedQ8Moments(entry):
                return;
            default:
                throw new OptimizerException("Hybrid payload representation does not match parameter eligibility.");
        }
    }

    private static bool HasOrderedQ8Moments(OptimizerParameterMomentState entry)
    {
        return entry.FirstMoment is BlockwiseQ8MomentStorage first
            && first.MomentKind == OptimizerMomentKind.First
            && entry.SecondMoment is BlockwiseQ8MomentStorage second
            && second.MomentKind == OptimizerMomentKind.Second;
    }
}

/// <summary>Complete tagged optimizer state bound to one parameter generation.</summary>
internal sealed partial class OptimizerState
    : IOptimizerStateContents<OptimizerStatePayload>,
        IOptimizerEngineState<OptimizerStatePayload, OptimizerState>
{
    private OptimizerState(
        OptimizerVariant optimizerVariant,
        OptimizerStatePayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    )
    {
        if (optimizerVariant != payload.OptimizerVariant)
        {
            throw new OptimizerException("Optimizer state variant does not match its closed payload subtype.");
        }

        OptimizerVariant = optimizerVariant;
        Payload = payload;
        CohortAges = cohortAges ?? throw new ArgumentNullException(nameof(cohortAges));
        ParameterGenerationId = parameterGenerationId ?? throw new ArgumentNullException(nameof(parameterGenerationId));
    }

    internal UpdateCohortAgeState CohortAges { get; }

    internal OptimizerVariant OptimizerVariant { get; }

    internal OptimizerParameterGenerationId ParameterGenerationId { get; }

    internal OptimizerStatePayload Payload { get; }

    OptimizerVariant IOptimizerStateAuthority.OptimizerVariant => OptimizerVariant;
    OptimizerVariant IOptimizerStateAuthority.PayloadVariant => Payload.OptimizerVariant;
    OptimizerParameterGenerationId IOptimizerStateAuthority.ParameterGenerationId => ParameterGenerationId;

    internal static OptimizerState CreateFresh(
        OptimizerStatePayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    )
    {
        ArgumentNullException.ThrowIfNull(payload);
        return new OptimizerState(payload.OptimizerVariant, payload, cohortAges, parameterGenerationId);
    }

    public static OptimizerState CreateAuthenticated(
        OptimizerStatePayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    )
    {
        ArgumentNullException.ThrowIfNull(payload);
        return new OptimizerState(payload.OptimizerVariant, payload, cohortAges, parameterGenerationId);
    }

    OptimizerStatePayload IOptimizerStateContents<OptimizerStatePayload>.Payload => Payload;
    UpdateCohortAgeState IOptimizerStateContents<OptimizerStatePayload>.CohortAges => CohortAges;
}
