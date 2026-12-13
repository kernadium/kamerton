using System;
using System.Collections;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.State;

/// <summary>One complete immutable payload; the variant selects storage, not another payload class.</summary>
internal sealed class OptimizerStatePayload : IReadOnlyList<OptimizerParameterMomentState>
{
    private readonly OptimizerParameterMomentState[] entries;

    internal OptimizerStatePayload(
        AdamWVariant variant,
        ParameterShapePlan parameterPlan,
        OptimizerParameterMomentState[] entries
    )
        : this(variant.Identity, parameterPlan, entries) { }

    internal OptimizerStatePayload(
        OptimizerVariant variant,
        ParameterShapePlan parameterPlan,
        OptimizerParameterMomentState[] entries
    )
    {
        this.entries = OptimizerMomentStateAdmission.CapturePayloadEntries(parameterPlan, entries);
        ParameterPlan = parameterPlan;
        Variant = variant;
        for (int index = 0; index < this.entries.Length; index++)
        {
            if (OptimizerVariantContract.IsMuon(variant))
            {
                MuonStateStorage.RequireEntry(variant, parameterPlan[index], this.entries[index]);
            }
            else
            {
                AdamWVariant.From(variant).RequireStorage(parameterPlan[index], this.entries[index]);
            }
        }
    }

    public int Count => entries.Length;
    public OptimizerParameterMomentState this[int index] => entries[index];
    internal OptimizerVariant Variant { get; }
    internal OptimizerVariant OptimizerVariant => Variant;
    internal ParameterShapePlan ParameterPlan { get; }

    public IEnumerator<OptimizerParameterMomentState> GetEnumerator()
    {
        return ((IEnumerable<OptimizerParameterMomentState>)entries).GetEnumerator();
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return entries.GetEnumerator();
    }
}

/// <summary>Complete tagged optimizer state bound to one parameter generation.</summary>
internal sealed class OptimizerState
    : IOptimizerStateContents<OptimizerStatePayload>,
        IOptimizerEngineState<OptimizerStatePayload, OptimizerState>
{
    private OptimizerState(
        OptimizerStatePayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    )
    {
        Payload = payload;
        CohortAges = cohortAges ?? throw new ArgumentNullException(nameof(cohortAges));
        ParameterGenerationId = parameterGenerationId ?? throw new ArgumentNullException(nameof(parameterGenerationId));
    }

    internal UpdateCohortAgeState CohortAges { get; }

    internal OptimizerVariant OptimizerVariant => Payload.OptimizerVariant;

    internal OptimizerParameterGenerationId ParameterGenerationId { get; }

    internal OptimizerStatePayload Payload { get; }

    OptimizerVariant IOptimizerStateAuthority.OptimizerVariant => OptimizerVariant;
    OptimizerVariant IOptimizerStateAuthority.PayloadVariant => Payload.OptimizerVariant;
    OptimizerParameterGenerationId IOptimizerStateAuthority.ParameterGenerationId => ParameterGenerationId;

    public static OptimizerState CreateAuthenticated(
        OptimizerStatePayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    )
    {
        ArgumentNullException.ThrowIfNull(payload);
        if (OptimizerVariantContract.IsMuon(payload.Variant))
        {
            OptimizerCohortLayout layout = OptimizerCohortLayout.Create(payload.ParameterPlan);
            OptimizerMomentStateAdmission.RequireCohortAges(layout.CohortCount, cohortAges);
            MuonCohortTransition.RequireMuonProducts(layout, cohortAges);
        }
        return new OptimizerState(payload, cohortAges, parameterGenerationId);
    }

    OptimizerStatePayload IOptimizerStateContents<OptimizerStatePayload>.Payload => Payload;
    UpdateCohortAgeState IOptimizerStateContents<OptimizerStatePayload>.CohortAges => CohortAges;
}
