using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>
/// Supplies the shared record schema and the engine policy's payload, cohort and state construction to ordered record
/// capture.
/// </summary>
internal readonly struct OptimizerStateRecordAdmission<TPlan, TDescriptor, TPayload, TState, TPolicy>(
    TPlan parameterPlan,
    OptimizerVariant optimizerVariant
) : IOptimizerRecordCandidateFactory<TDescriptor, TPayload, TState>
    where TPlan : class, IReadOnlyList<TDescriptor>
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>
    where TPolicy : struct, IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>
{
    public IReadOnlyList<TDescriptor> ParameterPlan => parameterPlan;

    public OptimizerVariant Variant => optimizerVariant;

    public uint MaximumTensorCount
    {
        get
        {
            ArgumentNullException.ThrowIfNull(parameterPlan);
            return OptimizerStateResourceBudget<TPlan, TDescriptor, TPolicy>
                .Derive(parameterPlan, optimizerVariant)
                .MaximumTensorCount;
        }
    }

    public OptimizerStateRecordDescriptor[] CreatePhysical()
    {
        return OptimizerStateRecordLayout<TPlan, TDescriptor, TPolicy>.CreatePhysical(parameterPlan, optimizerVariant);
    }

    public TPayload CreatePayload(OptimizerParameterMomentState[] entries)
    {
        return TPolicy.CreatePayload(parameterPlan, optimizerVariant, entries);
    }

    public ulong CreateCohortCount()
    {
        return TPolicy.CountCohorts(parameterPlan);
    }

    public TState CreateState(
        TPayload payload,
        UpdateCohortAgeState ages,
        OptimizerParameterGenerationId parameterGenerationId
    )
    {
        return TPolicy.CreateAuthenticatedState(payload, ages, parameterGenerationId);
    }
}
