using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Inventory;

namespace Kamerton.Optimized.Optimizer.Parameter;

/// <summary>Immutable authorities used while one parameter candidate is streamed.</summary>
internal sealed class OptimizerParameterUpdateContext : OptimizerParameterBlockTransfer
{
    private readonly UpdateCohortAgeState nextAges;
    private int cachedCohortIndex = -1;
    private AdamWCohortUpdatePlan cachedCohortPlan;

    internal OptimizerParameterUpdateContext(
        int parameterIndex,
        ParameterShapeDescriptor descriptor,
        OptimizerCohortLayout cohortLayout,
        OptimizerConfiguration configuration,
        OptimizerParameterInventory parameters,
        OptimizerGradientInventory gradients,
        UpdateCohortAgeState nextAges,
        FreezeSelection freezeSelection,
        IOptimizerParameterUpdateTransaction transaction,
        float[] candidateScratch,
        int workerCount,
        AdamWCohortUpdatePlan? uniformActiveCohortPlan = null
    )
        : base(parameterIndex, descriptor, parameters, gradients, transaction)
    {
        CandidateScratch = candidateScratch;
        WorkerCount = workerCount;
        UniformActiveCohortPlan = uniformActiveCohortPlan;
        ParameterIndex = parameterIndex;
        Descriptor = descriptor;
        CohortLayout = cohortLayout;
        Parameters = parameters;
        Gradients = gradients;
        this.nextAges = nextAges;
        FreezeSelection = freezeSelection;
        Transaction = transaction;
        ParameterUpdatePlan = AdamWUpdateLaw.CreateParameterPlan(configuration, descriptor);
    }

    /// <summary>
    /// A buffer, at least as large as the largest parameter, that the caller keeps across the parameters of one step.
    /// A streaming transition may hold the elements of one parameter in it until it has written them, in order, to
    /// the transaction; the transaction copies each block it is given (a span cannot be kept) before the next
    /// parameter reuses the buffer.
    /// </summary>
    internal float[] CandidateScratch { get; }

    /// <summary>The workers a transition may use at once; the result does not depend on it.</summary>
    internal int WorkerCount { get; }

    /// <summary>
    /// Prebound cohort plan when every cohort is active and shares identical advanced beta products;
    /// null when any cohort is frozen or cohort ages differ.
    /// </summary>
    internal AdamWCohortUpdatePlan? UniformActiveCohortPlan { get; }

    internal OptimizerCohortLayout CohortLayout { get; }
    internal ParameterShapeDescriptor Descriptor { get; }
    internal FreezeSelection FreezeSelection { get; }
    internal OptimizerGradientInventory Gradients { get; }
    internal int ParameterIndex { get; }
    internal OptimizerParameterInventory Parameters { get; }
    internal AdamWParameterUpdatePlan ParameterUpdatePlan { get; }
    internal IOptimizerParameterUpdateTransaction Transaction { get; }

    internal AdamWCohortUpdatePlan GetCohortUpdatePlan(ulong cohortOrdinal)
    {
        int cohortIndex = checked((int)cohortOrdinal);
        if (cohortIndex != cachedCohortIndex)
        {
            cachedCohortPlan = BindCohortUpdatePlan(cohortIndex);
            cachedCohortIndex = cohortIndex;
        }

        return cachedCohortPlan;
    }

    /// <summary>Binds one cohort's bias corrections; it keeps no state, so workers may call it at once.</summary>
    internal AdamWCohortUpdatePlan BindCohortUpdatePlan(int cohortIndex)
    {
        return AdamWUpdateLaw.BindCohort(
            nextAges.FirstBetaProduct[cohortIndex],
            nextAges.SecondBetaProduct[cohortIndex]
        );
    }

    public override bool HasActiveElement(ulong elementOffset, int elementCount)
    {
        if (!FreezeSelection.HasFrozenCohorts)
        {
            return elementCount > 0;
        }

        for (int elementIndex = 0; elementIndex < elementCount; elementIndex++)
        {
            ulong cohortOrdinal = CohortLayout.GetCohortOrdinal(
                ParameterIndex,
                checked(elementOffset + (ulong)elementIndex)
            );
            if (!FreezeSelection.IsFrozenUnchecked(cohortOrdinal))
            {
                return true;
            }
        }

        return false;
    }

    public override void UpdateActiveElements(
        ulong elementOffset,
        Span<float> parameterValues,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoment,
        Span<float> secondMoment
    )
    {
        if (UniformActiveCohortPlan is AdamWCohortUpdatePlan uniformPlan)
        {
            AdamWUpdateLaw.ApplyBlock(
                ParameterUpdatePlan,
                uniformPlan,
                parameterValues,
                gradients,
                firstMoment,
                secondMoment
            );
            return;
        }

        for (int elementIndex = 0; elementIndex < parameterValues.Length; elementIndex++)
        {
            ulong cohortOrdinal = CohortLayout.GetCohortOrdinal(
                ParameterIndex,
                checked(elementOffset + (ulong)elementIndex)
            );
            if (FreezeSelection.IsFrozenUnchecked(cohortOrdinal))
            {
                continue;
            }

            AdamWElementUpdate update = AdamWUpdateLaw.Apply(
                ParameterUpdatePlan,
                GetCohortUpdatePlan(cohortOrdinal),
                parameterValues[elementIndex],
                gradients[elementIndex],
                firstMoment[elementIndex],
                secondMoment[elementIndex]
            );
            parameterValues[elementIndex] = update.MasterParameter;
            firstMoment[elementIndex] = update.FirstMoment;
            secondMoment[elementIndex] = update.SecondMoment;
        }
    }
}
