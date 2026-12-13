using System;
using System.Diagnostics;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Parameter;

/// <summary>Immutable authorities used while one parameter candidate is streamed.</summary>
[DebuggerDisplay("{Descriptor.Name.CanonicalName,nq}, source {Parameters.GenerationId}")]
internal sealed class ParameterUpdate : OptimizerParameterBlockTransfer
{
    private readonly AdamWUpdateLaw law;
    private readonly BiasCorrections corrections;
    private readonly float decayMultiplier;

    internal ParameterUpdate(
        AdamWOptimizer optimizer,
        AdmittedStep step,
        int parameterIndex,
        BiasCorrections corrections
    )
        : base(
            parameterIndex,
            optimizer.ParameterPlan[parameterIndex],
            step.Parameters,
            step.Gradients,
            step.Transaction
        )
    {
        ParameterIndex = parameterIndex;
        Descriptor = optimizer.ParameterPlan[parameterIndex];
        CohortMap = optimizer.CohortMap(parameterIndex);
        Parameters = step.Parameters;
        Gradients = step.Gradients;
        FreezeSelection = step.Freeze;
        Transaction = step.Transaction;
        law = optimizer.Law;
        this.corrections = corrections;
        decayMultiplier = law.DecayMultiplierFor(Descriptor);
    }

    internal ParameterShapeDescriptor Descriptor { get; }
    internal UpdateCohortMap CohortMap { get; }
    internal FreezeSelection FreezeSelection { get; }
    internal OptimizerGradientInventory Gradients { get; }
    internal int ParameterIndex { get; }
    internal OptimizerParameterInventory Parameters { get; }
    internal IOptimizerParameterUpdateTransaction Transaction { get; }

    public override bool HasActiveElement(ulong elementOffset, int elementCount)
    {
        for (int elementIndex = 0; elementIndex < elementCount; elementIndex++)
        {
            ulong cohortOrdinal = CohortMap.GetOrdinal(checked(elementOffset + (ulong)elementIndex));
            if (FreezeSelection.IsActive(cohortOrdinal))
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
        for (int elementIndex = 0; elementIndex < parameterValues.Length; elementIndex++)
        {
            ulong cohortOrdinal = CohortMap.GetOrdinal(checked(elementOffset + (ulong)elementIndex));
            if (FreezeSelection.IsFrozen(cohortOrdinal))
            {
                continue;
            }

            int cohortIndex = checked((int)cohortOrdinal);
            // AdamW: m = beta1*m + (1-beta1)*g; v = beta2*v + (1-beta2)*g*g.
            // AdamWUpdateLaw below shows bias correction, epsilon and decoupled weight decay.
            // This direct educational law remains here, not in the shared buffer traversal.
            AdamWElement before = new(
                parameterValues[elementIndex],
                gradients[elementIndex],
                firstMoment[elementIndex],
                secondMoment[elementIndex]
            );
            OptimizerWeightPosition position = OptimizerWeightPosition.ForAdmittedElement(
                Descriptor,
                Parameters.GenerationId,
                checked(elementOffset + (ulong)elementIndex)
            );
            OptimizerWeightUpdate update = new(
                position,
                before,
                law.Update(before, corrections[cohortIndex], decayMultiplier)
            );
            parameterValues[elementIndex] = update.After.MasterParameter;
            firstMoment[elementIndex] = update.After.FirstMoment;
            secondMoment[elementIndex] = update.After.SecondMoment;
        }
    }
}
