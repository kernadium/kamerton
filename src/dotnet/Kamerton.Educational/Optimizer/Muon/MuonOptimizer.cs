using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Optimizer.Parameter;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Complete private Muon plus unchanged AdamW32-remainder transaction.</summary>
internal sealed class MuonOptimizer
{
    private readonly OptimizerConfiguration configuration;
    private readonly AdamWOptimizer remainder;
    private readonly OptimizerCohortLayout cohorts;

    internal MuonOptimizer(OptimizerConfiguration configuration, ParameterShapePlan plan)
    {
        if (!OptimizerVariantContract.IsMuon(configuration.OptimizerVariant) || configuration.Momentum is null)
        {
            throw new OptimizerException("Muon optimizer requires an explicit admitted Muon configuration.");
        }
        this.configuration = configuration;
        ParameterPlan = plan.CaptureDescriptors();
        cohorts = OptimizerCohortLayout.Create(ParameterPlan);
        OptimizerConfiguration adamw = new(
            OptimizerVariant.AdamW32,
            configuration.LearningRate,
            configuration.BetaOne,
            configuration.BetaTwo,
            configuration.OptimizerEpsilon,
            configuration.WeightDecay,
            new OptimizerVariantPayload()
        );
        remainder = new AdamWOptimizer(adamw, ParameterPlan);
    }

    internal ParameterShapePlan ParameterPlan { get; }

    internal OptimizerStepCandidate Step(OptimizerStepRequest request, IOptimizerParameterUpdateTransaction transaction)
    {
        try
        {
            AdmittedStep step = AdmittedStep.Authenticate(
                ParameterPlan,
                configuration.OptimizerVariant,
                request,
                transaction
            );
            UpdateCohortAgeState ages = MuonCohortTransition.Advance(
                cohorts,
                configuration,
                step.State.CohortAges,
                step.Freeze
            );
            BiasCorrections corrections = BiasCorrections.ForActiveCohorts(ages, step.Freeze, cohort =>
                !MuonCohortTransition.IsMuonCohort(cohorts, cohort)
            );
            OptimizerParameterMomentState[] entries = new OptimizerParameterMomentState[ParameterPlan.Count];
            for (int index = 0; index < entries.Length; index++)
            {
                entries[index] = MuonBlockLayout.Owns(ParameterPlan[index])
                    ? UpdateMatrix(step, index)
                    : ParameterMoments
                        .From(step.State.Payload[index])
                        .Update(new ParameterUpdate(remainder, step, index, corrections));
            }
            return OptimizerStepCompletion.Complete(
                ParameterPlan,
                configuration.OptimizerVariant,
                step,
                new OptimizerStatePayload(configuration.OptimizerVariant, ParameterPlan, entries),
                ages
            );
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Muon candidate allocation failed before adoption.", error);
        }
    }

    private OptimizerParameterMomentState UpdateMatrix(AdmittedStep step, int index)
    {
        ParameterShapeDescriptor descriptor = ParameterPlan[index];
        int count = OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "Muon matrix");
        float[] parameters = new float[count];
        float[] gradients = new float[count];
        bool[] active = new bool[count];
        step.Parameters.CopyParameterBlock(index, 0, parameters);
        step.Gradients.CopyGradientBlock(index, 0, gradients);
        for (int element = 0; element < count; element++)
        {
            active[element] = step.Freeze.IsActive(cohorts.GetCohortOrdinal(index, (ulong)element));
        }
        OptimizerMomentStorage previous = step.State.Payload[index].FirstMoment;
        float[] momentum = MuonStateStorage.Decode(descriptor, previous);
        MuonMatrixUpdate.Apply(
            parameters,
            gradients,
            momentum,
            active,
            checked((int)descriptor.Shape[0]),
            checked((int)descriptor.Shape[1]),
            configuration
        );
        OptimizerMomentStorage next = previous is MuonMomentumStorage linear
            ? MuonMomentumCodec.Encode(descriptor, momentum, active, linear)
            : MuonBinary32MomentumStorage.Create(descriptor, momentum);
        step.Transaction.WriteParameterBlock(index, 0, parameters);
        return new OptimizerParameterMomentState(descriptor.Name, next);
    }
}
