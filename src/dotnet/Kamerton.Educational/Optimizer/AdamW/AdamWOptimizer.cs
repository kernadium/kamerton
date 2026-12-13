using System;
using System.Diagnostics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Optimizer.Parameter;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.AdamW;

/// <summary>AdamW configured for one admitted plan; each step accepts and returns immutable external state.</summary>
/// <remarks>Resume constructs another optimizer when an allowed configuration setting changes.</remarks>
[DebuggerDisplay("{Configuration.OptimizerVariant}, {ParameterPlan.Count} parameter tensors")]
internal sealed class AdamWOptimizer
{
    private readonly UpdateCohortMap[] cohortMaps;

    internal AdamWOptimizer(OptimizerConfiguration optimizerConfiguration, ParameterShapePlan parameterPlan)
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        try
        {
            Configuration = optimizerConfiguration;
            Variant = AdamWVariant.From(optimizerConfiguration.OptimizerVariant);
            ParameterPlan = parameterPlan.CaptureDescriptors();
            Cohorts = OptimizerCohortLayout.Create(ParameterPlan);
            Law = new AdamWUpdateLaw(optimizerConfiguration);
            cohortMaps = OptimizerArrayAllocation.Allocate<UpdateCohortMap>((ulong)ParameterPlan.Count, "cohort maps");
            for (int parameterIndex = 0; parameterIndex < cohortMaps.Length; parameterIndex++)
            {
                cohortMaps[parameterIndex] = Cohorts.Describe(parameterIndex);
            }
        }
        catch (OutOfMemoryException error)
        {
            throw new OptimizerException("Optimizer construction allocation failed before adoption.", error);
        }
    }

    internal OptimizerConfiguration Configuration { get; }
    internal AdamWVariant Variant { get; }
    internal ParameterShapePlan ParameterPlan { get; }
    internal OptimizerCohortLayout Cohorts { get; }
    internal AdamWUpdateLaw Law { get; }

    internal UpdateCohortMap CohortMap(int parameterIndex)
    {
        return cohortMaps[parameterIndex];
    }

    internal OptimizerStepCandidate Step(
        OptimizerStepRequest request,
        IOptimizerParameterUpdateTransaction parameterUpdateTransaction
    )
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(parameterUpdateTransaction);
        try
        {
            AdmittedStep step = AdmittedStep.Authenticate(
                ParameterPlan,
                Configuration.OptimizerVariant,
                request,
                parameterUpdateTransaction
            );
            UpdateCohortAgeState ages = UpdateCohortAgeTransition.Advance(
                Cohorts,
                Configuration,
                step.State.CohortAges,
                step.Freeze
            );
            BiasCorrections corrections = BiasCorrections.ForActiveCohorts(ages, step.Freeze);
            OptimizerStatePayload payload = UpdateParameters(step, corrections);
            return Complete(step, payload, ages);
        }
        catch (OutOfMemoryException error)
        {
            throw AllocationFailure(error);
        }
    }

    private OptimizerStatePayload UpdateParameters(AdmittedStep step, BiasCorrections corrections)
    {
        OptimizerParameterMomentState[] entries = OptimizerArrayAllocation.Allocate<OptimizerParameterMomentState>(
            (ulong)ParameterPlan.Count,
            "optimizer-step state candidate"
        );
        for (int parameterIndex = 0; parameterIndex < ParameterPlan.Count; parameterIndex++)
        {
            ParameterUpdate update = new(this, step, parameterIndex, corrections);
            entries[parameterIndex] = ParameterMoments.From(step.State.Payload[parameterIndex]).Update(update);
        }
        return Variant.CreatePayload(ParameterPlan, entries);
    }

    private OptimizerStepCandidate Complete(AdmittedStep step, OptimizerStatePayload payload, UpdateCohortAgeState ages)
    {
        return OptimizerStepCompletion.Complete(ParameterPlan, Configuration.OptimizerVariant, step, payload, ages);
    }

    private static OptimizerException AllocationFailure(OutOfMemoryException error)
    {
        return new OptimizerException("Optimizer-step candidate allocation failed before adoption.", error);
    }
}
