using System;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.SnapshotArtifacts.EngineState;
using Kamerton.TensorPack.Staging;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Engine.State;

/// <summary>Stages a complete checkpoint directly into private semantic fp32 arrays.</summary>
internal sealed class EngineStateStagedRecordSink : Binary32ParameterRecordSink
{
    private readonly ConfigurationRecord configuration;
    private readonly ParameterShapePlan parameterPlan;

    internal EngineStateStagedRecordSink(ConfigurationRecord configuration, ParameterShapePlan parameterPlan)
        : base(
            RequireCount(configuration, parameterPlan),
            index => new Binary32ExpectedRecord(
                index,
                parameterPlan[index].Name.CanonicalName,
                parameterPlan[index].Shape
            ),
            static message => new EngineStateException(message)
        )
    {
        this.configuration = configuration;
        this.parameterPlan = parameterPlan;
    }

    private static int RequireCount(ConfigurationRecord configuration, ParameterShapePlan parameterPlan)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        ArgumentNullException.ThrowIfNull(parameterPlan);
        return parameterPlan.Count;
    }

    internal OptimizedParameterRegistry CreateCandidate()
    {
        OptimizedParameterCandidate[] candidates = CaptureCandidateEntries(
            (parameterIndex, values) =>
            {
                ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
                KernelGuard.RequireFinite(values, descriptor.Name.CanonicalName);
                return new OptimizedParameterCandidate(
                    descriptor.Name,
                    TensorViewBinding.Create(FloatTensor.Create(values, descriptor.Shape))
                );
            }
        );
        return OptimizedParameterRegistry.Create(configuration, candidates);
    }

    internal void ReleaseCandidate()
    {
        ClearStagedValues();
        ReleaseStagedCandidate();
    }
}
