using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.TensorPack.Staging;

namespace Kamerton.Educational.Engine.State;

/// <summary>Stages a complete checkpoint directly into private semantic fp32 arrays.</summary>
internal sealed class EngineStateStagedRecordSink : Binary32ParameterRecordSink
{
    private readonly ParameterShapePlan parameterPlan;

    internal EngineStateStagedRecordSink(ParameterShapePlan parameterPlan)
        : base(
            (parameterPlan ?? throw new ArgumentNullException(nameof(parameterPlan))).Count,
            index => new Binary32ExpectedRecord(
                index,
                parameterPlan[index].Name.CanonicalName,
                parameterPlan[index].Shape
            ),
            static message => new EngineStateException(message)
        )
    {
        this.parameterPlan = parameterPlan;
    }

    internal ParameterRegistry CreateCandidate()
    {
        ParameterRegistryEntry[] entries = CaptureCandidateEntries(
            (parameterIndex, values) =>
            {
                ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
                RequireFinite(values, descriptor.Name.CanonicalName);
                return new ParameterRegistryEntry(
                    descriptor.Name,
                    TensorView.AdmitContiguous(values, descriptor.Shape, ElementDType.Binary32)
                );
            }
        );
        return ParameterRegistry.CreateUpdated(entries);
    }

    internal void ReleaseCandidate()
    {
        ReleaseStagedCandidate();
    }

    private static void RequireFinite(ReadOnlySpan<float> values, string parameterName)
    {
        foreach (float value in values)
        {
            if (!float.IsFinite(value))
            {
                throw new EngineStateException($"Loaded engine parameter {parameterName} contains a nonfinite value.");
            }
        }
    }
}
