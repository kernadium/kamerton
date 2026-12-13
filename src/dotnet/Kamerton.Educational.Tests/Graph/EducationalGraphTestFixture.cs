using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Shared one-block graph construction for forward and backward composition tests.</summary>
internal static class EducationalGraphTestFixture
{
    internal static TensorView Binary32(float[] values, ulong[] dimensions)
    {
        return TensorView.AdmitContiguous(values, new TensorShape(dimensions), ElementDType.Binary32);
    }

    internal static ModelConfiguration Configuration(
        bool outputBias = true,
        int outputWidth = 1,
        double rmsEpsilon = 1.0E-6
    )
    {
        return new ModelConfiguration(
            inputWidth: 1,
            modelWidth: 1,
            intermediateWidth: 1,
            blockCount: 1,
            outputWidth,
            outputBias,
            rmsEpsilon
        );
    }

    internal static WorkloadConfiguration Workload(LossIdentity? lossIdentity = LossIdentity.MeanSquaredError)
    {
        return new WorkloadConfiguration(1, lossIdentity);
    }

    internal static ValidatedExecutionConfiguration Execution(EducationalExecutionProfile profile)
    {
        return new ValidatedExecutionConfiguration(profile);
    }

    internal static ParameterRegistry MasterParameters(ModelConfiguration configuration)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        float[] matrixValues = [1.0F, 2.0F, 3.0F, 4.0F, 5.0F];
        List<InitialMatrixCandidate> candidates = [with(plan.MatrixCount)];
        for (int matrixIndex = 0; matrixIndex < plan.MatrixCount; matrixIndex++)
        {
            ParameterShapeDescriptor descriptor = plan.GetMatrixDescriptor(matrixIndex);
            float[] values = new float[checked((int)descriptor.Shape.ElementCount)];
            Array.Fill(values, matrixValues[matrixIndex]);
            candidates.Add(
                new InitialMatrixCandidate(descriptor.Name, Binary32(values, descriptor.Shape.Dimensions.ToArray()))
            );
        }

        return ParameterRegistry.CreateInitial(configuration, candidates);
    }

    internal static TensorView Unsigned32(uint[] values, ulong[] dimensions)
    {
        return TensorView.AdmitContiguous(values, new TensorShape(dimensions), ElementDType.Unsigned32);
    }
}
