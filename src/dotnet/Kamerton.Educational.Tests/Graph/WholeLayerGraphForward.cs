using System.Globalization;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Kernels.Dense;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.Residual;
using Kamerton.Educational.Kernels.RmsNorm;
using Kamerton.Educational.Kernels.SwiGlu;

namespace Kamerton.Educational.Tests.Graph;

// Test-only whole-layer reference.
// It calls the unchanged direct tensor operators; this is not another engine or runtime strategy.
internal static class WholeLayerGraphForward
{
    internal static GraphForwardResult Execute(
        ModelConfiguration configuration,
        WorkloadConfiguration workload,
        ComputeParameterRegistry parameters,
        TensorView input,
        string batchIdentity,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        BatchIdentity checkedBatchIdentity = GraphForward.AdmitInput(
            configuration,
            workload,
            parameters,
            input,
            batchIdentity,
            executionConfiguration
        );
        const bool RetainActivationCache = true;

        TensorView computeInput = DTypeConversion.Execute(input, executionConfiguration);
        TensorView residualStream = Project(
            computeInput,
            parameters.GetTensor(new ParameterName("input_projection.weight")),
            executionConfiguration
        );
        BlockActivationRecord[]? blocks = RetainActivationCache
            ? new BlockActivationRecord[configuration.BlockCount]
            : null;
        for (int blockNumber = 0; blockNumber < configuration.BlockCount; blockNumber++)
        {
            (TensorView nextResidualStream, BlockActivationRecord? block) = ExecuteBlock(
                configuration,
                parameters,
                residualStream,
                blockNumber,
                executionConfiguration,
                RetainActivationCache
            );
            residualStream = nextResidualStream;
            blocks?[blockNumber] = block!;
        }

        TensorView finalScale = parameters.GetTensor(new ParameterName("final_normalization.normalization_scale"));
        RmsNormForwardResult finalNormalization = RmsNormForward.Execute(
            residualStream,
            finalScale,
            configuration.RmsEpsilon,
            executionConfiguration
        );
        TensorView output = ExecuteOutputProjection(
            configuration,
            parameters,
            finalNormalization.Normalized,
            executionConfiguration
        );
        ActivationCache cache = new(
            configuration,
            workload,
            executionConfiguration.Profile,
            parameters.ParameterGenerationId,
            checkedBatchIdentity,
            computeInput,
            output,
            blocks!,
            new FinalNormalizationActivationRecord(
                residualStream,
                finalScale,
                finalNormalization.MeanSquare,
                finalNormalization.InverseRootMeanSquare,
                finalNormalization.Normalized
            )
        );
        parameters.RegisterActivationCache(cache);
        return new GraphForwardResult(output, cache);
    }

    private static (TensorView NextResidualStream, BlockActivationRecord? Cache) ExecuteBlock(
        ModelConfiguration configuration,
        ComputeParameterRegistry parameters,
        TensorView residualStream,
        int blockNumber,
        ValidatedExecutionConfiguration executionConfiguration,
        bool retainActivationCache
    )
    {
        string prefix = "blocks." + blockNumber.ToString("D8", CultureInfo.InvariantCulture) + ".";
        TensorView scale = parameters.GetTensor(new ParameterName(prefix + "normalization_scale"));
        RmsNormForwardResult normalization = RmsNormForward.Execute(
            residualStream,
            scale,
            configuration.RmsEpsilon,
            executionConfiguration
        );
        TensorView upProjection = Project(
            normalization.Normalized,
            parameters.GetTensor(new ParameterName(prefix + "up_projection.weight")),
            executionConfiguration
        );
        TensorView gateProjection = Project(
            normalization.Normalized,
            parameters.GetTensor(new ParameterName(prefix + "gate_projection.weight")),
            executionConfiguration
        );
        TensorView gatedActivation = SwiGluForward.Execute(upProjection, gateProjection, executionConfiguration);
        TensorView blockDelta = Project(
            gatedActivation,
            parameters.GetTensor(new ParameterName(prefix + "down_projection.weight")),
            executionConfiguration
        );
        TensorView nextResidualStream = ResidualForward.Execute(residualStream, blockDelta, executionConfiguration);
        return (
            nextResidualStream,
            retainActivationCache
                ? new BlockActivationRecord(
                    blockNumber,
                    residualStream,
                    scale,
                    normalization.MeanSquare,
                    normalization.InverseRootMeanSquare,
                    normalization.Normalized,
                    upProjection,
                    gateProjection,
                    gatedActivation,
                    nextResidualStream
                )
                : null
        );
    }

    private static TensorView ExecuteOutputProjection(
        ModelConfiguration configuration,
        ComputeParameterRegistry parameters,
        TensorView finalNormalized,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        TensorView weight = parameters.GetTensor(new ParameterName("output_projection.weight"));
        return configuration.OutputBias
            ? DenseForward
                .Execute(
                    finalNormalized,
                    weight,
                    parameters.GetTensor(new ParameterName("output_projection.bias")),
                    executionConfiguration
                )
                .Result
            : Project(finalNormalized, weight, executionConfiguration);
    }

    private static TensorView Project(
        TensorView input,
        TensorView weight,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        return MatrixMultiplication.Execute(input, weight.TransposeRankTwo(), executionConfiguration).Result;
    }
}
