using System.Collections.Immutable;
using System.Diagnostics;
using System.Linq;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Kernels;

namespace Kamerton.Educational.Engine;

internal readonly record struct ModelForwardValues(
    TensorView ComputeInput,
    NormalizationStage FinalNormalization,
    Predictions Predictions
);

internal sealed record ModelBackwardResult(GraphLossBackwardResult Loss, TensorView InputGradient);

/// <summary>A stable network structure. Each pass supplies numbers from exactly one parameter generation.</summary>
/// <remarks>Start at src/dotnet/Kamerton.Educational/ModelGuide.md for the model→block→neuron reading path.</remarks>
[DebuggerDisplay("{Blocks.Length} residual blocks")]
internal sealed class Model
{
    internal Model(ModelConfiguration configuration, EducationalExecutionProfile profile)
    {
        Configuration = configuration;
        Profile = profile;
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration).CaptureDescriptors();
        ImmutableArray<ResidualBlock>.Builder blocks = ImmutableArray.CreateBuilder<ResidualBlock>(
            configuration.BlockCount
        );
        for (int blockNumber = 0; blockNumber < configuration.BlockCount; blockNumber++)
        {
            blocks.Add(
                new ResidualBlock(configuration, blockNumber, new BlockParameterNames(plan, blockNumber), profile)
            );
        }

        Blocks = blocks.MoveToImmutable();
        FinalNormalization = new RmsNormLayer(
            "final_normalization",
            new ParameterName("final_normalization.normalization_scale"),
            configuration.RmsEpsilon
        );
        OutputHead = OutputHead.Create(configuration.OutputBias);
    }

    internal ModelConfiguration Configuration { get; }
    internal EducationalExecutionProfile Profile { get; }
    internal InputProjection InputProjection { get; } = new();
    internal ImmutableArray<ResidualBlock> Blocks { get; }
    internal RmsNormLayer FinalNormalization { get; }
    internal OutputHead OutputHead { get; }
    internal ulong CompletedProjectionCount =>
        checked(
            InputProjection.CompletedProjectionCount
            + OutputHead.CompletedProjectionCount
            + Blocks.Aggregate(0UL, static (count, block) =>
                checked(count + block.SwiGlu.CompletedProjectionCount + block.DownProjection.CompletedProjectionCount)
            )
        );

    internal Predictions Forward(TensorView input, ForwardPass pass)
    {
        TensorView computeInput = DTypeConversion.Execute(input, pass.Execution);
        ResidualStream stream = InputProjection.Project(computeInput, pass);
        foreach (ResidualBlock block in Blocks)
        {
            stream = block.Forward(stream, pass);
        }

        NormalizationStage normalized = FinalNormalization.Normalize(stream, pass);
        Predictions predictions = OutputHead.Predict(normalized.Output, pass);
        pass.Observer.ObserveCompleted(new ModelForwardValues(computeInput, normalized, predictions));
        return predictions;
    }

    internal ModelBackwardResult Backward(ActivationCache cache, TensorView target, Loss loss, BackwardPass pass)
    {
        GraphLossBackwardResult measured = loss.Evaluate(
            cache.Output,
            target,
            pass.Execution,
            pass.Observer.CapturePerSampleLosses
        );
        TensorView outputInputGradient = OutputHead.Backward(
            cache.FinalNormalization.Normalized,
            measured.OutputGradient,
            pass
        );
        pass.Observer.RecordFinalNormalizationGradient(outputInputGradient);
        FinalNormalizationActivationRecord final = cache.FinalNormalization;
        ResidualStreamGradient gradient = new(
            FinalNormalization.Backward(
                new NormalizationRecord(final.ResidualStream, final.NormalizationScale, final.InverseRootMeanSquare),
                outputInputGradient,
                pass
            )
        );
        for (int blockNumber = Blocks.Length - 1; blockNumber >= 0; blockNumber--)
        {
            pass.Observer.ArriveAtBlock(blockNumber, gradient);
            gradient = Blocks[blockNumber].Backward(cache.Blocks[blockNumber], gradient, pass);
        }

        return new ModelBackwardResult(measured, InputProjection.Backward(cache.Input, gradient, pass));
    }
}
