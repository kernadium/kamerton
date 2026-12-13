using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Neurons;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Training;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Runner.Executions;

/// <summary>
/// The runner joins model inspection with matching optimizer-owned memory; no engine/optimizer edge is added.
/// </summary>
internal sealed record NeuronTrainingInspection(
    NeuronInspection Signals,
    NeuronOptimizerMemory? OptimizerMemory,
    NeuronMuonOptimizerMemory? MuonMemory = null
);

internal sealed record NeuronMuonOptimizerMemory(
    OptimizerMomentView UpMomentum,
    OptimizerMomentView GateMomentum,
    OptimizerMomentView DownMomentum,
    ulong CohortOrdinal
);

internal sealed record NeuronOptimizerMemory(
    AdamMomentViews UpMoments,
    AdamMomentViews GateMoments,
    AdamMomentViews DownMoments,
    ulong CohortOrdinal,
    float FirstBetaProduct,
    float SecondBetaProduct
);

public sealed partial class EducationalExecution
{
    internal Model Model => computeParameters.Model;

    /// <summary>
    /// Reads a neuron of this owner's latest matching pass, including already stored gradients if supplied.
    /// </summary>
    internal NeuronTrainingInspection InspectNeuron(
        EducationalExecutionForwardResult forward,
        int blockNumber,
        int intermediateIndex,
        int batchIndex,
        EducationalExecutionBackwardResult? backward = null
    )
    {
        ArgumentNullException.ThrowIfNull(forward);
        lock (operationLock)
        {
            if (
                !ReferenceEquals(forward.Owner, cacheOwner)
                || !ReferenceEquals(forward, latestForward)
                || forward.ActivationCache is null
                || backward is not null && !ReferenceEquals(backward.SourceForward, forward)
            )
            {
                throw new OperatorException(
                    OperatorException.StaleOrMissingCache,
                    "Neuron inspection requires this execution instance's latest retained forward and its matching backward result."
                );
            }

            ArgumentOutOfRangeException.ThrowIfNegative(blockNumber);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockNumber, Model.Blocks.Length);
            ResidualBlock block = Model.Blocks[blockNumber];
            ArgumentOutOfRangeException.ThrowIfNegative(intermediateIndex);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(intermediateIndex, block.SwiGlu.Neurons.Length);
            Neuron neuron = block.SwiGlu.Neurons[intermediateIndex];
            NeuronView view = neuron.View(block.SwiGlu.Bind(computeParameters, block.DownProjection));
            NeuronInspection signals = view.Inspect(forward.ActivationCache, batchIndex, backward?.GradientRegistry);
            if (training is null)
            {
                return new NeuronTrainingInspection(signals, null);
            }

            EducationalTrainingSnapshot snapshot = training.Snapshot;
            if (snapshot.Parameters.ParameterGenerationId != view.Generation)
            {
                throw new OptimizerException(
                    "Neuron inspection requires optimizer memory from the matching generation."
                );
            }

            ParameterShapePlan plan = ParameterShapePlan.Create(ModelConfiguration);
            NeuronParameterSlices slices = neuron.Slices(
                ModelConfiguration.ModelWidth,
                ModelConfiguration.IntermediateWidth
            );
            OptimizerStatePayload moments = snapshot.OptimizerState.Payload;
            ulong cohort = cohortLayout!.GetIntermediateCohortOrdinal(blockNumber, (ulong)intermediateIndex);
            UpdateCohortAgeState ages = snapshot.OptimizerState.CohortAges;
            if (OptimizerVariantContract.IsMuon(snapshot.OptimizerState.OptimizerVariant))
            {
                return new NeuronTrainingInspection(
                    signals,
                    null,
                    MuonMemory(moments, plan, blockNumber, slices, cohort)
                );
            }
            return new NeuronTrainingInspection(signals, AdamMemory(moments, plan, blockNumber, slices, cohort, ages));
        }
    }

    /// <summary>The neuron's Muon momentum: its up and gate rows and its down column.</summary>
    private static NeuronMuonOptimizerMemory MuonMemory(
        OptimizerStatePayload moments,
        ParameterShapePlan plan,
        int blockNumber,
        NeuronParameterSlices slices,
        ulong cohort
    )
    {
        return new NeuronMuonOptimizerMemory(
            new OptimizerMomentView(
                moments[plan.BlockParameterIndex(blockNumber, GraphParameterRole.BlockUpProjectionWeight)].FirstMoment,
                slices.RowOffset,
                1,
                slices.RowLength
            ),
            new OptimizerMomentView(
                moments[
                    plan.BlockParameterIndex(blockNumber, GraphParameterRole.BlockGateProjectionWeight)
                ].FirstMoment,
                slices.RowOffset,
                1,
                slices.RowLength
            ),
            new OptimizerMomentView(
                moments[
                    plan.BlockParameterIndex(blockNumber, GraphParameterRole.BlockDownProjectionWeight)
                ].FirstMoment,
                slices.DownColumnOffset,
                slices.DownColumnStride,
                slices.DownColumnCount
            ),
            cohort
        );
    }

    /// <summary>The neuron's AdamW moments over the same slices, with its cohort's bias-correction products.</summary>
    private static NeuronOptimizerMemory AdamMemory(
        OptimizerStatePayload moments,
        ParameterShapePlan plan,
        int blockNumber,
        NeuronParameterSlices slices,
        ulong cohort,
        UpdateCohortAgeState ages
    )
    {
        return new NeuronOptimizerMemory(
            MomentViews(
                moments[plan.BlockParameterIndex(blockNumber, GraphParameterRole.BlockUpProjectionWeight)],
                slices.RowOffset,
                1,
                slices.RowLength
            ),
            MomentViews(
                moments[plan.BlockParameterIndex(blockNumber, GraphParameterRole.BlockGateProjectionWeight)],
                slices.RowOffset,
                1,
                slices.RowLength
            ),
            MomentViews(
                moments[plan.BlockParameterIndex(blockNumber, GraphParameterRole.BlockDownProjectionWeight)],
                slices.DownColumnOffset,
                slices.DownColumnStride,
                slices.DownColumnCount
            ),
            cohort,
            ages.FirstBetaProduct[(int)cohort],
            ages.SecondBetaProduct[(int)cohort]
        );
    }

    private static AdamMomentViews MomentViews(OptimizerParameterMomentState moments, int offset, int stride, int count)
    {
        return new AdamMomentViews(
            new OptimizerMomentView(moments.FirstMoment, offset, stride, count),
            new OptimizerMomentView(moments.SecondMoment, offset, stride, count)
        );
    }
}
