using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Optimized.Tests.Optimizer.Selftest;

/// <summary>Test-only live-trajectory exercise; never included in the shipped production assembly.</summary>
internal static class OptimizerSelftestSequence
{
    /// <summary>
    /// Executes retained logical batches and the declared reset on one live native owner; golden states are never
    /// adopted.
    /// </summary>
    internal static OptimizerSelftestObservation[] ExecuteSequence(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route
    )
    {
        ConfigurationRecord configuration = OptimizerSelftestExecution.Admit(fixture, route);
        return route.ComputeDtype switch
        {
            "fp32" => ExecuteSequence<float>(fixture, configuration),
            "bf16" => ExecuteSequence<BFloat16>(fixture, configuration),
            _ => throw new ArgumentException("Optimizer sequence requires an admitted fp32 or bf16 route."),
        };
    }

    private static OptimizerSelftestObservation[] ExecuteSequence<TStorage>(
        RetainedSelftestCase fixture,
        ConfigurationRecord configuration
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new JsonException("Optimizer sequence requires its retained workload.");
        OptimizedExecution<TStorage> owner = OptimizerSelftestExecution.Resume<TStorage>(
            configuration,
            RetainedOptimizerSelftestState.ReadInitial(fixture)
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        RetainedSelftestArtifact inputSource = fixture.ReadTensorPack("logical_input");
        using Stream inputBytes = inputSource.OpenRead();
        TensorViewBinding input = OptimizedForwardInputs.Batch<TStorage>(
            inputBytes,
            inputSource.ByteCount,
            inputSource.Identity.Sha256,
            "input",
            configuration
        );
        RetainedSelftestArtifact targetSource = fixture.ReadTensorPack("logical_target");
        using Stream targetBytes = targetSource.OpenRead();
        TensorViewBinding target = OptimizedForwardInputs.Batch<TStorage>(
            targetBytes,
            targetSource.ByteCount,
            targetSource.Identity.Sha256,
            "target",
            configuration
        );
        List<OptimizerSelftestObservation> observations = [];
        try
        {
            for (uint index = 1; index <= 4; index++)
            {
                string prefix = "apply" + index.ToString("D2", CultureInfo.InvariantCulture) + "_";
                RetainedSelftestArtifact freeze = fixture.ReadArtifact(
                    prefix + "freeze_selection",
                    ProtocolConstants.ContractId,
                    "application/json"
                );
                _ = owner.TrainingOwner.TrainStepForExecution(
                    workload,
                    input,
                    target,
                    inputSource.Identity.Sha256,
                    OptimizedTrainingInputs.ReadFreeze(freeze.CopyBytes(), plan)
                );
                observations.Add(OptimizerSelftestCapture.Capture(index, plan, owner.TrainingOwner.Snapshot));
                if (index == 2)
                {
                    Reset(fixture, owner);
                }
            }
            return [.. observations];
        }
        catch
        {
            foreach (OptimizerSelftestObservation observation in observations)
            {
                observation.Dispose();
            }
            throw;
        }
    }

    private static void Reset<TStorage>(RetainedSelftestCase fixture, OptimizedExecution<TStorage> owner)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RetainedSelftestArtifact artifact = fixture.ReadArtifact(
            "neuron_reset_event",
            ProtocolConstants.ContractId,
            "application/json"
        );
        NeuronResetEvent reset = NeuronResetEventCodec.Decode(artifact.CopyBytes(), artifact.Identity.Sha256);
        ulong updates = owner.TrainingOwner.Snapshot.OptimizerState.CohortAges.UpdateCount;
        _ = owner.ResetNeurons(
            [.. reset.SelectedSlices.Select(slice => new NeuronCoordinate(slice.BlockNumber, slice.IntermediateIndex))],
            reset.ActionIdentitySha256,
            reset.PolicyIdentitySha256
        );
        if (owner.TrainingOwner.Snapshot.OptimizerState.CohortAges.UpdateCount != updates)
        {
            throw new InvalidOperationException("The native reset must preserve the live optimizer update count.");
        }
    }
}
