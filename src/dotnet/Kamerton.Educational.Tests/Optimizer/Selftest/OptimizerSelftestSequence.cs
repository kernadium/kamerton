using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Tests.Optimizer.Selftest;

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
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new JsonException("Optimizer sequence requires its retained workload.");
        EducationalExecution owner = OptimizerSelftestExecution.Resume(
            configuration,
            route,
            RetainedOptimizerSelftestState.ReadInitial(fixture)
        );
        RetainedSelftestArtifact inputSource = fixture.ReadTensorPack("logical_input");
        TensorView input = ReadBatch(inputSource, "input", configuration, workload);
        TensorView target = ReadBatch(fixture.ReadTensorPack("logical_target"), "target", configuration, workload);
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
                _ = owner.TrainStep(
                    workload,
                    input,
                    target,
                    inputSource.Identity.Sha256,
                    OptimizerFreezeSelection.Read(freeze.CopyBytes(), configuration.ModelConfiguration)
                );
                observations.Add(owner.CaptureOptimizerSelftestObservation(index));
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

    private static TensorView ReadBatch(
        RetainedSelftestArtifact artifact,
        string role,
        ConfigurationRecord configuration,
        WorkloadConfiguration workload
    )
    {
        using Stream source = artifact.OpenRead();
        return ForwardTensorInputs.ReadBatch(
            source,
            artifact.ByteCount,
            artifact.Identity.Sha256,
            role,
            configuration.ModelConfiguration,
            workload
        );
    }

    private static void Reset(RetainedSelftestCase fixture, EducationalExecution owner)
    {
        RetainedSelftestArtifact artifact = fixture.ReadArtifact(
            "neuron_reset_event",
            ProtocolConstants.ContractId,
            "application/json"
        );
        NeuronResetEvent reset = NeuronResetEventCodec.Decode(artifact.CopyBytes(), artifact.Identity.Sha256);
        ulong updates = owner.Snapshot.UpdateCount
            ?? throw new InvalidOperationException("Optimizer sequence requires a live native update count.");
        _ = owner.ResetNeurons(
            [.. reset.SelectedSlices.Select(slice => new NeuronCoordinate(slice.BlockNumber, slice.IntermediateIndex))],
            reset.ActionIdentitySha256,
            reset.PolicyIdentitySha256
        );
        if (owner.Snapshot.UpdateCount != updates)
        {
            throw new InvalidOperationException("The native reset must preserve the live optimizer update count.");
        }
    }
}
