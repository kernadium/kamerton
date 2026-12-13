using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner;

/// <summary>Executes the retained graph row through ordinary typed optimized graph, cache and backward paths.</summary>
internal static class GraphSelftestExecution
{
    internal static (SnapshotArtifactSource Forward, SnapshotArtifactSource Backward) Execute(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        Action? numericalStarted = null
    )
    {
        RetainedSelftestArtifact config = fixture.ReadArtifact(
            "configuration",
            ConfigurationRecord.ContractId,
            "application/json"
        );
        ConfigurationCandidate source = ConfigurationCodec.Parse(
            config.CopyBytes(),
            checked((int)config.ByteCount),
            config.Identity.Sha256
        );
        _ = ConfigurationValidator.ValidateInitializationSource(source);
        if (
            fixture.CaseId != "case1_benign_graph_v1"
            || fixture.NumericMode != route.ComputeDtype
            || source.ExecutionConfiguration.ComputeDtype != fixture.NumericMode
        )
        {
            throw new JsonException(
                "Graph selftest must execute its retained case on the exact selected numeric route."
            );
        }
        // The retained neutral producer metadata is authenticated, not adopted as an executable backend.
        ConfigurationRecord selected = ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                source.ContractId,
                source.ModelConfiguration,
                source.WorkloadConfiguration,
                source.OptimizerConfiguration,
                route
            )
        );
        return route.ComputeDtype switch
        {
            "fp32" => Execute<float>(fixture, selected, numericalStarted),
            "bf16" => Execute<BFloat16>(fixture, selected, numericalStarted),
            _ => throw new ArgumentException("Graph selftest requires an admitted fp32 or bf16 route."),
        };
    }

    private static (SnapshotArtifactSource Forward, SnapshotArtifactSource Backward) Execute<TStorage>(
        RetainedSelftestCase fixture,
        ConfigurationRecord configuration,
        Action? numericalStarted
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new JsonException("Graph selftest requires its retained workload.");
        RetainedSelftestArtifact parameterArtifact = fixture.ReadTensorPack("initial_parameters");
        RetainedSelftestArtifact inputArtifact = fixture.ReadTensorPack("logical_input");
        RetainedSelftestArtifact targetArtifact = fixture.ReadTensorPack("logical_target");
        using Stream parameterSource = parameterArtifact.OpenRead();
        OptimizedParameterRegistry parameters = OptimizedForwardInputs.Parameters(
            parameterSource,
            parameterArtifact.ByteCount,
            parameterArtifact.Identity.Sha256,
            configuration
        );
        using Stream inputSource = inputArtifact.OpenRead();
        TensorViewBinding input = OptimizedForwardInputs.Batch<TStorage>(
            inputSource,
            inputArtifact.ByteCount,
            inputArtifact.Identity.Sha256,
            "input",
            configuration
        );
        using Stream targetSource = targetArtifact.OpenRead();
        TensorViewBinding target = OptimizedForwardInputs.Batch<TStorage>(
            targetSource,
            targetArtifact.ByteCount,
            targetArtifact.Identity.Sha256,
            "target",
            configuration
        );

        OptimizedGraphEngine<TStorage> owner = new(configuration, parameters);
        numericalStarted?.Invoke();
        OptimizedGraphForwardResult<TStorage> forward = owner.Forward(workload, input, inputArtifact.Identity.Sha256);
        OptimizedActivationCache<TStorage> cache = forward.ActivationCache;
        SnapshotArtifactSource observedForward = PrepareForward(forward);
        try
        {
            OptimizedGraphBackwardResult<TStorage> backward = owner.Backward(
                workload,
                cache,
                target,
                inputArtifact.Identity.Sha256
            );
            List<ITensorPackRecordSource> backwardRecords =
            [
                .. backward.Gradients.Select(entry =>
                    (ITensorPackRecordSource)
                        new FloatingTensorRecordSource<float>(entry.Name.CanonicalName, entry.Tensor)
                ),
            ];
            backwardRecords.Add(new FloatingTensorRecordSource<TStorage>("input_gradient", backward.InputGradient));
            backwardRecords.Add(new FloatingTensorRecordSource<float>("loss", backward.Loss));
            return (observedForward, SnapshotTensorArtifacts.Prepare(backwardRecords));
        }
        catch
        {
            observedForward.Dispose();
            throw;
        }
        finally
        {
            owner.InvalidateActivationCache();
        }
    }

    /// <summary>Captures each block's next residual stream and the prediction, in graph order.</summary>
    private static SnapshotArtifactSource PrepareForward<TStorage>(OptimizedGraphForwardResult<TStorage> forward)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        List<ITensorPackRecordSource> forwardRecords = [];
        OptimizedActivationCache<TStorage> cache = forward.ActivationCache;
        for (int index = 0; index < cache.Blocks.Count; index++)
        {
            // The next normalization retains the actual preceding residual output; no recomputation or second store.
            FloatTensor<TStorage> residual =
                index + 1 < cache.Blocks.Count
                    ? cache.Blocks[index + 1].Normalization.ResidualStream
                    : cache.FinalActivation.Normalization.ResidualStream;
            string name =
                "blocks."
                + cache.Blocks[index].BlockNumber.ToString("D8", CultureInfo.InvariantCulture)
                + ".next_residual_stream";
            forwardRecords.Add(new FloatingTensorRecordSource<TStorage>(name, residual));
        }
        forwardRecords.Add(new FloatingTensorRecordSource<TStorage>("prediction", forward.Output));
        return SnapshotTensorArtifacts.Prepare(forwardRecords);
    }
}
