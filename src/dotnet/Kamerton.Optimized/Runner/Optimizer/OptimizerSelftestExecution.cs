using System;
using System.IO;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.Optimized.Runner.Training;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Optimizer;

/// <summary>
/// Executes each retained apply through the typed native optimizer-only owner and actual moment codec.
/// </summary>
internal static class OptimizerSelftestExecution
{
    internal static OptimizerSelftestObservation Execute(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        uint applyIndex,
        Action? numericalStarted = null
    )
    {
        ConfigurationRecord selected = Admit(fixture, route);
        RetainedOptimizerSelftestStep step = RetainedOptimizerSelftestStep.Read(fixture, applyIndex);
        return route.ComputeDtype switch
        {
            "fp32" => Execute<float>(selected, step, numericalStarted),
            "bf16" => Execute<BFloat16>(selected, step, numericalStarted),
            _ => throw new ArgumentException("Optimizer selftest requires an admitted fp32 or bf16 route."),
        };
    }

    internal static OptimizerSelftestObservation ReadGolden(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        uint applyIndex
    )
    {
        ConfigurationRecord selected = Admit(fixture, route);
        RetainedOptimizerSelftestState state = RetainedOptimizerSelftestState.ReadGolden(fixture, applyIndex);
        return route.ComputeDtype switch
        {
            "fp32" => ReadGolden<float>(selected, state, applyIndex),
            "bf16" => ReadGolden<BFloat16>(selected, state, applyIndex),
            _ => throw new ArgumentException("Optimizer selftest requires an admitted fp32 or bf16 route."),
        };
    }

    internal static ConfigurationRecord Admit(RetainedSelftestCase fixture, ExecutionConfiguration route)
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
        return
            fixture.CaseId is not ("adamw32_four_apply_v1" or "hybrid_q8_four_apply_v1")
            || fixture.NumericMode != route.ComputeDtype
            || source.ExecutionConfiguration.ComputeDtype != fixture.NumericMode
            ? throw new JsonException("Optimizer selftest requires its retained case and exact selected numeric route.")
            : ConfigurationValidator.Validate(
                new ConfigurationCandidate(
                    source.ContractId,
                    source.ModelConfiguration,
                    source.WorkloadConfiguration,
                    source.OptimizerConfiguration,
                    route
                )
            );
    }

    private static OptimizerSelftestObservation Execute<TStorage>(
        ConfigurationRecord configuration,
        RetainedOptimizerSelftestStep step,
        Action? numericalStarted
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> execution = Resume<TStorage>(configuration, step.StartingState);
        OptimizedTrainingState<TStorage> owner = execution.TrainingOwner;
        using Stream gradientSource = step.Gradients.OpenRead();
        OptimizedGradientRecordSink sink = new(owner.Snapshot.Parameters);
        TensorPackResourceBudget budget = new(
            step.Gradients.ByteCount,
            checked((uint)owner.Snapshot.Parameters.Count),
            step.Gradients.ByteCount
        );
        TensorPackCodec.ReadTensorPack(
            gradientSource,
            step.Gradients.ByteCount,
            step.Gradients.Identity.Sha256,
            budget,
            sink
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizedGradientRegistry gradients = sink.Capture();
        FreezeSelection freeze = OptimizedTrainingInputs.ReadFreeze(step.Freeze.CopyBytes(), plan);
        numericalStarted?.Invoke();
        _ = owner.ApplyOptimizerSnapshot(gradients, freeze);
        return OptimizerSelftestCapture.Capture(step.ApplyIndex, plan, owner.Snapshot);
    }

    private static OptimizerSelftestObservation ReadGolden<TStorage>(
        ConfigurationRecord configuration,
        RetainedOptimizerSelftestState state,
        uint applyIndex
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> execution = Resume<TStorage>(configuration, state);
        return OptimizerSelftestCapture.Capture(
            applyIndex,
            ParameterShapePlan.Create(configuration.ModelConfiguration),
            execution.TrainingOwner.Snapshot
        );
    }

    internal static OptimizedExecution<TStorage> Resume<TStorage>(
        ConfigurationRecord configuration,
        RetainedOptimizerSelftestState state
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizerConfiguration optimizer = RetainedOptimizerSelftestState.RequireOptimizer(
            configuration.OptimizerConfiguration
        );
        using OwnedOptimizerSelftestSources sources = new(state);
        return OptimizedExecution.ResumeTraining<TStorage>(
            configuration.ModelConfiguration,
            configuration.ExecutionConfiguration,
            optimizer,
            sources.Parameters,
            sources.ParameterSha256,
            sources.Descriptor,
            sources.DescriptorSha256,
            sources.State,
            sources.Ledger,
            sources.InitializationBytes,
            sources.ResetBytes,
            sources.ResetSha256
        );
    }
}
