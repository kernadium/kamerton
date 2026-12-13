using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Gradient;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;
using Kamerton.TestSupport.StoredAnswerComparison;

namespace Kamerton.Optimized.Tests.StoredAnswerComparison;

/// <summary>
/// Executes dotnet_optimized over authenticated stored-answer inputs and packages raw candidate
/// TensorPacks and checkpoint members for the single canonical Python judge.
/// </summary>
internal sealed class OptimizedScenarioRunner : IStoredAnswerScenarioRunner
{
    public StoredAnswerGraphPackCapture ExecuteGraphPhase(StoredAnswerCase scenario, string phaseId)
    {
        ExecutionConfiguration route = StoredAnswerFormatRules.SelectRoute(
            scenario.NumericMode,
            ExecutionConfigurations.Float32Route,
            ExecutionConfigurations.BFloat16Route
        );
        ConfigurationRecord selected = AdmitConfiguration(scenario, route);
        return route.ComputeDtype switch
        {
            "bf16" => ExecuteGraphPhase<BFloat16>(scenario, selected, phaseId),
            "fp32" => ExecuteGraphPhase<float>(scenario, selected, phaseId),
            _ => throw new InvalidDataException($"Unsupported scenario numeric mode: {scenario.NumericMode}."),
        };
    }

    public CanonicalOptimizerMembers ExecuteOptimizerApply(StoredAnswerCase scenario, uint applyIndex)
    {
        ExecutionConfiguration route = StoredAnswerFormatRules.SelectRoute(
            scenario.NumericMode,
            ExecutionConfigurations.Float32Route,
            ExecutionConfigurations.BFloat16Route
        );
        ConfigurationRecord selected = AdmitConfiguration(scenario, route);
        return route.ComputeDtype switch
        {
            "bf16" => ExecuteOptimizerApply<BFloat16>(scenario, selected, applyIndex),
            "fp32" => ExecuteOptimizerApply<float>(scenario, selected, applyIndex),
            _ => throw new InvalidDataException($"Unsupported scenario numeric mode: {scenario.NumericMode}."),
        };
    }

    private static StoredAnswerGraphPackCapture ExecuteGraphPhase<TStorage>(
        StoredAnswerCase scenario,
        ConfigurationRecord configuration,
        string phaseId
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new InvalidDataException("Graph scenario requires an explicit workload configuration.");

        RetainedSelftestArtifact parameterArtifact = scenario.Fixture.ReadTensorPack(
            StoredAnswerFormatRules.StartingParameterRole(phaseId)
        );
        RetainedSelftestArtifact inputArtifact = scenario.Fixture.ReadTensorPack("logical_input");
        RetainedSelftestArtifact targetArtifact = scenario.Fixture.ReadTensorPack("logical_target");
        OptimizedParameterRegistry parameters = ReadParameters(parameterArtifact, configuration);
        TensorViewBinding input = ReadBatch<TStorage>(inputArtifact, "input", configuration);
        TensorViewBinding target = ReadBatch<TStorage>(targetArtifact, "target", configuration);

        OptimizedGraphEngine<TStorage> owner = new(configuration, parameters);
        try
        {
            OptimizedGraphForwardResult<TStorage> forward = owner.Forward(
                workload,
                input,
                inputArtifact.Identity.Sha256
            );
            Dictionary<string, ITensorPackRecordSource> availableForward = CaptureAllForwardSites(forward, workload);
            IReadOnlyList<string> persistedForwardRoles = StoredAnswerCaseCatalog.ReadPersistedRoleNames(
                scenario,
                $"{phaseId}_expected_forward"
            );
            byte[] forwardPack = SerializeRecords(
                StoredAnswerFormatRules.SelectObservedForward(persistedForwardRoles, availableForward)
            );
            OptimizedGraphBackwardResult<TStorage> backward = owner.Backward(
                workload,
                forward.ActivationCache,
                target,
                inputArtifact.Identity.Sha256
            );
            byte[] backwardPack = SerializeRecords([.. CaptureBackwardSites(backward)]);
            return new StoredAnswerGraphPackCapture(forwardPack, backwardPack);
        }
        finally
        {
            owner.InvalidateActivationCache();
        }
    }

    private static OptimizedParameterRegistry ReadParameters(
        RetainedSelftestArtifact artifact,
        ConfigurationRecord configuration
    )
    {
        using Stream source = artifact.OpenRead();
        return OptimizedForwardInputs.Parameters(source, artifact.ByteCount, artifact.Identity.Sha256, configuration);
    }

    private static TensorViewBinding ReadBatch<TStorage>(
        RetainedSelftestArtifact artifact,
        string role,
        ConfigurationRecord configuration
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using Stream source = artifact.OpenRead();
        return OptimizedForwardInputs.Batch<TStorage>(
            source,
            artifact.ByteCount,
            artifact.Identity.Sha256,
            role,
            configuration
        );
    }

    private static IEnumerable<ITensorPackRecordSource> CaptureBackwardSites<TStorage>(
        OptimizedGraphBackwardResult<TStorage> backward
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        foreach (OptimizedGradientEntry entry in backward.Gradients)
        {
            yield return new FloatingTensorRecordSource<float>(entry.Name.CanonicalName, entry.Tensor);
        }

        yield return new FloatingTensorRecordSource<TStorage>(
            StoredAnswerFormatRules.InputGradientRole,
            backward.InputGradient
        );
        yield return new FloatingTensorRecordSource<float>(StoredAnswerFormatRules.LossRole, backward.Loss);
    }

    private static CanonicalOptimizerMembers ExecuteOptimizerApply<TStorage>(
        StoredAnswerCase scenario,
        ConfigurationRecord configuration,
        uint applyIndex
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RetainedOptimizerSelftestStep step = RetainedOptimizerSelftestStep.Read(scenario.Fixture, applyIndex);
        OptimizedExecution<TStorage> execution = OptimizerSelftestExecution.Resume<TStorage>(
            configuration,
            step.StartingState
        );
        OptimizedTrainingState<TStorage> owner = execution.TrainingOwner;
        OptimizedGradientRecordSink sink = new(owner.Snapshot.Parameters);
        using (Stream gradientSource = step.Gradients.OpenRead())
        {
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
        }

        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizedGradientRegistry gradients = sink.Capture();
        FreezeSelection freeze = OptimizedTrainingInputs.ReadFreeze(step.Freeze.CopyBytes(), plan);
        _ = owner.ApplyOptimizerSnapshot(gradients, freeze);
        using OptimizedExecutionCheckpoint checkpoint = execution.DumpState();
        return StoredAnswerFormatRules.ReadCheckpointMembers(
            checkpoint.OpenParameters(),
            checkpoint.OpenOptimizerDescriptor(),
            checkpoint.OpenOptimizerState(),
            checkpoint.OpenGenerationLedger()
        );
    }

    private static ConfigurationRecord AdmitConfiguration(StoredAnswerCase scenario, ExecutionConfiguration route)
    {
        RetainedSelftestArtifact config = scenario.Fixture.ReadArtifact(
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
            !string.Equals(scenario.Fixture.NumericMode, route.ComputeDtype, StringComparison.Ordinal)
            || !string.Equals(
                source.ExecutionConfiguration.ComputeDtype,
                scenario.Fixture.NumericMode,
                StringComparison.Ordinal
            )
        )
        {
            throw new InvalidDataException("Scenario numeric mode disagrees with selected execution route.");
        }

        return ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                source.ContractId,
                source.ModelConfiguration,
                source.WorkloadConfiguration,
                source.OptimizerConfiguration,
                route
            )
        );
    }

    private static Dictionary<string, ITensorPackRecordSource> CaptureAllForwardSites<TStorage>(
        OptimizedGraphForwardResult<TStorage> forward,
        WorkloadConfiguration workload
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedActivationCache<TStorage> cache = forward.ActivationCache;
        Dictionary<string, ITensorPackRecordSource> captured = [with(StringComparer.Ordinal)];
        for (int index = 0; index < cache.Blocks.Count; index++)
        {
            OptimizedBlockActivation<TStorage> block = cache.Blocks[index];
            string normalizedRole = StoredAnswerFormatRules.BlockNormalizedRole(block.BlockNumber);
            string gateRole = StoredAnswerFormatRules.BlockGateProjectionRole(block.BlockNumber);
            string residualRole = StoredAnswerFormatRules.BlockNextResidualStreamRole(block.BlockNumber);
            FloatTensor<TStorage> nextResidual =
                index + 1 < cache.Blocks.Count
                    ? cache.Blocks[index + 1].Normalization.ResidualStream
                    : cache.FinalActivation.Normalization.ResidualStream;
            captured.Add(normalizedRole, new FloatingTensorRecordSource<TStorage>(normalizedRole, block.Normalized));
            captured.Add(gateRole, new FloatingTensorRecordSource<TStorage>(gateRole, block.SwiGlu.GateProjection));
            captured.Add(residualRole, new FloatingTensorRecordSource<TStorage>(residualRole, nextResidual));
        }

        captured.Add(
            StoredAnswerFormatRules.FinalNormalizationRole,
            new FloatingTensorRecordSource<TStorage>(
                StoredAnswerFormatRules.FinalNormalizationRole,
                cache.FinalActivation.Normalized
            )
        );
        string outputName = StoredAnswerFormatRules.OutputRole(workload);
        captured.Add(outputName, new FloatingTensorRecordSource<TStorage>(outputName, forward.Output));
        return captured;
    }

    private static byte[] SerializeRecords(IReadOnlyList<ITensorPackRecordSource> records)
    {
        using SnapshotArtifactSource staged = SnapshotTensorArtifacts.Prepare(records);
        using MemoryStream buffer = new();
        staged.Source.CopyTo(buffer);
        return buffer.ToArray();
    }
}
