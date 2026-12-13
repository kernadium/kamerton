using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;
using Kamerton.TestSupport.StoredAnswerComparison;

namespace Kamerton.Educational.Tests.StoredAnswerComparison;

/// <summary>
/// Executes dotnet_educational over authenticated stored-answer inputs and packages raw candidate
/// TensorPacks and checkpoint members for the single canonical Python judge.
/// </summary>
internal sealed class EducationalScenarioRunner : IStoredAnswerScenarioRunner
{
    public StoredAnswerGraphPackCapture ExecuteGraphPhase(StoredAnswerCase scenario, string phaseId)
    {
        ConfigurationRecord configuration = RetainedSelftestConfiguration.Read(scenario.Fixture);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new InvalidDataException("Graph scenario requires an explicit workload configuration.");

        ModelConfiguration model = configuration.ModelConfiguration;
        ExecutionConfiguration route = StoredAnswerFormatRules.SelectRoute(
            scenario.NumericMode,
            EducationalExecution.Float32Route,
            EducationalExecution.BFloat16Route
        );
        RetainedSelftestArtifact parameterArtifact = scenario.Fixture.ReadTensorPack(
            StoredAnswerFormatRules.StartingParameterRole(phaseId)
        );
        RetainedSelftestArtifact inputArtifact = scenario.Fixture.ReadTensorPack("logical_input");
        RetainedSelftestArtifact targetArtifact = scenario.Fixture.ReadTensorPack("logical_target");
        Dictionary<string, TensorView> parameters = ReadParameters(parameterArtifact, model);
        TensorView input = ReadBatch(inputArtifact, "input", model, workload);
        TensorView target = ReadBatch(targetArtifact, "target", model, workload);
        EducationalExecution owner = EducationalExecution.CreateGraph(model, route, parameters);
        EducationalExecutionForwardResult forward = owner.ForwardForBackward(
            workload,
            input,
            target,
            inputArtifact.Identity.Sha256
        );
        Dictionary<string, TensorPackRecord> availableForward = CaptureAllForwardSites(forward, workload);
        EducationalExecutionBackwardResult backward = owner.Backward(
            workload,
            forward,
            target,
            inputArtifact.Identity.Sha256
        );
        IReadOnlyList<string> persistedForwardRoles = StoredAnswerCaseCatalog.ReadPersistedRoleNames(
            scenario,
            $"{phaseId}_expected_forward"
        );
        List<TensorPackRecord> selectedForward = StoredAnswerFormatRules.SelectObservedForward(
            persistedForwardRoles,
            availableForward
        );
        List<TensorPackRecord> backwardRecords = CaptureBackwardSites(backward);
        return new StoredAnswerGraphPackCapture(
            TensorPackCodec.WriteTensorPack(selectedForward),
            TensorPackCodec.WriteTensorPack(backwardRecords)
        );
    }

    public CanonicalOptimizerMembers ExecuteOptimizerApply(StoredAnswerCase scenario, uint applyIndex)
    {
        ConfigurationRecord configuration = RetainedSelftestConfiguration.Read(scenario.Fixture);
        ExecutionConfiguration route = StoredAnswerFormatRules.SelectRoute(
            scenario.NumericMode,
            EducationalExecution.Float32Route,
            EducationalExecution.BFloat16Route
        );
        RetainedOptimizerSelftestStep step = RetainedOptimizerSelftestStep.Read(scenario.Fixture, applyIndex);
        EducationalExecution owner = OptimizerSelftestExecution.Resume(configuration, route, step.StartingState);
        Dictionary<string, TensorView> gradientTensors = ReadParameters(
            step.Gradients,
            configuration.ModelConfiguration
        );
        string[] frozen = OptimizerFreezeSelection.Read(step.Freeze.CopyBytes(), configuration.ModelConfiguration);
        GradientRegistry gradients = owner.CaptureImportedGradients(gradientTensors);
        _ = owner.ApplyOptimizerOnlyGradients(gradients, frozen);
        using EducationalExecutionCheckpoint checkpoint = owner.DumpState();
        return StoredAnswerFormatRules.ReadCheckpointMembers(
            checkpoint.OpenParameters(),
            checkpoint.OpenOptimizerDescriptor(),
            checkpoint.OpenOptimizerState(),
            checkpoint.OpenGenerationLedger()
        );
    }

    private static Dictionary<string, TensorView> ReadParameters(
        RetainedSelftestArtifact artifact,
        ModelConfiguration model
    )
    {
        using Stream stream = artifact.OpenRead();
        return ForwardTensorInputs.ReadParameters(stream, artifact.ByteCount, artifact.Identity.Sha256, model);
    }

    private static TensorView ReadBatch(
        RetainedSelftestArtifact artifact,
        string role,
        ModelConfiguration model,
        WorkloadConfiguration workload
    )
    {
        using Stream stream = artifact.OpenRead();
        return ForwardTensorInputs.ReadBatch(
            stream,
            artifact.ByteCount,
            artifact.Identity.Sha256,
            role,
            model,
            workload
        );
    }

    private static Dictionary<string, TensorPackRecord> CaptureAllForwardSites(
        EducationalExecutionForwardResult forward,
        WorkloadConfiguration workload
    )
    {
        ActivationCache cache = forward.ActivationCache
            ?? throw new InvalidOperationException("Forward-for-backward result lacks its activation cache.");

        Dictionary<string, TensorPackRecord> captured = [with(StringComparer.Ordinal)];
        foreach (BlockActivationRecord block in cache.Blocks)
        {
            string normalizedRole = StoredAnswerFormatRules.BlockNormalizedRole(block.BlockNumber);
            string gateRole = StoredAnswerFormatRules.BlockGateProjectionRole(block.BlockNumber);
            string residualRole = StoredAnswerFormatRules.BlockNextResidualStreamRole(block.BlockNumber);
            captured.Add(normalizedRole, ForwardTensorArtifacts.Capture(normalizedRole, block.Normalized));
            captured.Add(gateRole, ForwardTensorArtifacts.Capture(gateRole, block.GateProjection));
            captured.Add(residualRole, ForwardTensorArtifacts.Capture(residualRole, block.NextResidualStream));
        }

        captured.Add(
            StoredAnswerFormatRules.FinalNormalizationRole,
            ForwardTensorArtifacts.Capture(
                StoredAnswerFormatRules.FinalNormalizationRole,
                cache.FinalNormalization.Normalized
            )
        );
        string outputName = StoredAnswerFormatRules.OutputRole(workload);
        captured.Add(outputName, ForwardTensorArtifacts.Capture(outputName, forward.Output));
        return captured;
    }

    private static List<TensorPackRecord> CaptureBackwardSites(EducationalExecutionBackwardResult backward)
    {
        List<TensorPackRecord> captured = [];
        foreach (KeyValuePair<string, TensorView> entry in backward.Gradients)
        {
            captured.Add(ForwardTensorArtifacts.Capture(entry.Key, entry.Value));
        }

        captured.Add(ForwardTensorArtifacts.Capture(StoredAnswerFormatRules.InputGradientRole, backward.InputGradient));
        captured.Add(
            ForwardTensorArtifacts.Capture(
                StoredAnswerFormatRules.LossRole,
                TensorView.AdmitContiguous([backward.Loss], new TensorShape([]), ElementDType.Binary32)
            )
        );
        return captured;
    }
}
