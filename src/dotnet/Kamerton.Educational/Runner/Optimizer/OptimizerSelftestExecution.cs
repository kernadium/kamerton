using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>
/// Executes each retained apply from its authenticated starting state through the native optimizer-only owner.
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
        ConfigurationRecord configuration = Admit(fixture, route);
        RetainedOptimizerSelftestStep step = RetainedOptimizerSelftestStep.Read(fixture, applyIndex);
        EducationalExecution owner = Resume(configuration, route, step.StartingState);
        using Stream gradientSource = step.Gradients.OpenRead();
        Dictionary<string, TensorView> tensors = ForwardTensorInputs.ReadParameters(
            gradientSource,
            step.Gradients.ByteCount,
            step.Gradients.Identity.Sha256,
            configuration.ModelConfiguration
        );
        string[] frozen = OptimizerFreezeSelection.Read(step.Freeze.CopyBytes(), configuration.ModelConfiguration);
        GradientRegistry gradients = owner.CaptureImportedGradients(tensors);
        numericalStarted?.Invoke();
        _ = owner.ApplyOptimizerOnlyGradients(gradients, frozen);
        return owner.CaptureOptimizerSelftestObservation(applyIndex);
    }

    internal static OptimizerSelftestObservation ReadGolden(
        RetainedSelftestCase fixture,
        ExecutionConfiguration route,
        uint applyIndex
    )
    {
        ConfigurationRecord configuration = Admit(fixture, route);
        EducationalExecution owner = Resume(
            configuration,
            route,
            RetainedOptimizerSelftestState.ReadGolden(fixture, applyIndex)
        );
        return owner.CaptureOptimizerSelftestObservation(applyIndex);
    }

    internal static ConfigurationRecord Admit(RetainedSelftestCase fixture, ExecutionConfiguration route)
    {
        ConfigurationRecord configuration = RetainedSelftestConfiguration.Read(fixture);
        string mode = configuration.ExecutionConfiguration.ComputeDtype switch
        {
            NumericDtype.Float32 => "fp32",
            NumericDtype.Bfloat16 => "bf16",
            _ => throw new JsonException("Optimizer selftest source requires an explicit fp32 or bf16 mode."),
        };
        return
            fixture.CaseId is not ("adamw32_four_apply_v1" or "hybrid_q8_four_apply_v1")
            || fixture.NumericMode != route.ComputeDtype
            || fixture.NumericMode != mode
            ? throw new JsonException("Optimizer selftest requires its retained case and exact selected numeric route.")
            : configuration;
    }

    internal static EducationalExecution Resume(
        ConfigurationRecord configuration,
        ExecutionConfiguration route,
        RetainedOptimizerSelftestState state
    )
    {
        OptimizerConfiguration optimizer = RetainedOptimizerSelftestState.RequireOptimizer(
            configuration.OptimizerConfiguration
        );
        using OwnedOptimizerSelftestSources sources = new(state);
        return EducationalExecution.ResumeTraining(
            configuration.ModelConfiguration,
            route,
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
