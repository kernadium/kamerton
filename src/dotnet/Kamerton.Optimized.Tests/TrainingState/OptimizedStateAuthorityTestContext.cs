using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TestSupport.Execution;
using Xunit;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>
/// Existing native checkpoint composition over exactly the sources offered to an ordinary state consumer.
/// </summary>
internal static class OptimizedStateAuthorityTestContext
{
    internal static OptimizedTrainingState<TStorage> Resume<TStorage>(OptimizedTrainStepProcessContext context)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        EngineRequest request = context.ParsedRequest;
        ArtifactReference Input(string role)
        {
            return request.Inputs.Single(input => input.Name == role);
        }
        string PathOf(string role)
        {
            return Path.Combine(context.Process.DirectoryPath, Input(role).Path);
        }
        OptimizedTrainingSource Source(string role)
        {
            return new(PathOf(role), ulong.Parse(Input(role).ByteCount, CultureInfo.InvariantCulture));
        }
        ArtifactReference? reset = request.Inputs.SingleOrDefault(input => input.Name == "last_reset_event");
        return OptimizedExecution
            .ResumeTraining<TStorage>(
                context.Model,
                context.Process.Execution,
                context.Optimizer,
                Source("parameters"),
                Input("parameters").Sha256,
                Source("optimizer_state"),
                Input("optimizer_state").Sha256,
                Source("optimizer_state_tensorpack"),
                Source("neuron_reset_ledger"),
                File.ReadAllBytes(PathOf("initialization_record")),
                reset is null ? [] : File.ReadAllBytes(PathOf("last_reset_event")),
                reset?.Sha256
            )
            .TrainingOwner;
    }

    internal static void RequireCheckpoint(
        OptimizedForwardProcessContext process,
        OptimizedExecutionCheckpoint checkpoint
    )
    {
        foreach (
            (string role, Func<Stream> open) in new (string, Func<Stream>)[]
            {
                ("next_parameters", checkpoint.OpenParameters),
                ("next_optimizer_state", checkpoint.OpenOptimizerDescriptor),
                ("next_optimizer_state_tensorpack", checkpoint.OpenOptimizerState),
                ("next_neuron_reset_ledger", checkpoint.OpenGenerationLedger),
            }
        )
        {
            Assert.Equal(PersistedExecutionInputs.ReadMember(open), File.ReadAllBytes(process.OutputPath(role)));
        }
    }

    internal static void ConfigureGraph(OptimizedTrainStepProcessContext context, string verb)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        foreach (
            string role in new[]
            {
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
                "initialization_record",
                "freeze_selection",
            }
        )
        {
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == role));
        }

        context.Request["verb"] = verb;
        context.Request["expected_outputs"] = new JsonArray();
        string[] outputs = verb == "forward" ? ["output", "loss"] : ["backward_output", "gradient_snapshot"];
        foreach (string role in outputs)
        {
            context.Process.DeclareOutput(role);
        }
    }

    internal static JsonElement Provenance(OptimizedForwardProcessContext context)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        return report.RootElement.GetProperty("provenance").Clone();
    }
}
