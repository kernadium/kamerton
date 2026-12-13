using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;

namespace Kamerton.Educational.Tests.TrainStep;

/// <summary>Actual process fixture reusing the existing initialization and ordinary batch sources.</summary>
internal sealed class TrainStepOperationTestContext : IDisposable
{
    internal TrainStepOperationTestContext(ApplyOptimizerTestContext source)
    {
        Context = new(loss: LossIdentity.MeanSquaredError);
        Context.AdoptRequestEnvelope(source.Apply, "train-step", static name =>
            name is not ("gradient_snapshot" or "gradient_snapshot_report")
        );
        Context.CopyInputsFrom(source.Backward, static name => name is "input" or "target" or "parameter_state_report");

        Context.DeclareOutput("output");
        Context.DeclareOutput("backward_output");
        Context.DeclareOutput("gradient_snapshot");
    }

    internal ForwardOperationTestContext Context { get; }

    internal void ContinueFrom(ForwardOperationTestContext prior)
    {
        foreach (
            string role in new[]
            {
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            }
        )
        {
            ArtifactReference original = Context.Request["inputs"]!
                .AsArray()
                .Single(input => input!["name"]!.GetValue<string>() == role)!
                .Deserialize<ArtifactReference>()!;
            Context.WriteArtifact(
                role,
                File.ReadAllBytes(prior.OutputPath("next_" + role)),
                original.ContractId,
                original.MediaType
            );
        }

        Context.WriteArtifact(
            "parameter_state_report",
            File.ReadAllBytes(prior.ReportPath),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }

    internal async Task<RunnerProcessParityTests.ProcessResult> Run()
    {
        Context.SaveRequest();
        return await RunnerProcessParityTests.RunBuiltAppHost(
            Context.DirectoryPath,
            "train-step",
            BackwardCacheTestContext.FixtureEnvironment
        );
    }

    public void Dispose()
    {
        Context.Dispose();
    }
}
