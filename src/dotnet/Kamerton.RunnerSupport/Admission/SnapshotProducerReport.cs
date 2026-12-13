using System;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.RunnerSupport.Admission;

internal static class ActivationCacheProducerReport
{
    internal static ActivationCacheSnapshot Read(string requestPath, ArtifactReference artifact, EngineRequest consumer)
    {
        ActivationCacheSnapshot evidence = ActivationCacheSnapshot.Read(
            ArtifactPath.ReadAuthenticatedMetadata(requestPath, artifact)
        );
        EngineReport report = evidence.Report;

        // Reuse the current forward role/configuration admission; no old producer contract is accepted.
        OutputDeclaration[] outputs =
        [
            .. report.Outputs.Select(output => new OutputDeclaration(
                output.Name,
                output.ContractId,
                output.MediaType,
                output.Path
            )),
        ];
        EngineRequest producer = new(
            report.ContractId,
            report.RequestId,
            report.Verb,
            consumer.OutputDirectory,
            report.RequestedExecution,
            false,
            consumer.Configuration,
            report.Inputs,
            outputs
        );
        return ForwardRequestContract.Admit(producer).ExportCache
            ? evidence
            : throw new ArgumentException("Producer report does not publish an activation cache.");
    }
}

/// <summary>One closed authenticated report decoder shared by native graph-snapshot consumers.</summary>
internal static class SnapshotProducerReport
{
    internal static EngineReport Read(string requestPath, ArtifactReference artifact)
    {
        return AuthenticatedProducerReport.Read(ArtifactPath.ReadAuthenticatedMetadata(requestPath, artifact));
    }

    internal static void RequireGraphProvenance(EngineReport report)
    {
        SnapshotJson.RequireEqual(
            report.Provenance.GetProperty("train_steps"),
            JsonSerializer.SerializeToElement(Array.Empty<object>()),
            "graph train_steps"
        );
        foreach (string name in new[] { "selftest", "update_evidence", "source_state_configuration_sha256" })
        {
            SnapshotJson.RequireEqual(
                report.Provenance.GetProperty(name),
                JsonSerializer.SerializeToElement<object?>(null),
                name
            );
        }
    }
}
