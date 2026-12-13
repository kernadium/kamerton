using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Graph;
using Kamerton.RunnerSupport;
using Kamerton.TestSupport.Runner;

namespace Kamerton.Educational.Tests.Artifact.Publication;

/// <summary>Shared immutable builders and streams for artifact-publication tests.</summary>
internal static class ArtifactPublicationTestContext
{
    internal static ArtifactPublicationTransaction CreateFileSystemTransaction(ArtifactPublicationPlan plan)
    {
        return new ArtifactPublicationTransaction(plan, new FileSystemStagedArtifactStore());
    }

    internal static ArtifactPublicationPlan CreatePlan(string directory, params string[] outputNames)
    {
        ArtifactPublicationTarget[] targets = new ArtifactPublicationTarget[outputNames.Length];
        for (int outputIndex = 0; outputIndex < outputNames.Length; outputIndex++)
        {
            string outputName = outputNames[outputIndex];
            OutputDeclaration declaration = new(
                outputName,
                $"kamerton:test_{outputName}:1.0",
                "application/octet-stream",
                $"outputs/{outputName}.bin"
            );
            targets[outputIndex] = new ArtifactPublicationTarget(
                declaration,
                Path.Combine(directory, $"{outputName}.bin")
            );
        }

        return new ArtifactPublicationPlan(directory, Path.Combine(directory, "report.json"), targets);
    }

    internal static (ArtifactReference First, ArtifactReference Second) StageTwoSingleByteOutputs(
        ArtifactPublicationTransaction transaction
    )
    {
        ArtifactReference first = transaction.StageOutput("first", new MemoryStream([1], writable: false), 1);
        ArtifactReference second = transaction.StageOutput("second", new MemoryStream([2], writable: false), 1);
        return (first, second);
    }

    internal static EngineReport CreateReport(IReadOnlyList<ArtifactReference> outputs)
    {
        return CreateReport(outputs, ProtocolConstants.SuccessStatus, ProtocolConstants.SuccessExitCode);
    }

    internal static EngineReport CreateReport(IReadOnlyList<ArtifactReference> outputs, string status, int exitCode)
    {
        ExecutionConfiguration execution = new(
            "dotnet_educational",
            "cpu_scalar",
            EducationalExecutionCatalog.ProviderId,
            EducationalExecutionCatalog.Fp32DiagnosticConfigurationId,
            "cpu",
            "host_cpu",
            "fp32",
            "fp32",
            "fp32",
            "fp32",
            "forbid"
        );
        JsonElement provenance = GraphOperationReport.Provenance();
        CapabilityRefusal? refusal = string.Equals(
            status,
            ProtocolConstants.CapabilityRefusedStatus,
            StringComparison.Ordinal
        )
            ? new CapabilityRefusal(
                CapabilityRegistry.DotNetEducationalStrictScalarSemantics.UnsupportedReasonCode,
                "The test capability predicate evaluated false.",
                CapabilityRegistry.DotNetEducationalStrictScalarSemantics.PredicateId,
                false
            )
            : null;
        ProtocolError? error = status
            is ProtocolConstants.FailedStatus
                or ProtocolConstants.UsageOrConfigurationErrorStatus
                or ProtocolConstants.NonFiniteStatus
                or ProtocolConstants.IoOrFormatErrorStatus
            ? new ProtocolError("test_error", "The test operation failed.")
            : null;
        return new EngineReport(
            ProtocolConstants.ContractId,
            "request-1",
            new string('0', 64),
            "selftest",
            status,
            exitCode,
            execution,
            execution,
            [],
            outputs,
            refusal,
            error,
            null,
            provenance
        );
    }

    internal static string CreateTestDirectory()
    {
        return TestDirectories.Create("kamerton-artifact-transaction");
    }
}
