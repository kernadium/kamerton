using System;
using System.Collections.ObjectModel;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.RunnerSupport.Publication;

namespace Kamerton.RunnerSupport.Capability;

/// <summary>The request check, producer identity and command line of both engines' capability queries.</summary>
internal static class CapabilityQueryMechanics
{
    internal static void ValidateRequest(EngineRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Configuration.EnumerateObject().MoveNext())
        {
            throw new ArgumentException("capabilities configuration must be empty.");
        }

        if (request.Inputs.Count != 0)
        {
            throw new ArgumentException("capabilities inputs must be empty.");
        }

        if (request.ExpectedOutputs.Count != 1)
        {
            throw new ArgumentException("capabilities must declare exactly one capability_evidence output.");
        }

        OutputDeclaration output = request.ExpectedOutputs[0];
        RequireEqual(output.Name, CapabilityReportBinding.EvidenceOutputName, "output name");
        RequireEqual(output.ContractId, ProtocolConstants.ContractId, "output contract_id");
        RequireEqual(output.MediaType, CapabilityReportBinding.EvidenceMediaType, "output media_type");
    }

    /// <summary>The SHA-256 of the engine assembly's own bytes, which identifies the evidence producer.</summary>
    internal static string ComputeProducerIdentity(Assembly engineAssembly)
    {
        ArgumentNullException.ThrowIfNull(engineAssembly);
        string assemblyPath = engineAssembly.Location;
        if (string.IsNullOrWhiteSpace(assemblyPath))
        {
            throw new IOException("Capability evidence producer assembly has no retrievable byte identity.");
        }

        using FileStream stream = new(
            assemblyPath,
            new FileStreamOptions
            {
                Access = FileAccess.Read,
                Mode = FileMode.Open,
                Options = FileOptions.SequentialScan,
                Share = FileShare.Read,
            }
        );
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    /// <summary>The producer command line with the request and report paths relative to the request's folder.</summary>
    internal static ReadOnlyCollection<string> CanonicalProducerArgv(
        string producerName,
        string verb,
        string requestFilePath,
        string reportFilePath
    )
    {
        string requestPath = Path.GetFullPath(requestFilePath);
        string requestDirectory = Path.GetDirectoryName(requestPath)
            ?? throw new IOException("Capability request path has no parent directory.");
        string reportPath = Path.GetFullPath(reportFilePath);
        return Array.AsReadOnly([
            producerName,
            verb,
            "--request",
            Path.GetRelativePath(requestDirectory, requestPath),
            "--report",
            Path.GetRelativePath(requestDirectory, reportPath),
        ]);
    }

    /// <summary>Stages capability evidence bytes, runs engine-owned verification, and commits the report.</summary>
    internal static int StageEvidenceAndCommit(
        IArtifactPublicationTransaction transaction,
        byte[] evidenceBytes,
        Func<ArtifactReference, CapabilitiesResult> composeAndVerifyResult,
        Func<ArtifactReference, CapabilitiesResult, EngineReport> createReport
    )
    {
        ArgumentNullException.ThrowIfNull(transaction);
        ArgumentNullException.ThrowIfNull(evidenceBytes);
        ArgumentNullException.ThrowIfNull(composeAndVerifyResult);
        ArgumentNullException.ThrowIfNull(createReport);
        using MemoryStream evidenceSource = new(evidenceBytes, writable: false);
        ArtifactReference evidence = transaction.StageOutput(
            CapabilityReportBinding.EvidenceOutputName,
            evidenceSource,
            checked((ulong)evidenceBytes.LongLength)
        );
        CapabilitiesResult result = composeAndVerifyResult(evidence);
        transaction.Commit(createReport(evidence, result));
        return ProtocolConstants.SuccessExitCode;
    }

    /// <summary>Constructs the canonical successful capability report envelope.</summary>
    internal static EngineReport CreateSuccessReport(
        EngineRequest request,
        string requestSha256,
        ExecutionConfiguration effectiveExecution,
        ArtifactReference evidence,
        CapabilitiesResult result,
        JsonElement provenance
    )
    {
        ArgumentNullException.ThrowIfNull(request);
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            requestSha256,
            request.Verb,
            ProtocolConstants.SuccessStatus,
            ProtocolConstants.SuccessExitCode,
            request.RequestedExecution,
            effectiveExecution,
            request.Inputs,
            [evidence],
            null,
            null,
            result,
            provenance
        );
    }

    private static void RequireEqual(string actual, string expected, string label)
    {
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
        {
            throw new ArgumentException($"{label} is unsupported.");
        }
    }
}
