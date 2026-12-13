using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Capability;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Runner.Capability;

/// <summary>Executes and publishes the complete capability assessment transaction.</summary>
internal static class CapabilityQueryOperation
{
    internal static IReadOnlyList<ExecutionConfiguration> SelftestRoutes { get; } =
        Array.AsReadOnly<ExecutionConfiguration>([
            EducationalExecution.Float32Route,
            EducationalExecution.BFloat16Route,
        ]);

    internal static int Execute(
        EngineRequest request,
        string requestSha256,
        ValidatedExecutionConfiguration execution,
        RunnerInvocation invocation,
        ArtifactPublicationPlan publicationPlan
    )
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(requestSha256);
        ArgumentNullException.ThrowIfNull(execution);
        ArgumentNullException.ThrowIfNull(invocation);
        ArgumentNullException.ThrowIfNull(publicationPlan);

        DeclaredSelftestRoster roster = DeclaredSelftestRoster.ReadEmbedded(
            typeof(CapabilityQueryOperation).Assembly,
            SelftestRoutes
        );
        return ExecutePrepared(request, requestSha256, execution, invocation, publicationPlan, roster);
    }

    internal static int ExecutePrepared(
        EngineRequest request,
        string requestSha256,
        ValidatedExecutionConfiguration execution,
        RunnerInvocation invocation,
        ArtifactPublicationPlan publicationPlan,
        DeclaredSelftestRoster roster,
        Func<ExecutionConfiguration, bool>? observeResident = null
    )
    {
        ArgumentNullException.ThrowIfNull(roster);
        string producerIdentity = CapabilityQueryMechanics.ComputeProducerIdentity(
            typeof(CapabilityQueryOperation).Assembly
        );
        CapabilityAssessment assessment = CapabilityAssessment.Evaluate(execution);
        ResidentForwardProbeResult<IReadOnlyList<TrainingStateResidencyRow>> probe = ResidentForwardProbe.ObserveRoutes(
            roster.AdmittedRoutes,
            observeResident ?? ResidentForwardObservation.Observe,
            static error => error is Kamerton.DataTypes.NonFiniteException
        );
        if (probe.Failure is ResidentForwardProbeFailure failure)
        {
            AdmittedRequestExecution.PublishReport(
                publicationPlan,
                GraphOperationReport.Create(
                    request,
                    requestSha256,
                    execution,
                    failure.Status,
                    failure.ExitCode,
                    [],
                    failure.Error
                )
            );
            return failure.ExitCode;
        }

        IReadOnlyList<TrainingStateResidencyRow> residentForwardSequence = probe.Value!;
        byte[] evidenceBytes = CapabilityEvidenceJson.Serialize(assessment, producerIdentity, residentForwardSequence);
        IReadOnlyList<string> producerArgv = CapabilityQueryMechanics.CanonicalProducerArgv(
            "kamerton-engine-dotnet_educational",
            invocation.Verb,
            invocation.RequestPath,
            invocation.ReportPath
        );
        using ArtifactPublicationTransaction transaction = new(publicationPlan, new FileSystemStagedArtifactStore());
        return CapabilityQueryMechanics.StageEvidenceAndCommit(
            transaction,
            evidenceBytes,
            evidence =>
            {
                CapabilitiesResult result = new CapabilityResultComposer(
                    assessment,
                    evidence,
                    producerArgv,
                    producerIdentity
                )
                    .Compose(
                        roster.Sha256,
                        [
                            .. roster.AdmittedRoutes.Select(route => new TrainingStateResidencyRow(
                                route,
                                TrainingStateResidencyRow.Implemented
                            )),
                        ]
                    )
                    .WithResidentForwardSequence(residentForwardSequence);
                CapabilityEvidenceVerifier.Verify(evidenceBytes, evidence, result, producerIdentity);
                return result;
            },
            (evidence, result) =>
                CapabilityQueryMechanics.CreateSuccessReport(
                    request,
                    requestSha256,
                    ExecutionConfigurationMapper.ToProtocol(execution),
                    evidence,
                    result,
                    GraphOperationReport.Provenance()
                )
        );
    }
}
