using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Capability;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Executes and publishes dotnet_optimized's capability assessment transaction.</summary>
internal static class OptimizedCapabilityQueryOperation
{
    internal static IReadOnlyList<ExecutionConfiguration> SelftestRoutes { get; } =
        Array.AsReadOnly<ExecutionConfiguration>([
            ExecutionConfigurations.Float32Route,
            ExecutionConfigurations.BFloat16Route,
        ]);

    internal static int Execute(OptimizedRunnerDispatchRequest dispatchRequest)
    {
        ArgumentNullException.ThrowIfNull(dispatchRequest);
        DeclaredSelftestRoster roster = DeclaredSelftestRoster.ReadEmbedded(
            typeof(OptimizedCapabilityQueryOperation).Assembly,
            SelftestRoutes
        );
        return ExecutePrepared(dispatchRequest, roster);
    }

    internal static int ExecutePrepared(
        OptimizedRunnerDispatchRequest dispatchRequest,
        DeclaredSelftestRoster roster,
        Func<ExecutionConfiguration, bool>? observeResident = null
    )
    {
        ArgumentNullException.ThrowIfNull(dispatchRequest);
        ArgumentNullException.ThrowIfNull(roster);
        string producerIdentity = CapabilityQueryMechanics.ComputeProducerIdentity(
            typeof(OptimizedCapabilityQueryOperation).Assembly
        );
        OptimizedCapabilityAssessment assessment = OptimizedCapabilityAssessment.Evaluate(dispatchRequest.Execution);
        ResidentForwardProbeResult<IReadOnlyList<TrainingStateResidencyRow>> probe = ResidentForwardProbe.ObserveRoutes(
            roster.AdmittedRoutes,
            observeResident ?? OptimizedResidentForwardObservation.Observe,
            static error => error is KernelException { Code: KernelException.NonFinite }
        );
        if (probe.Failure is ResidentForwardProbeFailure failure)
        {
            OptimizedAdmittedRequestExecution.PublishReport(
                dispatchRequest.PublicationPlan,
                OptimizedTrainingReport.Create(dispatchRequest, failure.Status, failure.ExitCode, [], failure.Error)
            );
            return failure.ExitCode;
        }

        return PublishAssessment(dispatchRequest, roster, assessment, producerIdentity, probe.Value!);
    }

    private static int PublishAssessment(
        OptimizedRunnerDispatchRequest dispatchRequest,
        DeclaredSelftestRoster roster,
        OptimizedCapabilityAssessment assessment,
        string producerIdentity,
        IReadOnlyList<TrainingStateResidencyRow> residentForwardSequence
    )
    {
        byte[] evidenceBytes = OptimizedCapabilityEvidenceJson.Serialize(
            assessment,
            producerIdentity,
            residentForwardSequence
        );
        IReadOnlyList<string> producerArgv = CapabilityQueryMechanics.CanonicalProducerArgv(
            "kamerton-engine-dotnet_optimized",
            dispatchRequest.Invocation.Verb,
            dispatchRequest.Invocation.RequestPath,
            dispatchRequest.Invocation.ReportPath
        );
        using ArtifactPublicationTransaction transaction = new(
            dispatchRequest.PublicationPlan,
            new FileSystemStagedArtifactStore()
        );
        return CapabilityQueryMechanics.StageEvidenceAndCommit(
            transaction,
            evidenceBytes,
            evidence =>
            {
                CapabilitiesResult result = new OptimizedCapabilityResultComposer(
                    assessment,
                    evidence,
                    producerArgv,
                    producerIdentity
                ).Compose(
                    roster.Sha256,
                    [
                        .. roster.AdmittedRoutes.Select(route => new TrainingStateResidencyRow(
                            route,
                            TrainingStateResidencyRow.Implemented
                        )),
                    ],
                    residentForwardSequence
                );
                OptimizedCapabilityEvidenceVerifier.Verify(
                    evidenceBytes,
                    evidence,
                    result,
                    assessment,
                    producerArgv,
                    producerIdentity
                );
                return result;
            },
            (evidence, result) =>
                CapabilityQueryMechanics.CreateSuccessReport(
                    dispatchRequest.Request,
                    dispatchRequest.RequestSha256,
                    dispatchRequest.Execution,
                    evidence,
                    result,
                    OptimizedTrainingReport.Provenance()
                )
        );
    }
}
