using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.SnapshotArtifacts.EngineState;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Runner.Initialization;

/// <summary>
/// Runs dotnet_optimized ordinary initialization from an authenticated seed and publishes one complete result.
/// </summary>
internal static class InitializationOperation
{
    internal static int Execute(OptimizedRunnerDispatchRequest dispatch)
    {
        try
        {
            EngineRequest request = dispatch.Request;
            InitializationRequestContract.Validate(request);
            byte[] input = ArtifactPath.ReadAuthenticatedMetadata(dispatch.Invocation.RequestPath, request.Inputs[0]);
            InitializationAuthority authority = InitializationAuthority.Admit(
                request.Configuration,
                input,
                request.Inputs[0]
            );
            StrictNormalMathProviderAdmission provider = StrictNormalMathProviderAdmission.AssessExecutionEnvironment();
            if (!provider.PredicateValue)
            {
                OptimizedAdmittedRequestExecution.PublishReport(
                    dispatch.PublicationPlan,
                    Report(
                        dispatch,
                        ProtocolConstants.CapabilityRefusedStatus,
                        ProtocolConstants.CapabilityRefusedExitCode,
                        [],
                        refusal: provider.Refusal
                    )
                );
                return ProtocolConstants.CapabilityRefusedExitCode;
            }

            using ArtifactPublicationTransaction transaction = new(
                dispatch.PublicationPlan,
                new FileSystemStagedArtifactStore()
            );
            IReadOnlyList<ArtifactReference> outputs = InitializationArtifacts.Prepare(
                authority,
                provider.AdmitProvider(),
                transaction
            );
            transaction.Commit(
                Report(dispatch, ProtocolConstants.SuccessStatus, ProtocolConstants.SuccessExitCode, outputs)
            );
            return ProtocolConstants.SuccessExitCode;
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or NonFiniteException
                        or OptimizerException
                        or IOException
                        or InvalidDataException
                        or JsonException
                        or UnauthorizedAccessException
                        or InvalidOperationException
            )
        {
            (string status, int code, string reason) = InitializationRequestContract.ClassifyFailure(
                invalidRequest: error is ArgumentException,
                nonFinite: error is NonFiniteException,
                executionFailed: error is OptimizerException or EngineStateException or InvalidOperationException
            );
            if (error is MaterializationCapacityException)
            {
                (status, code, reason) = (
                    ProtocolConstants.FailedStatus,
                    ProtocolConstants.FailedExitCode,
                    "allocation_failed"
                );
            }
            OptimizedAdmittedRequestExecution.PublishReport(
                dispatch.PublicationPlan,
                Report(dispatch, status, code, [], new ProtocolError(reason, error.Message))
            );
            return code;
        }
    }

    private static EngineReport Report(
        OptimizedRunnerDispatchRequest dispatch,
        string status,
        int code,
        IReadOnlyList<ArtifactReference> outputs,
        ProtocolError? error = null,
        CapabilityRefusal? refusal = null
    )
    {
        EngineRequest request = dispatch.Request;
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            dispatch.RequestSha256,
            request.Verb,
            status,
            code,
            request.RequestedExecution,
            dispatch.Execution,
            request.Inputs,
            outputs,
            refusal,
            error,
            null,
            OptimizedTrainingReport.Provenance()
        );
    }
}
