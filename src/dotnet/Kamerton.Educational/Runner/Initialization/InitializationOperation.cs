using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Strict;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Initialization;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Runner.Initialization;

/// <summary>Executes initialization from ordinary seed input without reading or emitting golden outputs.</summary>
internal static class InitializationOperation
{
    internal static int Execute(
        RunnerInvocation invocation,
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution
    )
    {
        try
        {
            InitializationRequestContract.Validate(request);
            byte[] input = ArtifactPath.ReadAuthenticatedMetadata(invocation.RequestPath, request.Inputs[0]);
            InitializationAuthority authority = InitializationAuthority.Admit(
                request.Configuration,
                input,
                request.Inputs[0]
            );
            StrictNormalMathProviderAdmission provider = StrictNormalMathProviderAdmission.AssessExecutionEnvironment();
            if (!provider.PredicateValue)
            {
                AdmittedRequestExecution.PublishReport(
                    plan,
                    CreateReport(
                        request,
                        requestSha256,
                        execution,
                        ProtocolConstants.CapabilityRefusedStatus,
                        ProtocolConstants.CapabilityRefusedExitCode,
                        [],
                        null,
                        provider.Refusal
                    )
                );
                return ProtocolConstants.CapabilityRefusedExitCode;
            }

            using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
            IReadOnlyList<ArtifactReference> outputs = InitializationArtifacts.Prepare(
                authority,
                provider,
                transaction
            );
            transaction.Commit(
                CreateReport(
                    request,
                    requestSha256,
                    execution,
                    ProtocolConstants.SuccessStatus,
                    ProtocolConstants.SuccessExitCode,
                    outputs
                )
            );
            return ProtocolConstants.SuccessExitCode;
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or NonFiniteException
                        or IOException
                        or InvalidDataException
                        or JsonException
                        or UnauthorizedAccessException
                        or OptimizerException
                        or ParameterRegistryException
            )
        {
            return PublishFailure(request, requestSha256, plan, execution, error);
        }
    }

    /// <summary>Classifies an admitted failure and publishes its report; the exit code follows the class.</summary>
    private static int PublishFailure(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        ValidatedExecutionConfiguration execution,
        Exception error
    )
    {
        (string status, int code, string reason) = InitializationRequestContract.ClassifyFailure(
            invalidRequest: error is ArgumentException,
            nonFinite: error is NonFiniteException,
            executionFailed: error is OptimizerException
        );
        AdmittedRequestExecution.PublishReport(
            plan,
            CreateReport(request, requestSha256, execution, status, code, [], new ProtocolError(reason, error.Message))
        );
        return code;
    }

    private static EngineReport CreateReport(
        EngineRequest request,
        string requestSha256,
        ValidatedExecutionConfiguration execution,
        string status,
        int exitCode,
        IReadOnlyList<ArtifactReference> outputs,
        ProtocolError? error = null,
        CapabilityRefusal? refusal = null
    )
    {
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            requestSha256,
            request.Verb,
            status,
            exitCode,
            request.RequestedExecution,
            ExecutionConfigurationMapper.ToProtocol(execution),
            request.Inputs,
            outputs,
            refusal,
            error,
            null,
            GraphOperationReport.Provenance()
        );
    }
}
