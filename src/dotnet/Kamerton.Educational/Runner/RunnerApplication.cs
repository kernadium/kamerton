using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Operation;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Capability;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.RunnerSupport.Session;

namespace Kamerton.Educational.Runner;

/// <summary>Engine-internal protocol host reached only by the executable bootstrap.</summary>
internal static class RunnerApplication
{
    internal const int MaximumRequestByteCount = RunnerRequestMechanics.MaximumRequestByteCount;

    internal static int Run(string[] arguments)
    {
        if (OrdinarySessionInvocation.IsRequested(arguments))
        {
            return SessionApplication.Run(arguments);
        }
        RunnerInvocation invocation;
        EngineRequest? request = null;
        string? requestSha256 = null;
        ArtifactPublicationPlan? publicationPlan = null;
        ValidatedExecutionConfiguration execution;
        try
        {
            invocation = RunnerInvocation.Parse(arguments, OperationRouteRegistry.Verbs);
            byte[] requestBytes = RunnerRequestMechanics.ReadRequest(Path.GetFullPath(invocation.RequestPath));
            requestSha256 = ProtocolJson.CanonicalSha256(requestBytes);
            EngineRequest parsedRequest = RegisteredRunnerOperations.ParseRequest(
                new RunnerParseRequestInput(requestBytes)
            );
            request = parsedRequest;
            RunnerRequestMechanics.ValidateEnvelope(invocation.Verb, request);
            publicationPlan = ArtifactPath.ResolveOutputPlan(invocation.RequestPath, invocation.ReportPath, request);
            execution = ValidateOperation(request);
            ArtifactPath.AuthenticateInputs(invocation.RequestPath, request);
        }
        catch (ArgumentException error)
        {
            return TryWriteUsageReport(publicationPlan, request, requestSha256, error)
                ? ProtocolConstants.UsageOrConfigurationErrorExitCode
                : ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (JsonException)
        {
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (IOException)
        {
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (UnauthorizedAccessException)
        {
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }

        return AdmittedRequestExecution.Execute(invocation, request, requestSha256, publicationPlan, execution);
    }

    private static EngineReport CreateError(
        EngineRequest request,
        string requestSha256,
        ArgumentException error,
        ValidatedExecutionConfiguration execution
    )
    {
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            requestSha256,
            request.Verb,
            ProtocolConstants.UsageOrConfigurationErrorStatus,
            ProtocolConstants.UsageOrConfigurationErrorExitCode,
            request.RequestedExecution,
            ExecutionConfigurationMapper.ToProtocol(execution),
            [],
            [],
            null,
            new ProtocolError(
                error is TrainingRecipeDtypeException
                    ? ProtocolConstants.Fp16NotInTrainingRecipeReasonCode
                    : "invalid_request_or_configuration",
                error.Message
            ),
            null,
            GraphOperationReport.Provenance()
        );
    }

    internal static ValidatedExecutionConfiguration ValidateOperation(
        EngineRequest request,
        TrainAdmissionMode trainMode = TrainAdmissionMode.OneShot
    )
    {
        if (request.AllowSubstitution)
        {
            throw new ArgumentException("allow_substitution must be false for ordinary execution.");
        }

        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(
            request.RequestedExecution
        );
        RunnerRequestMechanics.ValidateUniqueInputNames(request.Inputs);
        // PROTOCOL train/reset precedence: closed roles/configuration precede artifact-byte authentication.
        switch (request.Verb)
        {
            case "apply-optimizer":
                _ = ApplyOptimizerRequestContract.Admit(request);
                break;
            case "train-step":
                _ = TrainStepRequestContract.Admit(request);
                break;
            case "train":
                _ = TrainRequestContract.Admit(request, trainMode);
                break;
            case "reset-neurons":
                _ = ResetRequestContract.Admit(request);
                break;
        }
        if (string.Equals(request.Verb, "capabilities", StringComparison.Ordinal))
        {
            CapabilityQueryMechanics.ValidateRequest(request);
            return execution;
        }

        if (string.Equals(request.Verb, "selftest", StringComparison.Ordinal))
        {
            ValidateSelftestRequest(request);
        }

        if (string.Equals(request.Verb, "init", StringComparison.Ordinal))
        {
            InitializationRequestContract.Validate(request);
        }

        return execution;
    }

    private static void ValidateSelftestRequest(EngineRequest request)
    {
        RunnerRequestMechanics.ValidateEmptyConfiguration(request, "selftest");
        if (request.Inputs.Count != 0 || request.ExpectedOutputs.Count != 0)
        {
            throw new ArgumentException("selftest inputs and expected_outputs must be empty.");
        }
    }

    private static bool TryWriteUsageReport(
        ArtifactPublicationPlan? publicationPlan,
        EngineRequest? request,
        string? requestSha256,
        ArgumentException error
    )
    {
        if (publicationPlan is null || request is null || requestSha256 is null)
        {
            return true;
        }

        try
        {
            ExecutionConfigurationResolution resolution = ExecutionConfigurationMapper.Resolve(
                request.RequestedExecution
            );
            if (resolution.EvaluatedExecution is not ValidatedExecutionConfiguration execution)
            {
                // No registered configuration row was evaluated, so no complete resolved
                // identity exists. Exit 2 without evidence instead of copying requested bytes.
                return true;
            }

            AdmittedRequestExecution.PublishReport(
                publicationPlan,
                CreateError(request, requestSha256, error, execution)
            );
            return true;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }
}
