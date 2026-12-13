using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner.ApplyOptimizer;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Initialization;
using Kamerton.Optimized.Runner.Reset;
using Kamerton.Optimized.Runner.Train;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Runner.TrainStep;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Capability;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.RunnerSupport.Session;

namespace Kamerton.Optimized.Runner;

/// <summary>dotnet_optimized-internal protocol host reached only by its executable bootstrap.</summary>
internal static class RunnerApplication
{
    internal const int MaximumRequestByteCount = RunnerRequestMechanics.MaximumRequestByteCount;

    internal static int Run(string[] arguments, Func<MaterializationLimit?>? queryLimit = null)
    {
        if (OrdinarySessionInvocation.IsRequested(arguments))
        {
            return OptimizedSessionApplication.Run(arguments, queryLimit);
        }
        RunnerInvocation invocation;
        EngineRequest? request = null;
        string? requestSha256 = null;
        ArtifactPublicationPlan? publicationPlan = null;
        ExecutionConfiguration execution;
        try
        {
            invocation = RunnerInvocation.Parse(arguments, OptimizedOperationRoutes.Verbs);
            byte[] requestBytes = RunnerRequestMechanics.ReadRequest(Path.GetFullPath(invocation.RequestPath));
            requestSha256 = ProtocolJson.CanonicalSha256(requestBytes);
            request = OptimizedRegisteredRunnerOperations.ParseRequest(new RunnerParseRequestInput(requestBytes));
            RunnerRequestMechanics.ValidateEnvelope(invocation.Verb, request);
            publicationPlan = ArtifactPath.ResolveOutputPlan(invocation.RequestPath, invocation.ReportPath, request);
            execution = ValidateOperation(request, queryLimit);
            ValidateForwardSequenceInputs(invocation, request, queryLimit);
            ArtifactPath.AuthenticateInputs(invocation.RequestPath, request);
        }
        catch (ArgumentException error)
        {
            return TryWriteErrorReport(publicationPlan, request, requestSha256, error)
                ? ProtocolConstants.UsageOrConfigurationErrorExitCode
                : ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (MaterializationCapacityException error)
        {
            return TryWriteErrorReport(publicationPlan, request, requestSha256, error)
                ? ProtocolConstants.FailedExitCode
                : ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (OptimizerException error)
        {
            return TryWriteErrorReport(publicationPlan, request, requestSha256, error)
                ? ProtocolConstants.FailedExitCode
                : ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (JsonException)
        {
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (IOException error)
        {
            _ = TryWriteErrorReport(publicationPlan, request, requestSha256, error);
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }
        catch (UnauthorizedAccessException error)
        {
            _ = TryWriteErrorReport(publicationPlan, request, requestSha256, error);
            return ProtocolConstants.IoOrFormatErrorExitCode;
        }

        return OptimizedRegisteredRunnerOperations.Dispatch(
            new OptimizedRunnerDispatchRequest(invocation, request, requestSha256, publicationPlan, execution)
        );
    }

    internal static ExecutionConfiguration ValidateOperation(
        EngineRequest request,
        Func<MaterializationLimit?>? queryLimit,
        TrainAdmissionMode trainAdmissionMode = TrainAdmissionMode.OneShot
    )
    {
        if (request.AllowSubstitution)
        {
            throw new ArgumentException("allow_substitution must be false for ordinary execution.");
        }

        ExecutionConfiguration execution = OptimizedExecutionConfigurationMapper.FromProtocol(
            request.RequestedExecution
        );
        RunnerRequestMechanics.ValidateUniqueInputNames(request.Inputs);
        ValidateStateRoleGrammar(request, queryLimit, trainAdmissionMode);
        if (request.Verb == "init")
        {
            InitializationRequestContract.Validate(request);
        }

        if (string.Equals(request.Verb, "capabilities", StringComparison.Ordinal))
        {
            CapabilityQueryMechanics.ValidateRequest(request);
        }
        else if (string.Equals(request.Verb, "selftest", StringComparison.Ordinal))
        {
            RunnerRequestMechanics.ValidateEmptyConfiguration(request, "selftest");
            if (request.Inputs.Count != 0 || request.ExpectedOutputs.Count != 0)
            {
                throw new ArgumentException("selftest inputs and expected_outputs must be empty.");
            }
        }

        return execution;
    }

    internal static void ValidateForwardSequenceInputs(
        RunnerInvocation invocation,
        EngineRequest request,
        Func<MaterializationLimit?>? queryLimit,
        bool persistentSession = false
    )
    {
        if (request.Verb == "forward" && ForwardSequenceContract.IsSequence(request))
        {
            ConfigurationRecord configuration = OptimizedForwardRequest.Admit(request);
            int distinctInputs = ForwardSequenceContract.OrderedInputs(request).Count;
            _ = persistentSession
                ? ForwardSequenceContract.SessionWorkLimit(request, invocation.RequestPath, distinctInputs)
                : ForwardSequenceContract.ForwardCount(request, invocation.RequestPath, distinctInputs);
            MaterializationAdmission.RequireForwardInputBytes(
                invocation.RequestPath,
                configuration,
                request.Inputs,
                queryLimit
            );
        }
    }

    private static void ValidateStateRoleGrammar(
        EngineRequest request,
        Func<MaterializationLimit?>? queryLimit,
        TrainAdmissionMode trainAdmissionMode
    )
    {
        // PROTOCOL train/reset precedence: closed roles/configuration precede artifact-byte authentication.
        switch (request.Verb)
        {
            case "apply-optimizer":
                _ = OptimizedApplyOptimizerRequest.Admit(request, queryLimit);
                break;
            case "train-step":
                _ = OptimizedTrainStepRequest.Admit(request, queryLimit);
                break;
            case "train":
                _ = OptimizedTrainRequest.Admit(request, queryLimit, trainAdmissionMode);
                break;
            case "reset-neurons":
                _ = OptimizedResetRequest.Admit(request);
                break;
        }
    }

    private static bool TryWriteErrorReport(
        ArtifactPublicationPlan? publicationPlan,
        EngineRequest? request,
        string? requestSha256,
        Exception error
    )
    {
        if (publicationPlan is null || request is null || requestSha256 is null)
        {
            return true;
        }

        try
        {
            if (
                !OptimizedExecutionConfigurationMapper.TryResolve(
                    request.RequestedExecution,
                    out ExecutionConfiguration? execution
                )
            )
            {
                return true;
            }

            OptimizedRegisteredRunnerOperations.PublishArtifacts(
                new RunnerPublishArtifactsRequest(
                    publicationPlan,
                    CreateError(request, requestSha256, error, execution!)
                )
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

    private static EngineReport CreateError(
        EngineRequest request,
        string requestSha256,
        Exception error,
        ExecutionConfiguration execution
    )
    {
        bool failed = error is MaterializationCapacityException or OptimizerException;
        bool io = error is IOException or UnauthorizedAccessException;
        int code =
            failed ? ProtocolConstants.FailedExitCode
            : io ? ProtocolConstants.IoOrFormatErrorExitCode
            : ProtocolConstants.UsageOrConfigurationErrorExitCode;
        string reason = error switch
        {
            TrainingRecipeDtypeException => ProtocolConstants.Fp16NotInTrainingRecipeReasonCode,
            MaterializationCapacityException => "allocation_failed",
            OptimizerException when error.GetBaseException() is OutOfMemoryException => "allocation_failed",
            OptimizerException => "optimizer_failure",
            IOException or UnauthorizedAccessException => "invalid_artifact",
            _ => "invalid_request_or_configuration",
        };
        string message = error.InnerException is null
            ? error.Message
            : error.Message + " Cause: " + error.GetBaseException().Message;
        return new EngineReport(
            ProtocolConstants.ContractId,
            request.RequestId,
            requestSha256,
            request.Verb,
            failed ? ProtocolConstants.FailedStatus
                : io ? ProtocolConstants.IoOrFormatErrorStatus
                : ProtocolConstants.UsageOrConfigurationErrorStatus,
            code,
            request.RequestedExecution,
            execution,
            [],
            [],
            null,
            new ProtocolError(reason, message),
            null,
            OptimizedTrainingReport.Provenance()
        );
    }
}
