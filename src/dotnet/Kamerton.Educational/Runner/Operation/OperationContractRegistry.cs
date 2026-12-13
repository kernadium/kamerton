using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Training;
using Kamerton.RandomNumberGeneration;
using Kamerton.RunnerSupport;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Operation;

/// <summary>Strong compound facade.operation key; bare operation lookup is intentionally absent.</summary>
internal sealed record OperationContractKey
{
    internal OperationContractKey(string facade, string operation)
    {
        Facade = RequireIdentifier(facade, nameof(facade));
        Operation = RequireIdentifier(operation, nameof(operation));
        Value = string.Concat(Facade, ".", Operation);
    }

    internal string Facade { get; }

    internal string Operation { get; }

    internal string Value { get; }

    public override string ToString()
    {
        return Value;
    }

    private static string RequireIdentifier(string value, string parameterName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(value, parameterName);
        foreach (char character in value)
        {
            if (character is not (>= 'a' and <= 'z') and not '_')
            {
                throw new ArgumentException(
                    "Operation contract identifiers require lowercase snake_case.",
                    parameterName
                );
            }
        }

        return value;
    }
}

/// <summary>Non-generic projection used for complete registry census and reflection checks.</summary>
internal interface IOperationContract
{
    IReadOnlyList<string> ErrorIds { get; }

    IReadOnlyList<Type> ErrorTypes { get; }

    OperationContractKey Key { get; }

    Type RequestType { get; }

    Type ResultType { get; }
}

/// <summary>Compile-time typed request/result binding to the exact implementation delegate.</summary>
internal sealed class OperationContract<TRequest, TResult> : IOperationContract
{
    private readonly ReadOnlyCollection<string> errorIds;
    private readonly ReadOnlyCollection<Type> errorTypes;
    private readonly Func<TRequest, TResult> operation;

    internal OperationContract(OperationContractKey key, Func<TRequest, TResult> operation, params Type[] errorTypes)
        : this(key, operation, [], errorTypes) { }

    internal OperationContract(
        OperationContractKey key,
        Func<TRequest, TResult> operation,
        IReadOnlyList<string> errorIds,
        params Type[] errorTypes
    )
    {
        Key = key ?? throw new ArgumentNullException(nameof(key));
        this.operation = operation ?? throw new ArgumentNullException(nameof(operation));
        ArgumentNullException.ThrowIfNull(errorIds);
        ArgumentNullException.ThrowIfNull(errorTypes);
        string[] capturedIds = new string[errorIds.Count];
        HashSet<string> seenIds = [with(StringComparer.Ordinal)];
        for (int index = 0; index < capturedIds.Length; index++)
        {
            string errorId = errorIds[index];
            if (string.IsNullOrWhiteSpace(errorId) || !seenIds.Add(errorId))
            {
                throw new ArgumentException(
                    "Operation error identities must be nonempty and unique.",
                    nameof(errorIds)
                );
            }

            capturedIds[index] = errorId;
        }

        Type[] captured = (Type[])errorTypes.Clone();
        HashSet<Type> seen = [];
        foreach (Type errorType in captured)
        {
            if (errorType is null || !typeof(Exception).IsAssignableFrom(errorType) || !seen.Add(errorType))
            {
                throw new ArgumentException(
                    "Operation error types must be unique exception types.",
                    nameof(errorTypes)
                );
            }
        }

        this.errorIds = Array.AsReadOnly(capturedIds);
        this.errorTypes = Array.AsReadOnly(captured);
    }

    public IReadOnlyList<string> ErrorIds => errorIds;

    public IReadOnlyList<Type> ErrorTypes => errorTypes;

    public OperationContractKey Key { get; }

    public Type RequestType => typeof(TRequest);

    public Type ResultType => typeof(TResult);

    internal TResult Invoke(TRequest request)
    {
        return operation(request);
    }
}

/// <summary>
/// Registry of the twelve typed operation contracts: the seven completed operations, and the five rows that bind an
/// existing strongly typed implementation.
/// </summary>
internal static class EducationalOperationContractRegistry
{
    private static readonly ReadOnlyDictionary<string, IOperationContract> Contracts = Build();

    internal static IReadOnlyCollection<IOperationContract> All => Contracts.Values;

    internal static IOperationContract Get(OperationContractKey key)
    {
        ArgumentNullException.ThrowIfNull(key);
        return Contracts.TryGetValue(key.Value, out IOperationContract? contract)
            ? contract
            : throw new KeyNotFoundException(
                $"Operation contract {key.Value} is not registered in dotnet_educational."
            );
    }

    internal static OperationContract<TRequest, TResult> Get<TRequest, TResult>(OperationContractKey key)
    {
        IOperationContract contract = Get(key);
        return contract is OperationContract<TRequest, TResult> typed
            ? typed
            : throw new InvalidOperationException(
                $"Operation contract {key.Value} was requested with the wrong CLR types."
            );
    }

    private static ReadOnlyDictionary<string, IOperationContract> Build()
    {
        IOperationContract[] declared = [.. EngineContracts(), .. DiagnosticContracts(), .. RunnerContracts()];

        Dictionary<string, IOperationContract> indexed = new(declared.Length, StringComparer.Ordinal);
        foreach (IOperationContract contract in declared)
        {
            if (!indexed.TryAdd(contract.Key.Value, contract))
            {
                throw new InvalidOperationException($"Duplicate compound operation contract {contract.Key.Value}.");
            }
        }

        return new ReadOnlyDictionary<string, IOperationContract>(indexed);
    }

    private static IOperationContract[] EngineContracts()
    {
        return
        [
            Contract<EngineInitializeRequest, ParameterRegistry>(
                "engine",
                "initialize",
                RegisteredEngineOperations.Initialize,
                typeof(ParameterRegistryException),
                typeof(RandomInputException),
                typeof(NormalSamplerWindowExhaustedException)
            ),
            Contract<ValidatedExecutionConfiguration, EducationalCapabilitySnapshot>(
                "engine",
                "query_capabilities",
                RegisteredEngineOperations.QueryCapabilities,
                typeof(ArgumentException)
            ),
            Contract<EducationalTrainingStateLoadRequest, EducationalTrainingSnapshot>(
                "engine",
                "load_state",
                RegisteredTrainingStateOperations.LoadState,
                typeof(EngineStateException),
                typeof(OptimizerException),
                typeof(TensorPackFormatException),
                typeof(TensorPackConfigurationException)
            ),
            Contract<EducationalTrainingStateDumpRequest, EducationalTrainingStateDumpResult>(
                "engine",
                "dump_state",
                RegisteredTrainingStateOperations.DumpState,
                typeof(EngineStateException),
                typeof(OptimizerException),
                typeof(TensorPackConfigurationException),
                typeof(IOException)
            ),
        ];
    }

    private static IOperationContract[] DiagnosticContracts()
    {
        return
        [
            Contract<DiagnosticInspectionRequest, DiagnosticInspection>(
                "diagnostics",
                "inspect",
                DiagnosticInspectionOperation.Inspect,
                typeof(DiagnosticException)
            ),
            Contract<DiagnosticResetPlanRequest, DiagnosticResetPlan>(
                "diagnostics",
                "propose_reset_plan",
                DiagnosticResetPlanOperation.ProposeResetPlan,
                typeof(DiagnosticException)
            ),
            ContractWithErrorIds<CompletedResetValidationRequest, CompletedResetValidation>(
                "diagnostics",
                "validate_completed_reset",
                CompletedResetValidationOperation.ValidateCompletedReset,
                CompletedResetValidationRuleContract.AllIds,
                typeof(DiagnosticException)
            ),
        ];
    }

    private static IOperationContract[] RunnerContracts()
    {
        return
        [
            Contract<RunnerParseRequestInput, EngineRequest>(
                "runner",
                "parse_request",
                RegisteredRunnerOperations.ParseRequest,
                typeof(JsonException),
                typeof(ArgumentException)
            ),
            Contract<RunnerDispatchRequest, int>(
                "runner",
                "dispatch",
                RegisteredRunnerOperations.Dispatch,
                typeof(ArgumentException),
                typeof(IOException),
                typeof(UnauthorizedAccessException)
            ),
            Contract<RunOrderedBatchRequest, OrderedBatchResult>(
                "runner",
                "run_ordered_batch",
                OrderedBatchOperations.RunOrderedBatch,
                typeof(OrderedBatchException)
            ),
            Contract<OrderedBatchCancellationRequest, OrderedBatchCancellationReceipt>(
                "runner",
                "cancel",
                OrderedBatchOperations.Cancel,
                typeof(OrderedBatchException)
            ),
            Contract<RunnerPublishArtifactsRequest, RunnerOperationCompletion>(
                "runner",
                "publish_artifacts",
                RegisteredRunnerOperations.PublishArtifacts,
                typeof(ArtifactWriteException),
                typeof(IOException),
                typeof(UnauthorizedAccessException)
            ),
        ];
    }

    private static OperationContract<TRequest, TResult> Contract<TRequest, TResult>(
        string facade,
        string operation,
        Func<TRequest, TResult> implementation,
        params Type[] errorTypes
    )
    {
        return new OperationContract<TRequest, TResult>(
            new OperationContractKey(facade, operation),
            implementation,
            errorTypes
        );
    }

    private static OperationContract<TRequest, TResult> ContractWithErrorIds<TRequest, TResult>(
        string facade,
        string operation,
        Func<TRequest, TResult> implementation,
        IReadOnlyList<string> errorIds,
        params Type[] errorTypes
    )
    {
        return new OperationContract<TRequest, TResult>(
            new OperationContractKey(facade, operation),
            implementation,
            errorIds,
            errorTypes
        );
    }
}
