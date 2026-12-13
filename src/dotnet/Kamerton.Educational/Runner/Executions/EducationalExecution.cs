using System;
using System.Text.Json;
using System.Threading;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;

namespace Kamerton.Educational.Runner.Executions;

/// <summary>Native execution over the existing educational graph and runner-owned training state.</summary>
/// <remarks>Calls on one instance are serialized. This API does not activate process protocol verbs.</remarks>
public sealed partial class EducationalExecution
{
    private readonly Lock operationLock = new();
    private readonly object cacheOwner = new();
    private ParameterRegistry? graphParameters;
    private readonly ValidatedExecutionConfiguration execution;
    private readonly EducationalTrainingState? training;
    private readonly OptimizerCohortLayout? cohortLayout;
    private InitializationRecord? GraphInitializationRecord { get; set; }
    private ComputeParameterRegistry computeParameters;
    private EducationalExecutionForwardResult? latestForward;

    internal EducationalExecution(
        AdmittedConfiguration configuration,
        ParameterRegistry parameters,
        ValidatedExecutionConfiguration execution,
        InitializationRecord? initializationRecord,
        OptimizerState? initialOptimizerState,
        NeuronResetGenerationLedger? initialLedger
    )
    {
        this.execution = execution;
        ModelConfiguration = configuration.ModelConfiguration;
        OptimizerConfiguration = configuration.OptimizerConfiguration;
        GraphInitializationRecord = OptimizerConfiguration is null ? initializationRecord : null;
        graphParameters = OptimizerConfiguration is null ? parameters : null;
        ExecutionConfiguration = ExecutionConfigurationMapper.ToProtocol(execution);
        computeParameters = ComputeParameterRegistry.Create(
            ModelConfiguration,
            parameters,
            execution,
            new Model(ModelConfiguration, execution.Profile)
        );
        if (OptimizerConfiguration is not null)
        {
            ArgumentNullException.ThrowIfNull(initializationRecord);
            ArgumentNullException.ThrowIfNull(initialOptimizerState);
            ArgumentNullException.ThrowIfNull(initialLedger);
            ParameterShapePlan plan = ParameterShapePlan.Create(ModelConfiguration);
            cohortLayout = OptimizerCohortLayout.Create(plan);
            training = new EducationalTrainingState(
                configuration,
                parameters,
                initialOptimizerState,
                initialLedger,
                initializationRecord
            );
        }
    }

    /// <summary>Gets the immutable validated model configuration.</summary>
    public ModelConfiguration ModelConfiguration { get; }

    /// <summary>Gets the exact admitted FP32 or BF16 scalar execution route.</summary>
    public ExecutionConfiguration ExecutionConfiguration { get; }

    /// <summary>Gets the optimizer configuration, or null for graph-only execution.</summary>
    public OptimizerConfiguration? OptimizerConfiguration { get; }

    /// <summary>
    /// Gets authenticated ordinary initialization lineage, or null for caller-parameter graph evaluation.
    /// </summary>
    public InitializationRecord? InitializationRecord =>
        training?.Snapshot.InitializationRecord ?? GraphInitializationRecord;

    /// <summary>Gets immutable primary tensors without copying their values or exposing optimizer state.</summary>
    public EducationalExecutionSnapshot Snapshot
    {
        get
        {
            lock (operationLock)
            {
                EducationalTrainingSnapshot? current = training?.Snapshot;
                return new EducationalExecutionSnapshot(
                    current?.Parameters ?? graphParameters!,
                    current?.OptimizerState.CohortAges.UpdateCount,
                    current?.SourceConfigurationSha256
                );
            }
        }
    }

    /// <summary>
    /// Runs prediction only, without retained backward records or changes to existing backward authority.
    /// </summary>
    /// <param name="workload">Explicit batch size and null loss identity.</param>
    /// <param name="input">FP32 input converted by the existing selected graph route.</param>
    /// <param name="batchIdentity">Nonempty identity admitted identically to ordinary forward.</param>
    /// <returns>The original compute-dtype output tensor, with no attached backward cache.</returns>
    public TensorView Predict(WorkloadConfiguration workload, TensorView input, string batchIdentity)
    {
        return Predict(workload, input, batchIdentity, null);
    }

    internal TensorView Predict(
        WorkloadConfiguration workload,
        TensorView input,
        string batchIdentity,
        Func<Model, TensorView, ForwardPass, TensorView>? evaluate
    )
    {
        RequireForwardTarget(workload, null);
        lock (operationLock)
        {
            return GraphForward.Predict(
                ModelConfiguration,
                workload,
                computeParameters,
                input,
                batchIdentity,
                execution,
                evaluate
            );
        }
    }

    /// <summary>Runs one graph evaluation with independently optional loss and activation-cache retention.</summary>
    /// <remarks>
    /// A null-loss cache cannot be used by backward, which requires an exactly matching loss-configured workload.
    /// </remarks>
    /// <param name="workload">Explicit batch size; loss identity is nonnull exactly when target is supplied.</param>
    /// <param name="input">FP32 input; the existing graph converts to BF16 when that route is selected.</param>
    /// <param name="batchIdentity">Nonempty identity retained for exactly the matching backward.</param>
    /// <param name="target">
    /// Optional FP32 MSE target or uint32 class indices; requests a scalar loss when present.
    /// </param>
    /// <param name="retainActivationCache">
    /// Whether to retain graph intermediates and replace the latest cache on success.
    /// </param>
    public EducationalExecutionForwardResult Forward(
        WorkloadConfiguration workload,
        TensorView input,
        string batchIdentity,
        TensorView? target = null,
        bool retainActivationCache = false
    )
    {
        RequireForwardTarget(workload, target);
        lock (operationLock)
        {
            if (target is not null)
            {
                Loss.RequireTarget(ModelConfiguration, workload, target);
            }

            JsonElement? inputIdentity =
                retainActivationCache && training is not null
                    ? OptimizerPhaseIdentity.CaptureSource("input", input)
                    : null;
            GraphForwardResult? result = retainActivationCache
                ? GraphForward.Execute(ModelConfiguration, workload, computeParameters, input, batchIdentity, execution)
                : null;
            TensorView output = result?.Output
                ?? GraphForward.Predict(
                    ModelConfiguration,
                    workload,
                    computeParameters,
                    input,
                    batchIdentity,
                    execution
                );
            float? loss = target is null
                ? null
                : Loss.From(workload).Forward(output, target, execution).GetReadOnlyStorage<float>()[0];
            EducationalExecutionForwardResult forward = new(
                cacheOwner,
                output,
                result?.ActivationCache,
                loss,
                inputIdentity
            );
            if (retainActivationCache)
            {
                latestForward?.ActivationCache?.Invalidate();
                latestForward = forward;
            }
            return forward;
        }
    }

    /// <summary>Computes loss and gradients from this owner's latest one-use forward result.</summary>
    /// <remarks>
    /// After core target/cache admission, a numerical failure consumes the cache; rerun forward to retry.
    /// </remarks>
    /// <param name="workload">Nonnull loss identity and exactly the same workload used for forward.</param>
    /// <param name="forward">This instance's latest, unconsumed forward result.</param>
    /// <param name="target">FP32 MSE target or exact uint32 class indices.</param>
    /// <param name="batchIdentity">Exact identity supplied to forward.</param>
    public EducationalExecutionBackwardResult Backward(
        WorkloadConfiguration workload,
        EducationalExecutionForwardResult forward,
        TensorView target,
        string batchIdentity
    )
    {
        return BackwardWithDiagnostics(workload, forward, target, batchIdentity, GraphDiagnosticCapture.None);
    }

    internal EducationalExecutionBackwardResult BackwardWithDiagnostics(
        WorkloadConfiguration workload,
        EducationalExecutionForwardResult forward,
        TensorView target,
        string batchIdentity,
        GraphDiagnosticCapture capture
    )
    {
        ArgumentNullException.ThrowIfNull(forward);
        lock (operationLock)
        {
            if (
                !ReferenceEquals(forward.Owner, cacheOwner)
                || !ReferenceEquals(forward, latestForward)
                || forward.ActivationCache is null
            )
            {
                throw new OperatorException(
                    OperatorException.StaleOrMissingCache,
                    "Backward requires this execution instance's latest forward result."
                );
            }

            ParameterRegistry parameters = training?.Snapshot.Parameters ?? graphParameters!;
            OptimizerPhaseIdentity? phase = training?.CreatePhase(
                workload,
                forward.InputIdentity
                    ?? throw new InvalidOperationException("Training backward requires the original input identity."),
                target
            );
            GraphBackwardResult result = GraphBackward.Execute(
                ModelConfiguration,
                workload,
                parameters,
                computeParameters,
                forward.ActivationCache,
                target,
                batchIdentity,
                execution,
                capture
            );
            return new EducationalExecutionBackwardResult(result, parameters, phase, forward);
        }
    }

    private static void RequireForwardTarget(WorkloadConfiguration workload, TensorView? target)
    {
        ArgumentNullException.ThrowIfNull(workload);
        if ((workload.LossIdentity is null) != (target is null))
        {
            throw new ArgumentException(
                "Forward target is required exactly when the workload requests a loss.",
                nameof(target)
            );
        }
    }
}
