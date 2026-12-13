using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Training;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>Native-package adapter over the existing optimized graph and atomic training composition.</summary>
/// <remarks>Operations on one instance are serialized. No process protocol or checkpoint format is implied.</remarks>
public sealed partial class OptimizedExecution<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly Lock operationLock = new();
    private OptimizedGraphEngine<TStorage>? Graph { get; set; }
    private readonly OptimizedTrainingState<TStorage>? training;
    private readonly OptimizerCohortLayout? cohortLayout;
    internal OptimizedTrainingState<TStorage> TrainingOwner =>
        training ?? throw new InvalidOperationException("Graph-only execution has no training owner.");
    private InitializationRecord? GraphInitializationRecord { get; set; }

    internal OptimizedExecution(
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        InitializationRecord? initializationRecord,
        OptimizerState? initialOptimizerState,
        NeuronResetGenerationLedger? initialLedger,
        Func<MaterializationLimit?>? queryLimit = null
    )
    {
        ModelConfiguration = configuration.ModelConfiguration;
        ExecutionConfiguration = configuration.ExecutionConfiguration;
        OptimizerConfiguration = configuration.OptimizerConfiguration;
        GraphInitializationRecord = OptimizerConfiguration is null ? initializationRecord : null;
        if (configuration.OptimizerConfiguration is null)
        {
            Graph = new OptimizedGraphEngine<TStorage>(configuration, parameters);
            return;
        }

        ArgumentNullException.ThrowIfNull(initializationRecord);
        ArgumentNullException.ThrowIfNull(initialOptimizerState);
        ArgumentNullException.ThrowIfNull(initialLedger);
        Initialization.MaterializationAdmission.RequireTraining(configuration, queryLimit);
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        cohortLayout = OptimizerCohortLayout.Create(plan);
        training = new OptimizedTrainingState<TStorage>(
            configuration,
            parameters,
            initialOptimizerState,
            initialLedger,
            initializationRecord,
            queryLimit,
            Initialization.MaterializationAdmission.TrainingGemmWorkers(
                configuration.ModelConfiguration,
                configuration.WorkloadConfiguration
            )
        );
    }

    /// <summary>Gets the validated immutable graph configuration.</summary>
    public ModelConfiguration ModelConfiguration { get; }

    /// <summary>Gets the exact admitted route; no dtype or backend substitution is performed.</summary>
    public ExecutionConfiguration ExecutionConfiguration { get; }

    /// <summary>Gets the optimizer configuration, or null for graph-only execution.</summary>
    public OptimizerConfiguration? OptimizerConfiguration { get; }

    /// <summary>
    /// Gets authenticated ordinary initialization lineage, or null for caller-parameter graph evaluation.
    /// </summary>
    public InitializationRecord? InitializationRecord =>
        training?.Snapshot.InitializationRecord ?? GraphInitializationRecord;

    /// <summary>Gets an immutable view of the current primary generation, without tensor-value copies.</summary>
    public OptimizedExecutionSnapshot Snapshot
    {
        get
        {
            lock (operationLock)
            {
                OptimizedTrainingSnapshot<TStorage>? current = training?.Snapshot;
                return new OptimizedExecutionSnapshot(
                    current?.Parameters ?? CurrentEngine.Parameters,
                    current?.OptimizerState.CohortAges.UpdateCount,
                    current?.SourceConfigurationSha256
                );
            }
        }
    }

    /// <summary>Runs prediction without retained backward records or changes to existing backward authority.</summary>
    /// <param name="workload">Explicit batch size and null loss identity.</param>
    /// <param name="input">Immutable contiguous input in exactly TStorage, with configured batch/input shape.</param>
    /// <param name="batchIdentity">Nonempty identity admitted identically to ordinary forward.</param>
    /// <returns>The original typed output tensor without an attached graph cache or optimizer state.</returns>
    public FloatTensor<TStorage> Predict(WorkloadConfiguration workload, TensorViewBinding input, string batchIdentity)
    {
        RequireForwardTarget(workload, null);
        lock (operationLock)
        {
            return CurrentEngine.Predict(workload, input, batchIdentity);
        }
    }

    /// <summary>Atomically adopts a complete external primary generation for a graph-only owner.</summary>
    /// <param name="parameters">
    /// Canonical FP32 primary tensors, captured independently by existing registry admission.
    /// </param>
    /// <remarks>
    /// Training owners adopt only complete checkpoints; their own steps automatically prepare the current generation.
    /// </remarks>
    public void AdoptGraphWeights(IReadOnlyDictionary<string, FloatTensor<float>> parameters)
    {
        lock (operationLock)
        {
            if (training is not null)
            {
                throw new InvalidOperationException(
                    "Training weights require complete state adoption, not graph-only replacement."
                );
            }
            OptimizedExecution<TStorage> candidate = OptimizedExecution.CreateGraph<TStorage>(
                ModelConfiguration,
                ExecutionConfiguration,
                parameters
            );
            Graph!.InvalidateActivationCache();
            Graph = candidate.Graph;
            GraphInitializationRecord = null;
        }
    }

    /// <summary>Runs one graph evaluation with independently optional loss and activation-cache retention.</summary>
    /// <remarks>
    /// A null-loss cache cannot be used by backward, which requires an exactly matching loss-configured workload.
    /// </remarks>
    /// <param name="workload">Explicit batch size; loss identity is nonnull exactly when target is supplied.</param>
    /// <param name="input">Immutable contiguous input in exactly TStorage, with configured batch/input shape.</param>
    /// <param name="batchIdentity">Nonempty batch identity retained by the cache.</param>
    /// <param name="target">
    /// Optional compute-dtype MSE target or uint32 class indices; requests a scalar loss when present.
    /// </param>
    /// <param name="retainActivationCache">
    /// Whether to retain graph intermediates and replace the latest cache on success.
    /// </param>
    public OptimizedExecutionForwardResult<TStorage> Forward(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        string batchIdentity,
        TensorViewBinding? target = null,
        bool retainActivationCache = false
    )
    {
        lock (operationLock)
        {
            return RunForward(CurrentEngine, workload, input, batchIdentity, target, retainActivationCache);
        }
    }

    internal static OptimizedExecutionForwardResult<TStorage> RunForward(
        OptimizedGraphEngine<TStorage> engine,
        WorkloadConfiguration workload,
        TensorViewBinding input,
        string batchIdentity,
        TensorViewBinding? target,
        bool retainActivationCache
    )
    {
        RequireForwardTarget(workload, target);
        if (retainActivationCache)
        {
            return engine.Forward(
                workload,
                input,
                batchIdentity,
                result => new OptimizedExecutionForwardResult<TStorage>(
                    result.Output,
                    result.ActivationCache,
                    result.ActivationCache.Scope.ParameterGenerationId,
                    result.ActivationCache.Scope.BatchIdentity,
                    target is null ? null : engine.ForwardLoss(workload, result.Output, target, batchIdentity).Values[0]
                )
            );
        }

        FloatTensor<TStorage> output = engine.Predict(workload, input, batchIdentity);
        float? loss = target is null ? null : engine.ForwardLoss(workload, output, target, batchIdentity).Values[0];
        return new OptimizedExecutionForwardResult<TStorage>(
            output,
            null,
            engine.Parameters.ParameterGenerationId,
            BatchIdentity.Parse(batchIdentity),
            loss
        );
    }

    /// <summary>Computes loss and gradients, consuming the latest matching cache only on success.</summary>
    /// <param name="workload">Nonnull loss identity and exactly the same workload used for forward.</param>
    /// <param name="forward">This instance's current, unconsumed forward result.</param>
    /// <param name="target">Configured loss target: compute-dtype MSE values or uint32 class indices.</param>
    /// <param name="batchIdentity">Exact batch identity supplied to forward.</param>
    public OptimizedExecutionBackwardResult<TStorage> Backward(
        WorkloadConfiguration workload,
        OptimizedExecutionForwardResult<TStorage> forward,
        TensorViewBinding target,
        string batchIdentity
    )
    {
        ArgumentNullException.ThrowIfNull(forward);
        lock (operationLock)
        {
            OptimizedGraphEngine<TStorage> engine = CurrentEngine;
            OptimizedParameterRegistry parameters = engine.Parameters;
            OptimizedActivationCache<TStorage> cache = forward.ActivationCache
                ?? throw new KernelException(
                    KernelException.StaleOrMissingCache,
                    "Forward did not retain an activation cache."
                );
            return engine.Backward(
                workload,
                cache,
                target,
                batchIdentity,
                result => new OptimizedExecutionBackwardResult<TStorage>(result, parameters, cache)
            );
        }
    }

    /// <summary>Applies existing native backward gradients without repeating graph execution.</summary>
    /// <remarks>
    /// Only gradients from this owner's current primary registry are accepted, once per successful update.
    /// </remarks>
    /// <param name="backward">A successful native backward result from this instance's current parameters.</param>
    /// <param name="frozenUpdateCohortOrdinals">
    /// Existing sorted unique canonical decimal cohort ordinals; empty means all active.
    /// </param>
    /// <returns>The immutable jointly adopted parameter snapshot and diagnostic update count.</returns>
    public OptimizedExecutionSnapshot ApplyOptimizer(
        OptimizedExecutionBackwardResult<TStorage> backward,
        ReadOnlySpan<string> frozenUpdateCohortOrdinals = default
    )
    {
        ArgumentNullException.ThrowIfNull(backward);
        lock (operationLock)
        {
            OptimizedTrainingState<TStorage> owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            if (!ReferenceEquals(backward.SourceParameters, owner.Snapshot.Parameters))
            {
                throw new ArgumentException(
                    "Optimizer application requires this execution instance's current backward result.",
                    nameof(backward)
                );
            }

            FreezeSelection selection = FreezeSelection.Create(cohortLayout!, frozenUpdateCohortOrdinals);
            return owner.ApplyOptimizerSnapshot(backward.GradientRegistry, selection);
        }
    }

    /// <summary>
    /// Atomically resets selected neurons through the existing initialization and optimizer reset rules.
    /// </summary>
    /// <param name="selectedCoordinates">Nonempty, sorted unique (block, intermediate-neuron) coordinates.</param>
    /// <param name="actionIdentitySha256">
    /// Lowercase SHA-256 identity supplied by the caller that owns the reset action.
    /// </param>
    /// <param name="policyIdentitySha256">
    /// Optional lowercase SHA-256 identity of the caller-owned selection policy.
    /// </param>
    /// <returns>The immutable adopted primary snapshot; reset does not increment the optimizer update count.</returns>
    public OptimizedExecutionSnapshot ResetNeurons(
        IReadOnlyList<NeuronCoordinate> selectedCoordinates,
        string actionIdentitySha256,
        string? policyIdentitySha256 = null
    )
    {
        ArgumentNullException.ThrowIfNull(selectedCoordinates);
        ArgumentNullException.ThrowIfNull(actionIdentitySha256);
        lock (operationLock)
        {
            OptimizedTrainingState<TStorage> owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return owner.ResetNeurons(selectedCoordinates, actionIdentitySha256, policyIdentitySha256);
        }
    }

    /// <summary>Runs forward, backward and optimizer, adopting parameters and optimizer state together.</summary>
    /// <remarks>A failed step preserves the previous generation and its previously issued cache.</remarks>
    /// <param name="workload">Explicit batch size and nonnull loss identity for this step.</param>
    /// <param name="input">Immutable contiguous input in the configured compute storage dtype.</param>
    /// <param name="target">Configured loss target: compute-dtype MSE values or uint32 class indices.</param>
    /// <param name="batchIdentity">Identity of the batch consumed by this step.</param>
    /// <param name="frozenUpdateCohortOrdinals">
    /// Existing canonical sorted decimal cohort ordinals; empty means all active.
    /// </param>
    public OptimizedExecutionStepResult<TStorage> TrainStep(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        TensorViewBinding target,
        string batchIdentity,
        ReadOnlySpan<string> frozenUpdateCohortOrdinals = default
    )
    {
        lock (operationLock)
        {
            OptimizedTrainingState<TStorage> owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            FreezeSelection selection = FreezeSelection.Create(cohortLayout!, frozenUpdateCohortOrdinals);
            return owner.TrainStepForExecution(workload, input, target, batchIdentity, selection);
        }
    }

    /// <summary>Executes two distinct-input cycles through this owner and its production projection witness.</summary>
    /// <remarks>No numerical/performance qualification follows. Invalid probe inputs remain argument errors.</remarks>
    public void ObserveResidentForwardSequence(WorkloadConfiguration workload, IReadOnlyList<TensorViewBinding> inputs)
    {
        // Derived probe fixture: at least two distinct inputs and two cycles
        // witness first/repeated execution, not an inference admission ceiling.
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(workload);
        HashSet<StorageIdentity> identities = [];
        foreach (TensorViewBinding input in inputs)
        {
            if (!identities.Add(input.Descriptor.StorageIdentity))
            {
                throw new ArgumentException("Resident probe inputs must own distinct storage.", nameof(inputs));
            }
        }
        if (OptimizerConfiguration is not null || workload.LossIdentity is not null || inputs.Count < 2)
        {
            throw new ArgumentException(
                "Resident probe requires weights only and at least two distinct inputs.",
                nameof(inputs)
            );
        }
        for (int ordinal = 0; ordinal < checked(inputs.Count * 2); ordinal++)
        {
            Predict(workload, inputs[ordinal % inputs.Count], "resident-capability-" + ordinal);
        }
    }

    private OptimizedGraphEngine<TStorage> CurrentEngine => training?.Snapshot.Engine ?? Graph!;

    private static void RequireForwardTarget(WorkloadConfiguration workload, TensorViewBinding? target)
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
