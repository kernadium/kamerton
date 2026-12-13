using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;

namespace Kamerton.Educational.Runner.Executions;

/// <content>Training on the resident owner: optimizer updates, neuron resets and the combined train step.</content>
public sealed partial class EducationalExecution
{
    /// <summary>Applies existing native backward gradients without repeating graph execution.</summary>
    /// <remarks>
    /// Only gradients from this owner's current primary registry are accepted, once per successful update.
    /// </remarks>
    /// <param name="backward">A successful native backward result from this instance's current parameters.</param>
    /// <param name="frozenUpdateCohortOrdinals">
    /// Existing sorted unique canonical decimal cohort ordinals; empty means all active.
    /// </param>
    /// <returns>The immutable jointly adopted parameter snapshot and diagnostic update count.</returns>
    public EducationalExecutionSnapshot ApplyOptimizer(
        EducationalExecutionBackwardResult backward,
        ReadOnlySpan<string> frozenUpdateCohortOrdinals = default
    )
    {
        ArgumentNullException.ThrowIfNull(backward);
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return ReferenceEquals(backward.SourceParameters, owner.Snapshot.Parameters)
                ? ApplyOptimizerCore(
                    owner,
                    backward.GradientRegistry,
                    frozenUpdateCohortOrdinals,
                    backward.PhaseIdentity
                        ?? throw new InvalidOperationException(
                            "Graph-backed optimizer application requires its complete original phase identity."
                        )
                )
                : throw new ArgumentException(
                    "Optimizer application requires this execution instance's current backward result.",
                    nameof(backward)
                );
        }
    }

    /// <summary>Applies an admitted native registry without fabricating a backward loss or input gradient.</summary>
    /// <remarks>
    /// The process adapter must separately authenticate snapshot producer and complete state bindings. Existing
    /// optimizer admission checks the current generation and exact FP32 gradient inventory before adoption.
    /// </remarks>
    internal EducationalExecutionSnapshot ApplyOptimizerGradients(
        GradientRegistry gradients,
        OptimizerPhaseIdentity phase,
        ReadOnlySpan<string> frozenUpdateCohortOrdinals = default
    )
    {
        ArgumentNullException.ThrowIfNull(gradients);
        ArgumentNullException.ThrowIfNull(phase);
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return ApplyOptimizerCore(owner, gradients, frozenUpdateCohortOrdinals, phase);
        }
    }

    /// <summary>Explicit native optimizer-only entry: no graph phase is asserted or fabricated.</summary>
    internal EducationalExecutionSnapshot ApplyOptimizerOnlyGradients(
        GradientRegistry gradients,
        ReadOnlySpan<string> frozenUpdateCohortOrdinals = default
    )
    {
        ArgumentNullException.ThrowIfNull(gradients);
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return ApplyOptimizerCore(owner, gradients, frozenUpdateCohortOrdinals, phase: null);
        }
    }

    private EducationalExecutionSnapshot ApplyOptimizerCore(
        EducationalTrainingState owner,
        GradientRegistry gradients,
        ReadOnlySpan<string> frozenUpdateCohortOrdinals,
        OptimizerPhaseIdentity? phase
    )
    {
        // Both entry points hold operationLock through private preparation and joint state/compute adoption.
        FreezeSelection selection = FreezeSelection.Create(cohortLayout!, frozenUpdateCohortOrdinals);
        (EducationalExecutionSnapshot result, ComputeParameterRegistry nextCompute) = owner.ApplyOptimizer(
            computeParameters,
            gradients,
            execution,
            selection,
            phase
        );
        computeParameters = nextCompute;
        latestForward = null;
        return result;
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
    public EducationalExecutionSnapshot ResetNeurons(
        IReadOnlyList<NeuronCoordinate> selectedCoordinates,
        string actionIdentitySha256,
        string? policyIdentitySha256 = null
    )
    {
        ArgumentNullException.ThrowIfNull(selectedCoordinates);
        ArgumentNullException.ThrowIfNull(actionIdentitySha256);
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            (EducationalExecutionSnapshot result, ComputeParameterRegistry nextCompute) = owner.ResetNeurons(
                computeParameters,
                execution,
                selectedCoordinates,
                actionIdentitySha256,
                policyIdentitySha256
            );
            computeParameters = nextCompute;
            latestForward = null;
            return result;
        }
    }

    /// <summary>
    /// Runs one atomic graph/backward/optimizer step; failures preserve parameters and optimizer state.
    /// </summary>
    /// <param name="workload">Explicit batch size and nonnull loss identity for this step.</param>
    /// <param name="input">FP32 input converted by the selected existing graph route.</param>
    /// <param name="target">FP32 MSE target or uint32 class indices.</param>
    /// <param name="batchIdentity">Identity of this training batch.</param>
    /// <param name="frozenUpdateCohortOrdinals">
    /// Sorted unique canonical decimal cohort ordinals, or empty for all active.
    /// </param>
    public EducationalExecutionStepResult TrainStep(
        WorkloadConfiguration workload,
        TensorView input,
        TensorView target,
        string batchIdentity,
        ReadOnlySpan<string> frozenUpdateCohortOrdinals = default
    )
    {
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            FreezeSelection selection = FreezeSelection.Create(cohortLayout!, frozenUpdateCohortOrdinals);
            (EducationalExecutionStepResult result, ComputeParameterRegistry nextCompute) = owner.TrainStep(
                workload,
                computeParameters,
                input,
                target,
                batchIdentity,
                execution,
                selection
            );
            computeParameters = nextCompute;
            latestForward = null;
            return result;
        }
    }
}
