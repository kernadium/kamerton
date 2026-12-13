using System;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Initialization;

namespace Kamerton.Optimized.Runner.Training;

internal sealed partial class OptimizedTrainingState<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedTrainingStepResult<TStorage> TrainStep(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        TensorViewBinding target,
        string batchIdentity,
        FreezeSelection freezeSelection,
        OptimizedPhaseIdentity? phase = null
    )
    {
        ArgumentNullException.ThrowIfNull(freezeSelection);
        lock (operationLock)
        {
            OptimizedTrainingStepResult<TStorage> result = PrepareTrainStep(
                workload,
                input,
                target,
                batchIdentity,
                freezeSelection,
                phase
            );
            Adopt(result.Snapshot);
            return result;
        }
    }

    internal OptimizedExecutionStepResult<TStorage> TrainStepForExecution(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        TensorViewBinding target,
        string batchIdentity,
        FreezeSelection freezeSelection
    )
    {
        ArgumentNullException.ThrowIfNull(freezeSelection);
        lock (operationLock)
        {
            OptimizedTrainingStepResult<TStorage> prepared = PrepareTrainStep(
                workload,
                input,
                target,
                batchIdentity,
                freezeSelection
            );
            // Backward dictionaries and every public wrapper must exist before live state changes.
            OptimizedExecutionStepResult<TStorage> result = new(prepared);
            Adopt(prepared.Snapshot);
            return result;
        }
    }

    private OptimizedTrainingStepResult<TStorage> PrepareTrainStep(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        TensorViewBinding target,
        string batchIdentity,
        FreezeSelection freezeSelection,
        OptimizedPhaseIdentity? phase = null
    )
    {
        RequireNoResetInProgress();
        ArgumentNullException.ThrowIfNull(workload);
        if (workload.LossIdentity is null)
        {
            throw new ArgumentException("Training requires a nonnull workload loss identity.", nameof(workload));
        }
        freezeSelection.RequireLayout(OptimizerCohortLayout.Create(parameterPlan));
        AdmitGemmWorkspaceForWorkload(workload);
        // Private execution keeps an earlier caller's cache valid if any phase fails.
        OptimizedGraphEngine<TStorage> candidateEngine = snapshot.Engine.CreateExecution(gemmWorkspace);
        OptimizedGraphForwardResult<TStorage> forward = candidateEngine.Forward(workload, input, batchIdentity);
        OptimizedGraphBackwardResult<TStorage> backward = candidateEngine.Backward(
            workload,
            forward.ActivationCache,
            target,
            batchIdentity
        );
        ConfigurationRecord operation = ConfigurationRecord.Create(
            configuration.ModelConfiguration,
            workload,
            optimizerConfiguration,
            configuration.ExecutionConfiguration
        );
        string producingConfigurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(operation));
        OptimizedTrainingSnapshot<TStorage> next = BuildOptimizerSnapshot(
            backward.Gradients,
            freezeSelection,
            producingConfigurationSha256,
            phase
        );
        return new OptimizedTrainingStepResult<TStorage>(forward, backward, next, snapshot.SourceConfigurationSha256);
    }

    private void AdmitGemmWorkspaceForWorkload(WorkloadConfiguration workload)
    {
        int requiredWorkers = MaterializationAdmission.TrainingGemmWorkers(configuration.ModelConfiguration, workload);
        if (requiredWorkers <= admittedGemmWorkers)
        {
            return;
        }

        MaterializationAdmission.RequireTrainingForWorkload(configuration, workload, queryTrainingLimit);
        admittedGemmWorkers = requiredWorkers;
    }
}
