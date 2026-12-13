using System;
using System.Threading;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Optimizer;

namespace Kamerton.Educational.Runner.Training;

internal sealed partial class EducationalTrainingState
{
    /// <summary>Prepares compute storage and the public result before adopting a standalone optimizer update.</summary>
    internal (EducationalExecutionSnapshot Result, ComputeParameterRegistry ComputeParameters) ApplyOptimizer(
        ComputeParameterRegistry computeParameters,
        GradientRegistry gradients,
        ValidatedExecutionConfiguration execution,
        FreezeSelection freezeSelection,
        OptimizerPhaseIdentity? phase = null
    )
    {
        ArgumentNullException.ThrowIfNull(computeParameters);
        ArgumentNullException.ThrowIfNull(gradients);
        ArgumentNullException.ThrowIfNull(freezeSelection);
        lock (adoptionLock)
        {
            RequireNoResetInProgress();
            try
            {
                ModelConfiguration model = configuration.ModelConfiguration;
                computeParameters.RequireBinding(model, currentSnapshot.Parameters, execution);
                EducationalTrainingSnapshot next = PrepareOptimizerSnapshot(
                    currentSnapshot,
                    gradients,
                    freezeSelection,
                    phase?.ConfigurationSha256 ?? configuration.ConfigurationSha256,
                    phase
                );
                return AdoptNativeCandidate(next, computeParameters, execution);
            }
            catch (OutOfMemoryException error)
            {
                throw new OptimizerException("Optimizer candidate allocation failed before adoption.", error);
            }
        }
    }

    /// <summary>
    /// Completes native return state before publishing either an optimizer or reset candidate under the owner's lock.
    /// </summary>
    private (EducationalExecutionSnapshot Result, ComputeParameterRegistry ComputeParameters) AdoptNativeCandidate(
        EducationalTrainingSnapshot candidate,
        ComputeParameterRegistry sourceCompute,
        ValidatedExecutionConfiguration execution
    )
    {
        // Keep the source's structural model and source configuration identity; only the numeric generation changes.
        ComputeParameterRegistry nextCompute = ComputeParameterRegistry.Create(
            configuration.ModelConfiguration,
            candidate.Parameters,
            execution,
            sourceCompute.Model
        );
        EducationalExecutionSnapshot result = new(
            candidate.Parameters,
            candidate.OptimizerState.CohortAges.UpdateCount,
            currentSnapshot.SourceConfigurationSha256
        );
        // Both allocations are finished. Invalidation and the one snapshot write remain the original adoption boundary.
        InvalidateActivationCaches();
        Volatile.Write(ref currentSnapshot, candidate);
        return (result, nextCompute);
    }

    /// <summary>Composes the existing graph and optimizer, preparing all returned state before adoption.</summary>
    internal (EducationalExecutionStepResult Result, ComputeParameterRegistry ComputeParameters) TrainStep(
        WorkloadConfiguration workload,
        ComputeParameterRegistry computeParameters,
        TensorView input,
        TensorView target,
        string batchIdentity,
        ValidatedExecutionConfiguration execution,
        FreezeSelection freezeSelection
    )
    {
        ArgumentNullException.ThrowIfNull(computeParameters);
        ArgumentNullException.ThrowIfNull(freezeSelection);
        lock (adoptionLock)
        {
            RequireNoResetInProgress();
            try
            {
                PreparedTrainingStep candidate = trainer.Prepare(
                    new TrainingBatch(workload, input, target, batchIdentity),
                    computeParameters,
                    execution,
                    freezeSelection
                );
                InvalidateActivationCaches();
                Volatile.Write(ref currentSnapshot, candidate.Snapshot);
                return (candidate.Result, candidate.ComputeParameters);
            }
            catch (OutOfMemoryException error)
            {
                throw new OptimizerException("Training candidate allocation failed before adoption.", error);
            }
        }
    }

    private EducationalTrainingSnapshot PrepareOptimizerSnapshot(
        EducationalTrainingSnapshot source,
        GradientRegistry gradients,
        FreezeSelection freezeSelection,
        string producingConfigurationSha256,
        OptimizerPhaseIdentity? phase = null
    )
    {
        if (gradients.SourceParameterGenerationId != source.Parameters.ParameterGenerationId)
        {
            throw new OptimizerException("Optimizer gradients do not describe the current parameter generation.");
        }

        OptimizerStepCandidate candidate = optimizer.Step(
            new OptimizerStepRequest(
                new OptimizerParameterSourceAdapter(source.Parameters),
                new OptimizerGradientSourceAdapter(gradients),
                source.OptimizerState,
                freezeSelection
            ),
            new OptimizerParameterUpdateTransactionAdapter(
                source.Parameters,
                OptimizerTransactionIdentity.Apply(
                    producingConfigurationSha256,
                    source,
                    gradients,
                    freezeSelection,
                    phase
                )
            )
        );
        return EducationalTrainingSnapshot.CreateAuthenticated(
            parameterPlan,
            optimizerConfiguration,
            RequireRunnerRegistry(candidate.ParameterSource),
            candidate.OptimizerState,
            source.InitializationRecord,
            producingConfigurationSha256,
            source.GenerationLedger,
            source.GenerationLedgerPayload,
            source.GenerationLedgerSha256,
            source.LastResetEvent,
            source.LastResetEventPayload,
            source.LastResetEventSha256
        );
    }

    private string TrainingConfigurationSha256(WorkloadConfiguration workload)
    {
        ConfigurationRecord operation = new(
            AdmittedConfiguration.ContractId,
            configuration.ModelConfiguration,
            workload,
            optimizerConfiguration,
            configuration.ExecutionConfiguration
        );
        return ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(operation));
    }

    internal OptimizerPhaseIdentity CreatePhase(
        WorkloadConfiguration workload,
        System.Text.Json.JsonElement input,
        TensorView target
    )
    {
        return new OptimizerPhaseIdentity(
            TrainingConfigurationSha256(workload),
            input,
            OptimizerPhaseIdentity.CaptureSource("target", target)
        );
    }
}
