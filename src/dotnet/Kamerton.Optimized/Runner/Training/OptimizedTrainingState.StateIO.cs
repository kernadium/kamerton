using System;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.RunnerSupport;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Training;

internal sealed partial class OptimizedTrainingState<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedTrainingState(
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        OptimizerStateAndLedger state,
        InitializationRecord initializationRecord,
        NeuronResetEvent? resetEvent
    )
    {
        this.configuration = configuration;
        optimizerConfiguration = configuration.OptimizerConfiguration
            ?? throw new OptimizerException("Training requires an optimizer configuration.");
        queryTrainingLimit = () => MaterializationCapacity.HostLimit();
        parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
        RequireCheckpointResetLineage(state.NeuronResetGenerationLedger, initializationRecord, resetEvent);
        snapshot = Authenticate(
            parameters,
            state.OptimizerState,
            initializationRecord,
            state.SourceConfigurationSha256,
            state.NeuronResetGenerationLedger,
            resetEvent
        );
    }

    internal OptimizedExecutionCheckpoint DumpCheckpoint()
    {
        lock (operationLock)
        {
            RequireCheckpointResetLineage(
                snapshot.GenerationLedger,
                snapshot.InitializationRecord,
                snapshot.LastResetEvent
            );
            RunnerTensorPackStage parameters = new();
            OptimizerStateArtifactSources? optimizer = null;
            try
            {
                EngineStateArtifact artifact = EngineStateOperations.DumpState(
                    new EngineStateDumpRequest(configuration, snapshot.Parameters, parameters)
                );
                using RunnerOptimizerArtifactStageSet stage = new();
                optimizer = OptimizerStateCodec.Dump(
                    OptimizerBindings(snapshot.Parameters),
                    new OptimizerStateAndLedger(
                        snapshot.OptimizerState,
                        snapshot.GenerationLedger,
                        snapshot.SourceConfigurationSha256
                    ),
                    stage
                );
                return new OptimizedExecutionCheckpoint(
                    snapshot.SourceConfigurationSha256,
                    snapshot.OptimizerState.CohortAges.UpdateCount,
                    parameters,
                    artifact,
                    optimizer,
                    snapshot.InitializationRecord,
                    snapshot.LastResetEvent
                );
            }
            catch
            {
                try
                {
                    optimizer?.Dispose();
                }
                finally
                {
                    parameters.Dispose();
                }

                throw;
            }
        }
    }

    internal OptimizedExecutionSnapshot LoadCheckpoint(OptimizedExecutionCheckpoint checkpoint)
    {
        lock (operationLock)
        {
            RequireNoResetInProgress();
            // Reading closes every borrowed source before typed compute and public result preparation finish.
            OptimizedTrainingSnapshot<TStorage> next = checkpoint.ReadState(this);
            OptimizedExecutionSnapshot result = new(
                next.Parameters,
                next.OptimizerState.CohortAges.UpdateCount,
                next.SourceConfigurationSha256
            );
            Adopt(next);
            return result;
        }
    }

    internal OptimizedTrainingSnapshot<TStorage> ReadCheckpoint(
        Stream parameters,
        EngineStateArtifact artifact,
        OptimizerStateArtifactSources optimizer,
        PayloadIdentity descriptor,
        InitializationRecord initializationRecord,
        NeuronResetEvent? lastResetEvent
    )
    {
        EngineStateLoadResult loaded = EngineStateOperations.LoadState(
            new EngineStateLoadRequest(configuration, parameters, artifact)
        );
        OptimizerStateAndLedger state = OptimizerStateCodec.Load(
            OptimizerBindings(loaded.Parameters),
            optimizer,
            descriptor.ByteCount,
            descriptor.Sha256
        );
        RequireCheckpointResetLineage(state.NeuronResetGenerationLedger, initializationRecord, lastResetEvent);
        // Authenticate prepares the persistent typed graph, including BF16 stores, without touching live authority.
        return Authenticate(
            loaded.Parameters,
            state.OptimizerState,
            initializationRecord,
            state.SourceConfigurationSha256,
            state.NeuronResetGenerationLedger,
            lastResetEvent
        );
    }

    private OptimizerStateBindings OptimizerBindings(OptimizedParameterRegistry parameters)
    {
        return new OptimizerStateBindings(
            parameterPlan,
            optimizerConfiguration,
            configurationSha256,
            new OptimizerParameterSourceAdapter(parameters),
            configuration.ExecutionConfiguration.MasterDtype
        );
    }

    private void RequireCheckpointResetLineage(
        NeuronResetGenerationLedger ledger,
        InitializationRecord initializationRecord,
        NeuronResetEvent? resetEvent
    )
    {
        if (resetEvent is null)
        {
            if (ledger.NeuronResetGenerationEntries.Count != 0)
            {
                throw new OptimizerException("Checkpoint reset generations require their last reset event.");
            }

            return;
        }

        // Incoming generations retain their producer's authority; another compatible engine may use a different domain.
        // dotnet_optimized's event-derived formula is checked only when creating a new dotnet_optimized reset
        // candidate.
        string ledgerSha256 = NeuronResetGenerationLedgerCodec.Hash(
            NeuronResetGenerationLedgerCodec.Encode(parameterPlan, ledger)
        );
        if (
            !string.Equals(resetEvent.PostNeuronResetGenerationLedgerSha256, ledgerSha256, StringComparison.Ordinal)
            || !string.Equals(
                resetEvent.InitializationEventIdentitySha256,
                ledger.InitializationEventIdentitySha256,
                StringComparison.Ordinal
            )
            || !string.Equals(resetEvent.ParameterSeed, initializationRecord.ParameterSeed, StringComparison.Ordinal)
            || resetEvent.OptimizerVariant != optimizerConfiguration.OptimizerVariant
        )
        {
            throw new OptimizerException(
                "Checkpoint reset event does not bind the saved configuration and generation ledger."
            );
        }

        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(parameterPlan);
        foreach (NeuronResetEventSlice slice in resetEvent.SelectedSlices)
        {
            if (
                slice.NeuronResetGeneration
                    != ledger.GetGenerationOrZero(new NeuronCoordinate(slice.BlockNumber, slice.IntermediateIndex))
                || slice.UpdateCohortOrdinal
                    != layout.GetIntermediateCohortOrdinal(slice.BlockNumber, checked((ulong)slice.IntermediateIndex))
            )
            {
                throw new OptimizerException("Checkpoint reset slice does not bind its saved generation and cohort.");
            }
        }

        // Ordinary optimizer steps change parameter generations, not this historical reset event or its ledger.
    }
}
