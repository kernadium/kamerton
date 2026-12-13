using System;
using System.IO;
using System.Threading;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.State;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.InMemory;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Training;

internal sealed partial class EducationalTrainingState
{
    internal EducationalExecutionCheckpoint DumpCheckpoint()
    {
        lock (adoptionLock)
        {
            RunnerTensorPackStage parameterStage = new();
            try
            {
                using RunnerOptimizerArtifactStageSet optimizerStage = new();
                return CaptureCheckpoint(parameterStage, parameterStage, optimizerStage);
            }
            catch
            {
                parameterStage.Dispose();
                throw;
            }
        }
    }

    internal EducationalExecutionCheckpoint DumpCheckpoint(ulong maximumInMemoryArtifactByteCount)
    {
        lock (adoptionLock)
        {
            InMemoryStagedArtifactStore store = new(maximumInMemoryArtifactByteCount);
            InMemoryCheckpointParameterStage parameterStage = new(
                store,
                checked((ulong)currentSnapshot.LastResetEventPayload.Length)
            );
            try
            {
                using InMemoryOptimizerArtifactStageSet optimizerStage = new(store);
                return CaptureCheckpoint(parameterStage, parameterStage, optimizerStage);
            }
            catch
            {
                parameterStage.Dispose();
                throw;
            }
        }
    }

    private EducationalExecutionCheckpoint CaptureCheckpoint(
        ITensorPackStagedDestination parameterStage,
        IDisposable parameterStorage,
        IOptimizerArtifactStageSet optimizerStage
    )
    {
        EducationalTrainingStateDumpResult dumped = DumpEngineState(parameterStage, optimizerStage);
        try
        {
            return new EducationalExecutionCheckpoint(
                currentSnapshot.SourceConfigurationSha256,
                currentSnapshot.OptimizerState.CohortAges.UpdateCount,
                parameterStage,
                parameterStorage,
                dumped
            );
        }
        catch
        {
            dumped.Dispose();
            throw;
        }
    }

    internal (EducationalExecutionSnapshot Result, ComputeParameterRegistry ComputeParameters) LoadCheckpoint(
        EducationalExecutionCheckpoint checkpoint,
        ValidatedExecutionConfiguration execution,
        Model model
    )
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        lock (adoptionLock)
        {
            RequireNoResetInProgress();
            try
            {
                // Lock order is native execution, training adoption, checkpoint. Reading never consumes the handle.
                EducationalTrainingSnapshot candidate = checkpoint.ReadState(this);
                ComputeParameterRegistry nextCompute = ComputeParameterRegistry.Create(
                    configuration.ModelConfiguration,
                    candidate.Parameters,
                    execution,
                    model
                );
                EducationalExecutionSnapshot result = new(
                    candidate.Parameters,
                    candidate.OptimizerState.CohortAges.UpdateCount,
                    candidate.SourceConfigurationSha256
                );
                InvalidateActivationCaches();
                Volatile.Write(ref currentSnapshot, candidate);
                return (result, nextCompute);
            }
            catch (OutOfMemoryException error)
            {
                throw new EngineStateException("Engine-state snapshot allocation failed before adoption.", error);
            }
        }
    }

    internal EducationalTrainingStateDumpResult DumpEngineState(
        ITensorPackStagedDestination parameterDestination,
        IOptimizerArtifactStageSet optimizerStageSet
    )
    {
        ArgumentNullException.ThrowIfNull(parameterDestination);
        ArgumentNullException.ThrowIfNull(optimizerStageSet);
        EducationalTrainingSnapshot captured = Snapshot;
        EngineStateArtifact parameterArtifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(parameterPlan, captured.Parameters, parameterDestination)
        );
        OptimizerStateArtifactSources optimizerSources = OptimizerStateCodec.Dump(
            OptimizerBindings(captured.Parameters),
            new OptimizerStateAndLedger(
                captured.OptimizerState,
                captured.GenerationLedger,
                captured.SourceConfigurationSha256
            ),
            optimizerStageSet
        );
        try
        {
            PayloadIdentity optimizerDescriptor = PayloadIdentity.Create(optimizerSources.DescriptorBytes);
            EducationalTrainingStateArtifact artifact = EducationalTrainingStateArtifact.Create(
                parameterArtifact,
                optimizerDescriptor,
                captured.InitializationRecord,
                captured.LastResetEvent,
                captured.LastResetEventPayload,
                captured.LastResetEventSha256
            );
            return new EducationalTrainingStateDumpResult(artifact, optimizerSources);
        }
        catch
        {
            optimizerSources.Dispose();
            throw;
        }
    }

    internal EducationalTrainingSnapshot LoadEngineState(
        Stream parameterSource,
        OptimizerStateArtifactSources optimizerSources,
        EducationalTrainingStateArtifact artifact
    )
    {
        ArgumentNullException.ThrowIfNull(parameterSource);
        ArgumentNullException.ThrowIfNull(optimizerSources);
        ArgumentNullException.ThrowIfNull(artifact);
        try
        {
            EducationalTrainingSnapshot candidate;
            try
            {
                candidate = ReadEngineState(parameterSource, optimizerSources, artifact);
            }
            finally
            {
                // The owned codec sources finish cleanup before any live generation can change.
                optimizerSources.Dispose();
            }

            lock (adoptionLock)
            {
                RequireNoResetInProgress();
                InvalidateActivationCaches();
                Volatile.Write(ref currentSnapshot, candidate);
            }

            return candidate;
        }
        catch (OutOfMemoryException error)
        {
            throw new EngineStateException("Engine-state snapshot allocation failed before adoption.", error);
        }
    }

    internal EducationalTrainingSnapshot ReadEngineState(
        Stream parameterSource,
        OptimizerStateArtifactSources optimizerSources,
        EducationalTrainingStateArtifact artifact
    )
    {
        artifact.RequireAuthenticated();
        EngineStateLoadResult loaded = EngineStateOperations.LoadState(
            new EngineStateLoadRequest(parameterPlan, parameterSource, artifact.ParameterArtifact)
        );
        OptimizerStateAndLedger optimizerCandidate = OptimizerStateCodec.Load(
            OptimizerBindings(loaded.Parameters),
            optimizerSources,
            artifact.OptimizerDescriptor.ByteCount,
            artifact.OptimizerDescriptor.Sha256
        );
        byte[] ledgerPayload = NeuronResetGenerationLedgerCodec.Encode(
            parameterPlan,
            optimizerCandidate.NeuronResetGenerationLedger
        );
        return EducationalTrainingSnapshot.CreateAuthenticated(
            parameterPlan,
            optimizerConfiguration,
            loaded.Parameters,
            optimizerCandidate.OptimizerState,
            artifact.InitializationRecord,
            optimizerCandidate.SourceConfigurationSha256,
            optimizerCandidate.NeuronResetGenerationLedger,
            ledgerPayload,
            NeuronResetGenerationLedgerCodec.Hash(ledgerPayload),
            artifact.LastResetEvent,
            artifact.LastResetEventPayload,
            artifact.LastResetEventSha256
        );
    }
}
