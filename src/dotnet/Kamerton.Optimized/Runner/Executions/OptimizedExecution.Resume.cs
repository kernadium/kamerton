using System;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.Optimized.Runner.Executions;

public sealed partial class OptimizedExecution<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedExecution(ConfigurationRecord configuration, OptimizedTrainingState<TStorage> owner)
    {
        ModelConfiguration = configuration.ModelConfiguration;
        ExecutionConfiguration = configuration.ExecutionConfiguration;
        OptimizerConfiguration = configuration.OptimizerConfiguration;
        cohortLayout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(ModelConfiguration));
        training = owner;
    }
}

public static partial class OptimizedExecution
{
    /// <summary>
    /// Restarts training from authenticated persisted members under a compatible target configuration.
    /// </summary>
    /// <remarks>Sources remain caller-owned; readers are closed before return. No owner escapes on failure.
    /// The initialization record is authenticated by the saved ledger root, not against trained parameter bytes.
    /// Supply reset bytes and their independently retained SHA-256 together, or neither for a never-reset
    /// lineage.</remarks>
    public static OptimizedExecution<TStorage> ResumeTraining<TStorage>(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        OptimizerConfiguration optimizerConfiguration,
        IOptimizerBoundedByteSource parameterSource,
        string parameterSha256,
        IOptimizerBoundedByteSource descriptorSource,
        string descriptorSha256,
        IOptimizerBoundedByteSource optimizerStateSource,
        IOptimizerBoundedByteSource generationLedgerSource,
        ReadOnlySpan<byte> initializationRecordPayload,
        ReadOnlySpan<byte> lastResetEventPayload = default,
        string? lastResetEventSha256 = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(parameterSource);
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ConfigurationRecord configuration = CaptureConfiguration<TStorage>(
            modelConfiguration,
            executionConfiguration,
            optimizerConfiguration
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        using OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Borrow(
            descriptorSource,
            optimizerStateSource,
            generationLedgerSource
        );
        EngineStateLoadResult loaded = LoadParameters(
            configuration,
            parameterSource,
            parameterSha256,
            sources,
            descriptorSha256
        );

        string configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
        OptimizerStateBindings bindings = new(
            plan,
            optimizerConfiguration,
            configurationSha256,
            new OptimizerParameterSourceAdapter(loaded.Parameters),
            executionConfiguration.MasterDtype
        );
        OptimizerStateAndLedger state = OptimizerStateCodec.Load(
            bindings,
            sources,
            sources.DescriptorSource.ByteCount,
            descriptorSha256
        );
        ResumedCheckpointLineage lineage = ResumedCheckpointLineage.Decode(
            configuration.ModelConfiguration,
            state.NeuronResetGenerationLedger.InitializationEventIdentitySha256,
            initializationRecordPayload,
            lastResetEventPayload,
            lastResetEventSha256
        );
        OptimizedTrainingState<TStorage> owner = new(
            configuration,
            loaded.Parameters,
            state,
            lineage.InitializationRecord,
            lineage.LastResetEvent
        );
        return new OptimizedExecution<TStorage>(configuration, owner);
    }

    /// <summary>
    /// Loads the parameters under the generation that the authenticated optimizer-state descriptor names.
    /// </summary>
    private static EngineStateLoadResult LoadParameters(
        ConfigurationRecord configuration,
        IOptimizerBoundedByteSource parameterSource,
        string parameterSha256,
        OptimizerStateArtifactSources sources,
        string descriptorSha256
    )
    {
        OptimizerStateArtifact descriptor = OptimizerStateArtifactCodec.Decode(
            sources.DescriptorBytes,
            sources.DescriptorSource.ByteCount,
            descriptorSha256
        );
        EngineStateArtifact parameterArtifact = new(
            parameterSource.ByteCount,
            parameterSha256,
            ParameterGenerationId.Parse(descriptor.ParameterGenerationId)
        );
        using Stream parameters = parameterSource.OpenSource();
        return EngineStateOperations.LoadState(
            new EngineStateLoadRequest(configuration, parameters, parameterArtifact)
        );
    }
}
