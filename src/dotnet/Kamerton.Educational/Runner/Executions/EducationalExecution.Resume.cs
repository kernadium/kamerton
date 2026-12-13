using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Engine.State;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.Educational.Runner.Executions;

public sealed partial class EducationalExecution
{
    /// <summary>
    /// Admits the report-free state exception only for exact initial content, freshness, count and empty reset history.
    /// </summary>
    internal void RequireInitialStateAuthority(ArtifactReference parameters, ArtifactReference optimizerState)
    {
        lock (operationLock)
        {
            EducationalTrainingSnapshot snapshot = training?.Snapshot
                ?? throw new InvalidOperationException("Initial-state authority requires resumed training state.");
            InitializationRecord record = snapshot.InitializationRecord;
            StateParameterAuthority.RequireInitialIdentity(parameters, record.ParameterTensorPack);
            StateParameterAuthority.RequireInitialIdentity(
                optimizerState,
                record.InitialStateTensorPackOrNull
                    ?? throw new ArgumentException("Initial training state requires its initialized optimizer payload.")
            );
            if (
                snapshot.OptimizerState.CohortAges.UpdateCount != 0
                || snapshot.GenerationLedger.NeuronResetGenerationEntries.Count != 0
                || snapshot.Parameters.ParameterGenerationId.Value != record.ParameterGenerationId
                || !snapshot.Parameters.ParameterGenerationId.Equals(snapshot.Parameters.Fingerprint)
            )
            {
                throw new ArgumentException("Later training state requires its authenticated parameter_state_report.");
            }
        }
    }

    /// <summary>Copies authenticated process gradients into the current private native parameter inventory.</summary>
    internal GradientRegistry CaptureImportedGradients(IReadOnlyDictionary<string, TensorView> tensors)
    {
        lock (operationLock)
        {
            ParameterRegistry parameters = training?.Snapshot.Parameters
                ?? throw new InvalidOperationException("Imported optimizer gradients require resumed training state.");
            if (tensors.Count != parameters.Count)
            {
                throw new ArgumentException("Imported gradients do not cover the complete parameter inventory.");
            }

            List<GradientRegistryCandidate> candidates = [];
            foreach (ParameterRegistryEntry parameter in parameters)
            {
                candidates.Add(new(parameter.Name, tensors[parameter.Name.CanonicalName]));
            }

            return GradientRegistry.Create(parameters, candidates);
        }
    }

    private EducationalExecution(
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        EducationalTrainingSnapshot snapshot
    )
    {
        this.execution = execution;
        ModelConfiguration = configuration.ModelConfiguration;
        OptimizerConfiguration = configuration.OptimizerConfiguration;
        ExecutionConfiguration = ExecutionConfigurationMapper.ToProtocol(execution);
        computeParameters = ComputeParameterRegistry.Create(
            ModelConfiguration,
            snapshot.Parameters,
            execution,
            new Model(ModelConfiguration, execution.Profile)
        );
        cohortLayout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(ModelConfiguration));
        training = new EducationalTrainingState(configuration, snapshot);
    }

    /// <summary>
    /// Restarts training from authenticated persisted members under a compatible target configuration.
    /// </summary>
    /// <remarks>Sources remain caller-owned; readers are closed before return. No owner escapes on failure.
    /// The initialization record is authenticated by the saved ledger root, not against trained parameter bytes.
    /// Supply reset bytes and their independently retained SHA-256 together, or neither for a never-reset
    /// lineage.</remarks>
    public static EducationalExecution ResumeTraining(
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
    {
        ArgumentNullException.ThrowIfNull(parameterSource);
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(executionConfiguration);
        AdmittedConfiguration configuration = CaptureConfiguration(
            modelConfiguration,
            executionConfiguration,
            optimizerConfiguration,
            execution
        );
        return ResumeTraining(
            configuration,
            execution,
            parameterSource,
            parameterSha256,
            descriptorSource,
            descriptorSha256,
            optimizerStateSource,
            generationLedgerSource,
            initializationRecordPayload,
            lastResetEventPayload,
            lastResetEventSha256
        );
    }

    /// <summary>
    /// Retains the complete admitted operation configuration while native admission preserves source provenance.
    /// </summary>
    internal static EducationalExecution ResumeTraining(
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        IOptimizerBoundedByteSource parameterSource,
        string parameterSha256,
        IOptimizerBoundedByteSource descriptorSource,
        string descriptorSha256,
        IOptimizerBoundedByteSource optimizerStateSource,
        IOptimizerBoundedByteSource generationLedgerSource,
        ReadOnlySpan<byte> initializationRecordPayload,
        ReadOnlySpan<byte> lastResetEventPayload,
        string? lastResetEventSha256
    )
    {
        OptimizerConfiguration optimizerConfiguration = configuration.OptimizerConfiguration
            ?? throw new ArgumentException("Training requires an admitted optimizer configuration.");
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        using OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Borrow(
            descriptorSource,
            optimizerStateSource,
            generationLedgerSource
        );
        EngineStateLoadResult loaded = LoadParameters(
            plan,
            parameterSource,
            parameterSha256,
            sources,
            descriptorSha256
        );

        OptimizerStateBindings bindings = new(
            plan,
            optimizerConfiguration,
            configuration.ConfigurationSha256,
            new OptimizerParameterSourceAdapter(loaded.Parameters),
            ExecutionValueContract.GetId(configuration.ExecutionConfiguration.MasterDtype)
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
        byte[] ledgerPayload = NeuronResetGenerationLedgerCodec.Encode(plan, state.NeuronResetGenerationLedger);
        EducationalTrainingSnapshot snapshot = EducationalTrainingSnapshot.CreateAuthenticated(
            plan,
            optimizerConfiguration,
            loaded.Parameters,
            state.OptimizerState,
            lineage.InitializationRecord,
            state.SourceConfigurationSha256,
            state.NeuronResetGenerationLedger,
            ledgerPayload,
            NeuronResetGenerationLedgerCodec.Hash(ledgerPayload),
            lineage.LastResetEvent,
            lastResetEventPayload,
            lastResetEventSha256
        );
        return new EducationalExecution(configuration, execution, snapshot);
    }

    /// <summary>
    /// Loads the parameters under the generation that the authenticated optimizer-state descriptor names.
    /// </summary>
    private static EngineStateLoadResult LoadParameters(
        ParameterShapePlan plan,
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
        return EngineStateOperations.LoadState(new EngineStateLoadRequest(plan, parameters, parameterArtifact));
    }
}
