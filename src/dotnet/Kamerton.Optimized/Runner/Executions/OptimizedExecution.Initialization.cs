using System;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Executions;

public static partial class OptimizedExecution
{
    /// <summary>
    /// Initializes graph-only parameters from an authenticated seed and publishes their exact TensorPack bytes.
    /// </summary>
    /// <remarks>The caller supplies a fresh whole-artifact sink; seekable sinks must be empty and positioned at zero.
    /// The destination remains open. An I/O failure may leave partial bytes, but no execution owner is
    /// returned.</remarks>
    public static OptimizedExecution<TStorage> InitializeGraph<TStorage>(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        AuthenticatedInitializationInput initializationInput,
        OutputDeclaration parameterOutput,
        Stream parameterDestination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        InitializationArtifactPublication.RequireTensorPackOutput(parameterOutput, "initial_parameters");
        InitializationArtifactPublication.RequireFreshDestination(parameterDestination, nameof(parameterDestination));
        ConfigurationRecord configuration = CaptureConfiguration<TStorage>(
            modelConfiguration,
            executionConfiguration,
            null
        );
        OptimizedParameterRegistry parameters = RegisteredEngineOperations.Initialize(
            new EngineInitializeRequest(
                configuration,
                initializationInput,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment().AdmitProvider()
            )
        );
        using RunnerTensorPackStage parameterStage = new();
        EngineStateArtifact parameterArtifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(configuration, parameters, parameterStage)
        );
        ArtifactReference parameterReference = InitializationArtifactPublication.CreateTensorPackReference(
            parameterOutput,
            parameterArtifact.ByteCount,
            parameterArtifact.Sha256
        );
        InitializationRecord record = InitializationRecord.Create(
            modelConfiguration,
            initializationInput,
            parameterReference,
            parameterArtifact.ParameterGenerationId.Value,
            null
        );
        InitializationArtifactPublication.CopyAndDisposeSource(parameterStage.OpenStagedSource(), parameterDestination);
        return new OptimizedExecution<TStorage>(configuration, parameters, record, null, null);
    }

    /// <summary>
    /// Initializes parameters and optimizer state from one authenticated seed and publishes both TensorPacks.
    /// </summary>
    /// <remarks>The caller supplies fresh whole-artifact sinks; seekable sinks must be empty and positioned at zero.
    /// Destinations remain open. If a later caller-stream write fails, an earlier stream may contain bytes,
    /// but no execution owner escapes and the caller remains responsible for discarding partial output.</remarks>
    public static OptimizedExecution<TStorage> InitializeTraining<TStorage>(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        OptimizerConfiguration optimizerConfiguration,
        AuthenticatedInitializationInput initializationInput,
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration optimizerStateOutput,
        Stream optimizerStateDestination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        InitializationArtifactPublication.RequireTrainingOutputs(
            parameterOutput,
            parameterDestination,
            optimizerStateOutput,
            optimizerStateDestination
        );

        ConfigurationRecord configuration = CaptureConfiguration<TStorage>(
            modelConfiguration,
            executionConfiguration,
            optimizerConfiguration
        );
        Initialization.MaterializationAdmission.RequireInitialization(configuration);
        OptimizedParameterRegistry parameters = RegisteredEngineOperations.Initialize(
            new EngineInitializeRequest(
                configuration,
                initializationInput,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment().AdmitProvider()
            )
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(modelConfiguration);
        OptimizerParameterSourceAdapter parameterSource = new(parameters);
        OptimizerState state = OptimizerStateFactory.Create(optimizerConfiguration, plan, parameterSource);
        string configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
        OptimizerStateBindings bindings = new(
            plan,
            optimizerConfiguration,
            configurationSha256,
            parameterSource,
            configuration.ExecutionConfiguration.MasterDtype
        );
        using RunnerTensorPackStage parameterStage = new();
        EngineStateArtifact parameterArtifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(configuration, parameters, parameterStage)
        );
        using RunnerOptimizerArtifactStageSet optimizerStage = new();
        PayloadIdentity stateIdentity = OptimizerStateStreamingCodec.StageInitialState(bindings, state, optimizerStage);
        InitializationRecord record = InitializationArtifactPublication.CreateTrainingRecord(
            modelConfiguration,
            initializationInput,
            parameterOutput,
            parameterArtifact.ByteCount,
            parameterArtifact.Sha256,
            parameterArtifact.ParameterGenerationId.Value,
            optimizerStateOutput,
            stateIdentity.ByteCount,
            stateIdentity.Sha256
        );
        byte[] recordBytes = InitializationRecordCodec.Encode(record);
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            InitializationRecordCodec.ComputeSha256(recordBytes)
        );
        using OptimizerStateArtifactSources sources = OptimizerStateStreamingCodec.CompleteInitializationDump(
            bindings,
            new OptimizerStateAndLedger(state, ledger, configurationSha256),
            optimizerStage,
            stateIdentity
        );
        InitializationArtifactPublication.CopyAndDisposeSource(parameterStage.OpenStagedSource(), parameterDestination);
        InitializationArtifactPublication.CopyAndDisposeSource(
            sources.StateTensorPackSource.OpenSource(),
            optimizerStateDestination
        );
        return new OptimizedExecution<TStorage>(configuration, parameters, record, state, ledger);
    }
}
