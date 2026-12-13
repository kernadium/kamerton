using System;
using System.IO;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Engine.State;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Strict;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Executions;

public sealed partial class EducationalExecution
{
    /// <summary>
    /// Initializes graph-only parameters from an authenticated seed and publishes their exact TensorPack bytes.
    /// </summary>
    /// <remarks>The caller supplies a fresh whole-artifact sink; seekable sinks must be empty and positioned at zero.
    /// An I/O failure may leave caller-owned partial bytes, but no execution owner is returned.</remarks>
    public static EducationalExecution InitializeGraph(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        AuthenticatedInitializationInput initializationInput,
        OutputDeclaration parameterOutput,
        Stream parameterDestination
    )
    {
        InitializationArtifactPublication.RequireTensorPackOutput(parameterOutput, "initial_parameters");
        InitializationArtifactPublication.RequireFreshDestination(parameterDestination, nameof(parameterDestination));
        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(executionConfiguration);
        AdmittedConfiguration configuration = CaptureConfiguration(
            modelConfiguration,
            executionConfiguration,
            null,
            execution
        );
        ParameterRegistry parameters = StrictNormalMathProviderAdmission
            .AssessExecutionEnvironment()
            .InitializeParameters(configuration.ModelConfiguration, initializationInput);
        using RunnerTensorPackStage parameterStage = new();
        EngineStateArtifact parameterArtifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(ParameterShapePlan.Create(modelConfiguration), parameters, parameterStage)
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
        return new EducationalExecution(configuration, parameters, execution, record, null, null);
    }

    /// <summary>
    /// Initializes parameters and optimizer state from one authenticated seed and publishes both TensorPacks.
    /// </summary>
    /// <remarks>The caller supplies fresh whole-artifact sinks; seekable sinks must be empty and positioned at zero.
    /// Destinations remain open.
    /// If a later caller-stream write fails, an earlier stream may contain bytes,
    /// but no execution owner escapes and the caller remains responsible for discarding partial output.</remarks>
    public static EducationalExecution InitializeTraining(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        OptimizerConfiguration optimizerConfiguration,
        AuthenticatedInitializationInput initializationInput,
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration optimizerStateOutput,
        Stream optimizerStateDestination
    )
    {
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        InitializationArtifactPublication.RequireTrainingOutputs(
            parameterOutput,
            parameterDestination,
            optimizerStateOutput,
            optimizerStateDestination
        );

        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(executionConfiguration);
        AdmittedConfiguration configuration = CaptureConfiguration(
            modelConfiguration,
            executionConfiguration,
            optimizerConfiguration,
            execution
        );
        ParameterRegistry parameters = StrictNormalMathProviderAdmission
            .AssessExecutionEnvironment()
            .InitializeParameters(configuration.ModelConfiguration, initializationInput);
        ParameterShapePlan plan = ParameterShapePlan.Create(modelConfiguration);
        OptimizerParameterSourceAdapter parameterSource = new(parameters);
        OptimizerState state = OptimizerStateFactory.Create(optimizerConfiguration, plan, parameterSource);
        OptimizerStateBindings bindings = new(
            plan,
            optimizerConfiguration,
            configuration.ConfigurationSha256,
            parameterSource,
            ExecutionValueContract.GetId(configuration.ExecutionConfiguration.MasterDtype)
        );
        using RunnerTensorPackStage parameterStage = new();
        EngineStateArtifact parameterArtifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(plan, parameters, parameterStage)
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
            new OptimizerStateAndLedger(state, ledger, configuration.ConfigurationSha256),
            optimizerStage,
            stateIdentity
        );
        InitializationArtifactPublication.CopyAndDisposeSource(parameterStage.OpenStagedSource(), parameterDestination);
        InitializationArtifactPublication.CopyAndDisposeSource(
            sources.StateTensorPackSource.OpenSource(),
            optimizerStateDestination
        );
        return new EducationalExecution(configuration, parameters, execution, record, state, ledger);
    }
}
