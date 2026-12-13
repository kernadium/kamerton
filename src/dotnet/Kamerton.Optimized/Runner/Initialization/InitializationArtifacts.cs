using System.Collections.ObjectModel;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.RandomNumberGeneration;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Initialization;

/// <summary>
/// Stages ordinary parameter/state bytes, initialization lineage, then ledger/descriptor without partial publication.
/// </summary>
internal static class InitializationArtifacts
{
    internal static ReadOnlyCollection<ArtifactReference> Prepare(
        InitializationAuthority authority,
        INormalMath normalMath,
        ArtifactPublicationTransaction transaction
    )
    {
        ConfigurationRecord configuration = authority.Configuration;
        MaterializationAdmission.RequireInitialization(configuration);
        OptimizedParameterRegistry parameters = RegisteredEngineOperations.Initialize(
            new EngineInitializeRequest(configuration, authority.InitializationInput, normalMath)
        );
        using RunnerTensorPackStage parameterStage = new();
        EngineStateArtifact parameterArtifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(configuration, parameters, parameterStage)
        );
        ArtifactReference parameterReference = InitializationArtifactPublication.StageParameters(
            parameterStage.OpenStagedSource,
            parameterArtifact.ByteCount,
            parameterArtifact.Sha256,
            transaction.StageOutput
        );
        if (configuration.OptimizerConfiguration is null)
        {
            return InitializationArtifactPublication.StageGraphRecord(
                configuration.ModelConfiguration,
                authority.InitializationInput,
                parameterReference,
                parameterArtifact.ParameterGenerationId.Value,
                transaction.StageOutput
            );
        }

        return PrepareTraining(authority, parameters, parameterReference, transaction);
    }

    private static ReadOnlyCollection<ArtifactReference> PrepareTraining(
        InitializationAuthority authority,
        OptimizedParameterRegistry parameters,
        ArtifactReference parameterReference,
        ArtifactPublicationTransaction transaction
    )
    {
        ConfigurationRecord configuration = authority.Configuration;
        OptimizerConfiguration optimizer = configuration.OptimizerConfiguration!;
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        OptimizerParameterSourceAdapter parameterSource = new(parameters);
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, parameterSource);
        OptimizerStateBindings bindings = new(
            plan,
            optimizer,
            authority.ConfigurationSha256,
            parameterSource,
            configuration.ExecutionConfiguration.MasterDtype
        );
        return InitializationArtifactPublication.StageTraining(
            configuration.ModelConfiguration,
            authority.InitializationInput,
            parameterReference,
            parameters.ParameterGenerationId.Value,
            stage => OptimizerStateStreamingCodec.StageInitialState(bindings, state, stage),
            (recordSha256, stage, stateIdentity) =>
                OptimizerStateStreamingCodec.CompleteRootInitializationDump(
                    bindings,
                    state,
                    recordSha256,
                    stage,
                    stateIdentity
                ),
            transaction.StageOutput
        );
    }
}
