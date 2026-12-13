using System.Collections.ObjectModel;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Engine.State;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Strict;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Initialization;

/// <summary>
/// Stages ordinary parameter/state bytes, initialization lineage, then ledger/descriptor without partial publication.
/// </summary>
internal static class InitializationArtifacts
{
    internal static ReadOnlyCollection<ArtifactReference> Prepare(
        InitializationAuthority authority,
        StrictNormalMathProviderAdmission provider,
        ArtifactPublicationTransaction transaction
    )
    {
        AdmittedConfiguration configuration = authority.Configuration;
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        ParameterRegistry parameters = provider.InitializeParameters(
            configuration.ModelConfiguration,
            authority.InitializationInput
        );
        using RunnerTensorPackStage parameterStage = new();
        EngineStateArtifact parameterArtifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(plan, parameters, parameterStage)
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

        return PrepareTraining(authority, plan, parameters, parameterReference, transaction);
    }

    private static ReadOnlyCollection<ArtifactReference> PrepareTraining(
        InitializationAuthority authority,
        ParameterShapePlan plan,
        ParameterRegistry parameters,
        ArtifactReference parameterReference,
        ArtifactPublicationTransaction transaction
    )
    {
        AdmittedConfiguration configuration = authority.Configuration;
        OptimizerConfiguration optimizer = configuration.OptimizerConfiguration!;
        OptimizerParameterSourceAdapter parameterSource = new(parameters);
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, parameterSource);
        OptimizerStateBindings bindings = new(
            plan,
            optimizer,
            authority.ConfigurationSha256,
            parameterSource,
            ExecutionValueContract.GetId(configuration.ExecutionConfiguration.MasterDtype)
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
