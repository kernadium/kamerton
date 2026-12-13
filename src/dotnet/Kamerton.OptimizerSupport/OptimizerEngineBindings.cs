using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport;

/// <summary>
/// What an engine plugs into the shared optimizer-state, persistence, ledger and neuron-reset
/// types, in one place: the type arguments below name the engine's own types, grouped by concern.
/// Every policy step that only hands over to one of those types is implemented here once, so an
/// engine's policy struct implements this interface and writes only the rules in which the engines
/// differ: the update-cohort count, the moment storage kind, the payload construction and the
/// neuron-reset-ledger advance. No arithmetic happens here.
/// </summary>
/// <typeparam name="TPlan">State: the parameter-shape plan, which also gives its model configuration.</typeparam>
/// <typeparam name="TDescriptor">State: one parameter's shape descriptor in the plan.</typeparam>
/// <typeparam name="TPayload">State: the optimizer-state payload of every parameter's moments.</typeparam>
/// <typeparam name="TState">State: the authenticated optimizer state, which also builds itself.</typeparam>
/// <typeparam name="TInventory">Parameters: the authenticated parameter inventory and its generation.</typeparam>
/// <typeparam name="TLayout">Parameters: the admitted update-cohort layout and its neuron ordinals.</typeparam>
/// <typeparam name="TRequest">Reset: one reset request with its live state and parameter source.</typeparam>
/// <typeparam name="TEventBinding">Reset: the post-generation binding of a reset event.</typeparam>
/// <typeparam name="TMaterial">Reset: the selection walk and slice decoding of reset material.</typeparam>
/// <typeparam name="TCandidateCompletion">Reset: the completion of a candidate from decoded slices.</typeparam>
/// <typeparam name="TPolicy">The engine's policy struct itself.</typeparam>
internal interface IOptimizerEngineBindings<
    TPlan,
    TDescriptor,
    TPayload,
    TState,
    TInventory,
    TLayout,
    TRequest,
    TEventBinding,
    TMaterial,
    TCandidateCompletion,
    TPolicy
>
    : IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>,
        INeuronResetOperationPolicy<TPlan, TDescriptor, TPayload, TState, TRequest, TLayout, TInventory, TPolicy>
    where TPlan : class, IReadOnlyList<TDescriptor>, IParameterPlan
    where TDescriptor : class, IParameterShape
    where TPayload : class, IReadOnlyList<OptimizerParameterMomentState>
    where TState : class, IOptimizerStateContents<TPayload>, IOptimizerEngineState<TPayload, TState>
    where TInventory : class, IOptimizerEngineInventory<TPlan, TInventory>
    where TLayout : class, IOptimizerEngineCohortLayout<TPlan, TLayout>
    where TRequest : class, INeuronResetRequest<TState>
    where TEventBinding : INeuronResetEngineEventBinding
    where TMaterial : INeuronResetEngineMaterial<TPlan, TLayout>
    where TCandidateCompletion : INeuronResetEngineCandidateCompletion<
            TPlan,
            TState,
            TRequest,
            TLayout,
            TInventory,
            TPolicy
        >
    where TPolicy : struct,
        IOptimizerEngineBindings<
            TPlan,
            TDescriptor,
            TPayload,
            TState,
            TInventory,
            TLayout,
            TRequest,
            TEventBinding,
            TMaterial,
            TCandidateCompletion,
            TPolicy
        >
{
    static TState IOptimizerStatePolicy<TPlan, TDescriptor, TPayload, TState>.CreateAuthenticatedState(
        TPayload payload,
        UpdateCohortAgeState cohortAges,
        OptimizerParameterGenerationId parameterGenerationId
    )
    {
        return TState.CreateAuthenticated(payload, cohortAges, parameterGenerationId);
    }

    static ModelConfiguration IOptimizerStatePersistencePolicy<TPlan, TDescriptor, TPayload, TState>.DescribeModel(
        TPlan parameterPlan
    )
    {
        return parameterPlan.ModelConfiguration;
    }

    static OptimizerParameterGenerationId IOptimizerStatePersistencePolicy<
        TPlan,
        TDescriptor,
        TPayload,
        TState
    >.AuthenticateParameters(TPlan parameterPlan, IOptimizerParameterSource parameterSource)
    {
        return TInventory.Authenticate(parameterPlan, parameterSource).GenerationId;
    }

    static NeuronBounds INeuronResetGenerationLedgerPolicy<TPlan>.DescribeNeuronBounds(TPlan parameterPlan)
    {
        TLayout layout = TLayout.Create(parameterPlan);
        // The plan's intermediate width comes from ModelConfiguration's int value, so it fits int.
        return new NeuronBounds(layout.BlockCount, checked((int)layout.IntermediateWidth));
    }

    static TLayout INeuronResetCandidatePolicy<TPlan, TLayout>.CreateCohortLayout(TPlan parameterPlan)
    {
        return TLayout.Create(parameterPlan);
    }

    static ulong INeuronResetCandidatePolicy<TPlan, TLayout>.GetIntermediateCohortOrdinal(
        TLayout layout,
        int blockNumber,
        ulong intermediateIndex
    )
    {
        return layout.GetIntermediateCohortOrdinal(blockNumber, intermediateIndex);
    }

    static NeuronResetEvent INeuronResetCandidatePolicy<TPlan, TLayout>.BindPostGeneration(NeuronResetEvent resetEvent)
    {
        return TEventBinding.BindPostGeneration(resetEvent);
    }

    static TInventory INeuronResetOperationPolicy<
        TPlan,
        TDescriptor,
        TPayload,
        TState,
        TRequest,
        TLayout,
        TInventory,
        TPolicy
    >.AuthenticateParameterInventory(TPlan parameterPlan, IOptimizerParameterSource parameterSource)
    {
        return TInventory.Authenticate(parameterPlan, parameterSource);
    }

    static OptimizerParameterGenerationId INeuronResetOperationPolicy<
        TPlan,
        TDescriptor,
        TPayload,
        TState,
        TRequest,
        TLayout,
        TInventory,
        TPolicy
    >.DescribeInventoryGeneration(TInventory inventory)
    {
        return inventory.GenerationId;
    }

    static void INeuronResetOperationPolicy<
        TPlan,
        TDescriptor,
        TPayload,
        TState,
        TRequest,
        TLayout,
        TInventory,
        TPolicy
    >.AuthenticateMaterialRequest(
        TPlan parameterPlan,
        OptimizerParameterGenerationId currentParameterGenerationId,
        NeuronResetMaterialRequest materialRequest
    )
    {
        NeuronResetMaterialRequestAuthentication<TPlan, TLayout, TMaterial>.Authenticate(
            parameterPlan,
            currentParameterGenerationId,
            materialRequest
        );
    }

    static NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy> INeuronResetOperationPolicy<
        TPlan,
        TDescriptor,
        TPayload,
        TState,
        TRequest,
        TLayout,
        TInventory,
        TPolicy
    >.CompleteCandidate(
        TPlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        TRequest request,
        TInventory currentParameters,
        TState currentState,
        NeuronResetGenerationLedger<TPlan, TPolicy> advancedLedger,
        NeuronResetMaterialRequest materialRequest,
        NeuronResetMaterialResult materialResult,
        IOptimizerParameterUpdateTransaction parameterTransaction
    )
    {
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices = AuthenticatedNeuronResetSlice.Authentication<
            TPlan,
            TLayout,
            TMaterial
        >.AuthenticateAndDecodeResult(parameterPlan, currentParameters.GenerationId, materialRequest, materialResult);
        return TCandidateCompletion.Build(
            parameterPlan,
            optimizerConfiguration,
            request,
            currentParameters,
            currentState,
            advancedLedger,
            slices,
            parameterTransaction
        );
    }
}
