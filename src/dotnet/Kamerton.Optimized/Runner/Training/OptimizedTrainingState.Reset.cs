using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using NeuronResetRequestAuthentication = Kamerton.OptimizerSupport.Reset.NeuronResetRequestAuthentication<
    Kamerton.Contracts.Configuration.ParameterShapePlan,
    Kamerton.Optimized.Optimizer.State.OptimizerState,
    Kamerton.Optimized.Optimizer.Reset.NeuronResetRequest,
    Kamerton.Optimized.Optimizer.State.OptimizerStatePolicy
>;

namespace Kamerton.Optimized.Runner.Training;

/// <content>Neuron resets on the resident training state: requests, candidates and their adoption.</content>
internal sealed partial class OptimizedTrainingState<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal NeuronResetCandidate Reset(NeuronResetRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        // Production composition uses dotnet_optimized's observed math route, never a test-supplied sampler.
        return Reset(
            request,
            new NeuronResetMaterialProvider(
                configuration,
                snapshot.InitializationRecord,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
            )
        );
    }

    internal NeuronResetCandidate Reset(NeuronResetRequest request, INeuronResetMaterialProvider materialProvider)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(materialProvider);
        lock (operationLock)
        {
            RequireNoResetInProgress();
            resetInProgress = true;
            try
            {
                (NeuronResetCandidate candidate, OptimizedTrainingSnapshot<TStorage> next) = PrepareReset(
                    request,
                    materialProvider
                );
                Adopt(next);
                return candidate;
            }
            finally
            {
                resetInProgress = false;
            }
        }
    }

    /// <summary>
    /// Builds current reset authority and prepares the native result before adopting the reset generation.
    /// </summary>
    internal OptimizedExecutionSnapshot ResetNeurons(
        IReadOnlyList<NeuronCoordinate> selectedCoordinates,
        string actionIdentitySha256,
        string? policyIdentitySha256
    )
    {
        ArgumentNullException.ThrowIfNull(selectedCoordinates);
        ArgumentNullException.ThrowIfNull(actionIdentitySha256);
        lock (operationLock)
        {
            RequireNoResetInProgress();
            resetInProgress = true;
            try
            {
                NeuronResetRequest request = CreateResetRequest(
                    selectedCoordinates,
                    actionIdentitySha256,
                    policyIdentitySha256
                );
                NeuronResetMaterialProvider provider = new(
                    configuration,
                    snapshot.InitializationRecord,
                    StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
                );
                (_, OptimizedTrainingSnapshot<TStorage> next) = PrepareReset(request, provider);
                OptimizedExecutionSnapshot result = new(
                    next.Parameters,
                    next.OptimizerState.CohortAges.UpdateCount,
                    snapshot.SourceConfigurationSha256
                );
                Adopt(next);
                return result;
            }
            finally
            {
                resetInProgress = false;
            }
        }
    }

    private NeuronResetRequest CreateResetRequest(
        IReadOnlyList<NeuronCoordinate> selectedCoordinates,
        string actionIdentitySha256,
        string? policyIdentitySha256
    )
    {
        byte[] ledgerPayload = NeuronResetGenerationLedgerCodec.Encode(parameterPlan, snapshot.GenerationLedger);
        return new NeuronResetRequest(
            new OptimizerParameterSourceAdapter(snapshot.Parameters),
            snapshot.OptimizerState,
            NeuronResetMaterialContract.ConfigurationIdentity,
            configurationSha256,
            OptimizerParameterGenerationId.Parse(snapshot.Parameters.ParameterGenerationId.Value),
            ParameterSeedIdentity,
            selectedCoordinates,
            ledgerPayload,
            NeuronResetGenerationLedgerCodec.Hash(ledgerPayload),
            snapshot.GenerationLedger.InitializationEventIdentitySha256,
            actionIdentitySha256,
            policyIdentitySha256,
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }

    private (NeuronResetCandidate Candidate, OptimizedTrainingSnapshot<TStorage> Snapshot) PrepareReset(
        NeuronResetRequest request,
        INeuronResetMaterialProvider materialProvider
    )
    {
        RequireCurrentResetRequest(request);
        using OptimizerParameterUpdateTransactionAdapter transaction = new(snapshot.Parameters);
        NeuronResetCandidate candidate = NeuronResetOperation.Apply(
            parameterPlan,
            optimizerConfiguration,
            configurationSha256,
            request,
            materialProvider,
            transaction
        );
        if (candidate.ParameterSource is not OptimizerParameterSourceAdapter source)
        {
            throw new OptimizerException("Reset candidate did not retain its runner parameter owner.");
        }

        // Authenticate constructs the next typed graph, including persistent BF16 storage, before adoption.
        return (
            candidate,
            Authenticate(
                source.Registry,
                candidate.OptimizerState,
                snapshot.InitializationRecord,
                configurationSha256,
                candidate.GenerationLedger,
                candidate.ResetEvent
            )
        );
    }

    private string ParameterSeedIdentity => snapshot.InitializationRecord.ParameterSeed;

    private void RequireCurrentResetRequest(NeuronResetRequest request)
    {
        if (
            request.ParameterSource is not OptimizerParameterSourceAdapter source
            || !ReferenceEquals(source.Registry, snapshot.Parameters)
            || !ReferenceEquals(request.OptimizerState, snapshot.OptimizerState)
        )
        {
            // Content hashes can remain unchanged after an all-frozen update; ownership cannot.
            throw new OptimizerException("Reset request does not own the current training snapshot.");
        }

        if (
            !string.Equals(ParameterSeedIdentity, request.Authority.ParameterSeedIdentity, StringComparison.Ordinal)
            || !snapshot.GenerationLedger.Equals(
                NeuronResetRequestAuthentication.AuthenticateLedger(parameterPlan, request)
            )
        )
        {
            throw new OptimizerException(
                "Reset request seed or generation ledger differs from current training state."
            );
        }
    }

    private void RequireNoResetInProgress()
    {
        if (resetInProgress)
        {
            throw new OptimizerException("A reset material provider cannot reenter training-state mutation.");
        }
    }
}
