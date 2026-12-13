using System;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>One immutable complete reset candidate ready for a single runner adoption.</summary>
internal sealed class NeuronResetCandidate<TPlan, TState, TRequest, TLayout, TPolicy>
    where TPlan : class
    where TState : class, IOptimizerStateAuthority
    where TRequest : class, INeuronResetRequest<TState>
    where TLayout : class
    where TPolicy : struct, INeuronResetCandidatePolicy<TPlan, TLayout>
{
    private readonly byte[] eventPayload;
    private readonly byte[] generationLedgerPayload;

    internal NeuronResetCandidate(
        TPlan parameterPlan,
        TRequest request,
        IOptimizerParameterSource parameterSource,
        TState optimizerState,
        NeuronResetGenerationLedger<TPlan, TPolicy> generationLedger,
        ReadOnlySpan<byte> generationLedgerPayload,
        string generationLedgerSha256,
        NeuronResetEvent resetEvent,
        ReadOnlySpan<byte> eventPayload,
        string eventSha256
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(request);
        ParameterSource = parameterSource ?? throw new OptimizerException("Next parameter source is missing.");
        OptimizerState = optimizerState ?? throw new OptimizerException("Next optimizer state is missing.");
        GenerationLedger = generationLedger ?? throw new OptimizerException("Next reset generation ledger is missing.");
        this.generationLedgerPayload = generationLedgerPayload.ToArray();
        GenerationLedgerSha256 = NeuronResetEventContract.RequireSha256(
            generationLedgerSha256,
            "Next reset generation ledger"
        );
        ResetEvent = resetEvent ?? throw new OptimizerException("Neuron-reset event is missing.");
        this.eventPayload = eventPayload.ToArray();
        EventSha256 = NeuronResetEventContract.RequireSha256(eventSha256, "Neuron-reset event");
        RequireArtifactBindings(parameterPlan, request);
        RequireCompositeBindings(parameterPlan, request);
    }

    internal ReadOnlySpan<byte> EventPayload => eventPayload;

    internal string EventSha256 { get; }

    internal NeuronResetGenerationLedger<TPlan, TPolicy> GenerationLedger { get; }

    internal ReadOnlySpan<byte> GenerationLedgerPayload => generationLedgerPayload;

    internal string GenerationLedgerSha256 { get; }

    internal TState OptimizerState { get; }

    internal IOptimizerParameterSource ParameterSource { get; }

    internal NeuronResetEvent ResetEvent { get; }

    private void RequireArtifactBindings(TPlan parameterPlan, TRequest request)
    {
        string authenticatedPriorDigest = NeuronResetGenerationLedgerCodec<TPlan, TPolicy>.Hash(
            request.Authority.GenerationLedgerPayload
        );
        if (
            !string.Equals(authenticatedPriorDigest, request.Authority.GenerationLedgerSha256, StringComparison.Ordinal)
        )
        {
            throw new OptimizerException("Reset candidate ledger value, bytes, and SHA-256 disagree.");
        }

        NeuronResetGenerationLedger<TPlan, TPolicy> priorLedger = NeuronResetGenerationLedgerCodec<
            TPlan,
            TPolicy
        >.Decode(parameterPlan, request.Authority.GenerationLedgerPayload);
        NeuronResetGenerationLedger<TPlan, TPolicy> advancedLedger = priorLedger.Advance(
            parameterPlan,
            request.Authority.SelectedCoordinates
        );
        if (!GenerationLedger.Equals(advancedLedger))
        {
            throw new OptimizerException("Reset candidate ledger value, bytes, and SHA-256 disagree.");
        }

        byte[] canonicalLedger = NeuronResetGenerationLedgerCodec<TPlan, TPolicy>.Encode(
            parameterPlan,
            GenerationLedger
        );
        string candidateLedgerDigest = NeuronResetGenerationLedgerCodec<TPlan, TPolicy>.Hash(generationLedgerPayload);
        if (
            !generationLedgerPayload.AsSpan().SequenceEqual(canonicalLedger)
            || !string.Equals(candidateLedgerDigest, GenerationLedgerSha256, StringComparison.Ordinal)
        )
        {
            throw new OptimizerException("Reset candidate ledger value, bytes, and SHA-256 disagree.");
        }

        byte[] canonicalEvent = NeuronResetEventCodec.Encode(ResetEvent);
        string candidateEventDigest = NeuronResetEventCodec.Hash(eventPayload);
        if (
            !eventPayload.AsSpan().SequenceEqual(canonicalEvent)
            || !string.Equals(candidateEventDigest, EventSha256, StringComparison.Ordinal)
        )
        {
            throw new OptimizerException("Reset candidate event value, bytes, and SHA-256 disagree.");
        }
    }

    private void RequireCompositeBindings(TPlan parameterPlan, TRequest request)
    {
        RequirePostGenerationBinding();
        RequireGenerationAndLedgerBindings(request);
        RequireProvenanceBindings(request);
        RequireSelectedSliceBindings(parameterPlan, request);
    }

    private void RequirePostGenerationBinding()
    {
        if (TPolicy.BindPostGeneration(ResetEvent).PostParameterGenerationId != ResetEvent.PostParameterGenerationId)
        {
            throw new OptimizerException("Reset event does not bind its acyclic post-generation projection.");
        }
    }

    private void RequireGenerationAndLedgerBindings(TRequest request)
    {
        OptimizerParameterGenerationId generation = ParameterSource.GenerationId
            ?? throw new OptimizerException("Next parameter generation identity is missing.");
        if (
            !generation.Equals(OptimizerState.ParameterGenerationId)
            || OptimizerState.OptimizerVariant != ResetEvent.OptimizerVariant
            || request.OptimizerState.OptimizerVariant != ResetEvent.OptimizerVariant
            || !string.Equals(generation.Value, ResetEvent.PostParameterGenerationId, StringComparison.Ordinal)
            || !string.Equals(
                GenerationLedgerSha256,
                ResetEvent.PostNeuronResetGenerationLedgerSha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                request.Authority.CurrentParameterGenerationId.Value,
                ResetEvent.PreParameterGenerationId,
                StringComparison.Ordinal
            )
            || !string.Equals(
                request.Authority.GenerationLedgerSha256,
                ResetEvent.PreNeuronResetGenerationLedgerSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Reset candidate parameter, state, ledger, and event identities disagree.");
        }
    }

    private void RequireProvenanceBindings(TRequest request)
    {
        if (
            !string.Equals(
                GenerationLedger.InitializationEventIdentitySha256,
                ResetEvent.InitializationEventIdentitySha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                request.Authority.InitializationEventIdentitySha256,
                ResetEvent.InitializationEventIdentitySha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                request.Authority.ActionIdentitySha256,
                ResetEvent.ActionIdentitySha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                request.Authority.PolicyIdentitySha256,
                ResetEvent.PolicyIdentitySha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                request.Authority.ParameterSeedIdentity,
                ResetEvent.ParameterSeed,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Reset candidate ledger, request, and event provenance disagree.");
        }
    }

    private void RequireSelectedSliceBindings(TPlan parameterPlan, TRequest request)
    {
        if (ResetEvent.SelectedSlices.Count != request.Authority.SelectedCoordinates.Count)
        {
            throw new OptimizerException("Reset candidate selected-slice inventory disagrees with its request.");
        }

        TLayout layout = TPolicy.CreateCohortLayout(parameterPlan);
        for (int index = 0; index < ResetEvent.SelectedSlices.Count; index++)
        {
            NeuronResetEventSlice slice = ResetEvent.SelectedSlices[index];
            NeuronCoordinate coordinate = request.Authority.SelectedCoordinates[index];
            if (coordinate.BlockNumber != slice.BlockNumber || coordinate.IntermediateIndex != slice.IntermediateIndex)
            {
                throw new OptimizerException(
                    "Reset candidate event slice disagrees with its request, plan, or ledger."
                );
            }

            ulong expectedOrdinal;
            try
            {
                expectedOrdinal = TPolicy.GetIntermediateCohortOrdinal(
                    layout,
                    coordinate.BlockNumber,
                    checked((ulong)coordinate.IntermediateIndex)
                );
            }
            catch (Exception error) when (error is ArgumentOutOfRangeException or OverflowException)
            {
                throw new OptimizerException("Reset candidate event slice is outside the parameter plan.", error);
            }

            int expectedGeneration = GenerationLedger.GetGenerationOrZero(coordinate);
            if (
                slice.UpdateCohortOrdinal != expectedOrdinal
                || expectedGeneration == 0
                || expectedGeneration != slice.NeuronResetGeneration
            )
            {
                throw new OptimizerException(
                    "Reset candidate event slice disagrees with its request, plan, or ledger."
                );
            }
        }
    }
}
