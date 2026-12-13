using System;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>Authenticates external authorities and ledger bytes for one reset request.</summary>
internal static class NeuronResetRequestAuthentication<TPlan, TState, TRequest, TPolicy>
    where TPlan : class
    where TState : class
    where TRequest : class, INeuronResetRequest<TState>
    where TPolicy : struct, INeuronResetGenerationLedgerPolicy<TPlan>
{
    internal static void AuthenticateAuthorities(string configurationSha256, TRequest request)
    {
        ArgumentNullException.ThrowIfNull(configurationSha256);
        ArgumentNullException.ThrowIfNull(request);
        NeuronResetRequestAuthorityAuthentication.Authenticate(configurationSha256, request.Authority);
    }

    internal static NeuronResetGenerationLedger<TPlan, TPolicy> AuthenticateLedger(
        TPlan parameterPlan,
        TRequest request
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(request);
        string ledgerSha256 = NeuronResetEventContract.RequireSha256(
            request.Authority.GenerationLedgerSha256,
            "Reset generation ledger"
        );
        RequireMatchingDigest(
            ledgerSha256,
            NeuronResetGenerationLedgerCodec<TPlan, TPolicy>.Hash(request.Authority.GenerationLedgerPayload),
            "Reset generation ledger"
        );
        NeuronResetGenerationLedger<TPlan, TPolicy> ledger = NeuronResetGenerationLedgerCodec<TPlan, TPolicy>.Decode(
            parameterPlan,
            request.Authority.GenerationLedgerPayload
        );
        return string.Equals(
            ledger.InitializationEventIdentitySha256,
            request.Authority.InitializationEventIdentitySha256,
            StringComparison.Ordinal
        )
            ? ledger
            : throw new OptimizerException("Reset generation-ledger initialization lineage mismatch.");
    }

    private static void RequireMatchingDigest(string expected, string observed, string role)
    {
        string expectedSha256 = NeuronResetEventContract.RequireSha256(expected, role);
        string observedSha256 = NeuronResetEventContract.RequireSha256(observed, role);
        if (
            !CryptographicOperations.FixedTimeEquals(
                Convert.FromHexString(expectedSha256),
                Convert.FromHexString(observedSha256)
            )
        )
        {
            throw new OptimizerException($"{role} SHA-256 mismatch.");
        }
    }
}
