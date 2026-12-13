using System;
using System.Security.Cryptography;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Authenticates the scalar fields of an already-formed reset authority.</summary>
internal static class NeuronResetRequestAuthorityAuthentication
{
    internal static void Authenticate(string configurationSha256, NeuronResetRequestAuthority authority)
    {
        ArgumentNullException.ThrowIfNull(configurationSha256);
        ArgumentNullException.ThrowIfNull(authority);
        if (
            !string.Equals(
                authority.ConfigurationIdentity,
                NeuronResetMaterialContract.ConfigurationIdentity,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Reset request configuration identity mismatch.");
        }

        RequireMatchingSha256(configurationSha256, authority.ConfigurationSha256, "Reset configuration");
        _ = NeuronResetEventContract.RequireParameterSeed(authority.ParameterSeedIdentity);
        _ = NeuronResetEventContract.RequireSha256(
            authority.InitializationEventIdentitySha256,
            "Reset initialization-event identity"
        );
        _ = NeuronResetEventContract.RequireSha256(authority.ActionIdentitySha256, "Reset action identity");
        _ = authority.PolicyIdentitySha256 is null
            ? null
            : NeuronResetEventContract.RequireSha256(authority.PolicyIdentitySha256, "Reset policy identity");

        if (
            !string.Equals(
                authority.PrngSemanticsId,
                NeuronResetMaterialContract.PrngSemanticsId,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Reset request PRNG authority mismatch.");
        }
    }

    private static void RequireMatchingSha256(string expected, string observed, string role)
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

/// <summary>Authenticates only scalar authority fields of a reset-material request.</summary>
internal static class NeuronResetMaterialRequestAuthorityAuthentication
{
    internal static void AuthenticateScalars(
        OptimizerParameterGenerationId currentParameterGenerationId,
        NeuronResetMaterialRequest request
    )
    {
        ArgumentNullException.ThrowIfNull(currentParameterGenerationId);
        ArgumentNullException.ThrowIfNull(request);
        if (
            !string.Equals(
                request.ConfigurationIdentity,
                NeuronResetMaterialContract.ConfigurationIdentity,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Reset request configuration identity mismatch.");
        }

        _ = OptimizerStateArtifactCodec.RequireSha256(request.ConfigurationSha256, "Reset configuration");
        if (
            !CryptographicOperations.FixedTimeEquals(
                Convert.FromHexString(currentParameterGenerationId.Value),
                Convert.FromHexString(request.CurrentParameterGenerationId.Value)
            )
        )
        {
            throw new OptimizerException("Reset request parameter generation mismatch.");
        }

        if (request.ParameterSeedIdentity.Length == 0)
        {
            throw new OptimizerException("Reset parameter-seed identity must be nonempty.");
        }

        _ = OptimizerStateArtifactCodec.RequireSha256(
            request.InitializationLineageIdentitySha256,
            "Reset initialization lineage"
        );
        if (
            !string.Equals(
                request.PrngSemanticsId,
                NeuronResetMaterialContract.PrngSemanticsId,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Reset request PRNG semantics mismatch.");
        }
    }
}
