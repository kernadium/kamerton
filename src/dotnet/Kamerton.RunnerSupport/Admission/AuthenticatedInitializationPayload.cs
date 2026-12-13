using System.Text;
using System.Text.Json;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.RunnerSupport.Initialization;

namespace Kamerton.RunnerSupport.Admission;

/// <summary>Authenticated initialization input joined to canonical configuration bytes and digest.</summary>
internal sealed record AuthenticatedInitializationPayload(
    AuthenticatedInitializationInput InitializationInput,
    byte[] CanonicalConfigurationBytes,
    string ConfigurationSha256
)
{
    internal static AuthenticatedInitializationPayload Authenticate(
        JsonElement configuration,
        byte[] inputBytes,
        ArtifactReference inputReference
    )
    {
        AuthenticatedInitializationInput input = InitializationDocument.Parse(inputBytes, inputReference);
        byte[] canonicalBytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(configuration.GetRawText()));
        string configurationSha256 = ConfigurationCodec.ComputeSha256(canonicalBytes);
        return new AuthenticatedInitializationPayload(input, canonicalBytes, configurationSha256);
    }
}
