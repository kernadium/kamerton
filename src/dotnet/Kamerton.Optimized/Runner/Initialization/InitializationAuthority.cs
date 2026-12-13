using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.RunnerSupport.Admission;

namespace Kamerton.Optimized.Runner.Initialization;

/// <summary>Joins the ordinary authenticated seed to the exact admitted request configuration.</summary>
internal sealed class InitializationAuthority
{
    private InitializationAuthority(
        ConfigurationRecord configuration,
        AuthenticatedInitializationInput initializationInput,
        string configurationSha256
    )
    {
        Configuration = configuration;
        InitializationInput = initializationInput;
        ConfigurationSha256 = configurationSha256;
    }

    internal ConfigurationRecord Configuration { get; }
    internal AuthenticatedInitializationInput InitializationInput { get; }
    internal string ConfigurationSha256 { get; }

    internal static InitializationAuthority Admit(
        JsonElement configuration,
        byte[] inputBytes,
        ArtifactReference inputReference
    )
    {
        AuthenticatedInitializationPayload payload = AuthenticatedInitializationPayload.Authenticate(
            configuration,
            inputBytes,
            inputReference
        );
        ConfigurationCandidate candidate = ConfigurationCodec.Parse(
            payload.CanonicalConfigurationBytes,
            payload.CanonicalConfigurationBytes.Length,
            payload.ConfigurationSha256
        );
        ConfigurationRecord admitted = ConfigurationValidator.Validate(candidate);
        return admitted.WorkloadConfiguration is null
            ? new InitializationAuthority(admitted, payload.InitializationInput, payload.ConfigurationSha256)
            : throw new ConfigurationValidationException("Initialization requires null workload configuration.");
    }
}
