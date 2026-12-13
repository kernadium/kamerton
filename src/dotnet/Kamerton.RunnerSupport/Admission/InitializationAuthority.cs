using System.Text.Json;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.RunnerSupport.Admission;

/// <summary>Joins the ordinary authenticated seed to the exact admitted request configuration.</summary>
internal sealed class InitializationAuthority
{
    private InitializationAuthority(
        AdmittedConfiguration configuration,
        AuthenticatedInitializationInput initializationInput,
        string configurationSha256
    )
    {
        Configuration = configuration;
        InitializationInput = initializationInput;
        ConfigurationSha256 = configurationSha256;
    }

    internal AdmittedConfiguration Configuration { get; }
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
        AdmittedConfiguration admitted = AdmittedConfiguration.Admit(
            payload.CanonicalConfigurationBytes,
            payload.CanonicalConfigurationBytes.Length,
            payload.ConfigurationSha256
        );
        return admitted.WorkloadConfiguration is null
            ? new InitializationAuthority(admitted, payload.InitializationInput, payload.ConfigurationSha256)
            : throw new ConfigurationException("Initialization requires null workload configuration.");
    }
}
