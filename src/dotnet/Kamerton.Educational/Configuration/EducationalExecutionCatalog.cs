namespace Kamerton.Educational.Configuration;

/// <summary>Closed execution identities and capability policy for the educational engine.</summary>
internal static class EducationalExecutionCatalog
{
    internal const string ProviderId = "project_owned_scalar";

    internal const string Fp32DiagnosticConfigurationId = "dotnet_educational_cpu_scalar_fp32";

    internal const string Bfloat16ConformanceConfigurationId = "dotnet_educational_cpu_scalar_bf16";

    internal const bool Fp32EarnsBfloat16ConformanceCredit = false;
}
