namespace Kamerton.Contracts.V1.Configuration;

/// <summary>
/// The values of an authenticated configuration that the shared checks read; each engine admits and keeps its own.
/// </summary>
internal interface IAdmittedConfiguration
{
    string ConfigurationSha256 { get; }
    ModelConfiguration ModelConfiguration { get; }
    WorkloadConfiguration? WorkloadConfiguration { get; }
    OptimizerConfiguration? OptimizerConfiguration { get; }
}
