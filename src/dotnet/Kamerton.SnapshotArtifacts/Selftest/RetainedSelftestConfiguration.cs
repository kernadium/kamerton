using Kamerton.Contracts.Configuration;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>
/// The configuration a retained selftest case carries, admitted by this engine's configuration codec.
/// </summary>
internal static class RetainedSelftestConfiguration
{
    internal static ConfigurationRecord Read(RetainedSelftestCase fixture)
    {
        RetainedSelftestArtifact config = fixture.ReadArtifact(
            "configuration",
            AdmittedConfiguration.ContractId,
            "application/json"
        );
        return ConfigurationCodec.ParseAndValidate(
            config.CopyBytes(),
            checked((int)config.ByteCount),
            config.Identity.Sha256
        );
    }
}
