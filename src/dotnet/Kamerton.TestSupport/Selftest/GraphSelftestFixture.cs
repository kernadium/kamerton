using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.TestSupport.Selftest;

/// <summary>Acquires the common case1a fixture without invoking either engine.</summary>
internal static class GraphSelftestFixture
{
    /// <summary>Returns the authenticated manifest digest and a defensive byte copy for the selected dtype.</summary>
    internal static (string Digest, byte[] Bytes) ReadCase1a(bool bfloat16)
    {
        RetainedSelftestArtifact manifest = SelftestFixtureInventory.Current.ReadCaseManifest(
            "1a",
            bfloat16 ? "bf16" : "fp32"
        );
        return (manifest.Identity.Sha256, manifest.CopyBytes());
    }
}
