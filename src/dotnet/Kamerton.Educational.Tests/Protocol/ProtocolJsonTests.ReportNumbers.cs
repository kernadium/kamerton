using System;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Protocol;

public sealed partial class ProtocolJsonTests
{
    /// <summary>
    /// Engine-emitted finite binary64 values retain their bits even when canonical spelling is an unsafe request
    /// integer.
    /// </summary>
    /// <param name="loss">
    /// One finite report value at the request-integer boundary or inside the integer-spelling interval.
    /// </param>
    [Theory]
    [InlineData(9007199254740992D, Label = "two-to-53")]
    [InlineData(100000000000000000000D, Label = "large-integer-spelling")]
    public void ShouldPublishAndReadFiniteReportLossWhenCanonicalSpellingExceedsRequestIntegerDomain(double loss)
    {
        // Given: A typed train report with an actual binary64 loss and the closed numerical producer provenance shape.
        ExecutionConfiguration execution = CreateExecution();
        JsonElement provenance = ProtocolJson.SerializeReportValue(
            new
            {
                snapshots = Array.Empty<object>(),
                train_steps = new[] { new { loss } },
                selftest = (object?)null,
                update_evidence = (object?)null,
                source_state_configuration_sha256 = (object?)null,
            }
        );
        EngineReport report = new(
            ProtocolConstants.ContractId,
            "large-loss",
            new string('0', 64),
            "train",
            ProtocolConstants.SuccessStatus,
            0,
            execution,
            execution,
            [],
            [],
            null,
            null,
            null,
            provenance
        );

        // When: Publication uses the report-number domain and the existing numerical producer reader consumes those
        // exact bytes.
        byte[] published = ProtocolJson.SerializeReport(report);
        EngineReport read = AuthenticatedProducerReport.Read(published);
        double observed = read.Provenance.GetProperty("train_steps")[0].GetProperty("loss").GetDouble();

        // Then: Large finite numerical evidence survives bit-exactly without widening ordinary request
        // canonicalization.
        Assert.Equal(BitConverter.DoubleToUInt64Bits(loss), BitConverter.DoubleToUInt64Bits(observed));
        Assert.Equal(published, ProtocolJson.CanonicalizeNumericalArtifact(published));
        Assert.Throws<JsonException>(() => ProtocolJson.Canonicalize(published));
    }
}
