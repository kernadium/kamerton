using System.Text;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Stored compatibility parsing retains the persisted-error classification.</summary>
public sealed class OptimizerStateProjectionRefusalTests
{
    /// <summary>
    /// A reauthenticated descriptor cannot turn malformed stored compatibility into a request refusal.
    /// </summary>
    [Theory]
    [InlineData("master_dtype", Label = "unsupported-master")]
    [InlineData("optimizer_state_codec_id", Label = "unsupported-codec")]
    [InlineData("projection_name", Label = "unsupported-projection")]
    [InlineData("beta_one", Label = "wrong-beta-type")]
    [InlineData("extra", Label = "unknown-field")]
    public void ShouldClassifyPersistedProjectionFailureWhenOuterIdentityIsReauthenticated(string field)
    {
        // Given: A closed projection with one malformed field and freshly authenticated containing identities.
        JsonObject descriptor = JsonNode
            .Parse(
                OptimizerStateArtifactCodec.Encode(
                    new OptimizerStateArtifact(
                        new string('a', 64),
                        OptimizerStateArtifactTestData.Compatibility(OptimizerVariant.AdamW32),
                        OptimizerVariant.AdamW32,
                        new string('b', 64),
                        new PayloadIdentity(1234, new string('c', 64)),
                        new PayloadIdentity(321, new string('d', 64))
                    )
                )
            )!
            .AsObject();
        JsonObject projection = descriptor["optimizer_state_compatibility"]!.AsObject();
        projection[field] = "unsupported";
        byte[] projectionBytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(projection.ToJsonString()));
        descriptor["optimizer_state_compatibility_sha256"] = InitializationRecordCodec.ComputeSha256(projectionBytes);
        byte[] payload = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(descriptor.ToJsonString()));

        // When: Stored descriptor decoding reaches the malformed compatibility projection.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Decode(
                payload,
                (ulong)payload.Length,
                OptimizerStateArtifactCodec.Hash(payload)
            )
        );

        // Then: The malformed saved value retains the persisted-error classification, not a live binding refusal.
        Assert.NotNull(error.InnerException);
    }
}
