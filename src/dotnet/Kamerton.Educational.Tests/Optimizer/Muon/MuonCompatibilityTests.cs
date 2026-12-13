using System;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Tests.Executions;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Exact OPT-STATE-001 maxima and ordered live-versus-persisted continuation identity.</summary>
public sealed class MuonCompatibilityTests
{
    /// <summary>
    /// The exact ordered identity reports beta before momentum and variant before branch-only fields.
    /// </summary>
    [Fact]
    public void ShouldReportTheFirstIdentityDifferenceWhenMultipleContinuationFieldsChange()
    {
        // Given: one Muon32 projection and live projections with distinct recurrence or storage semantics.
        ModelConfiguration model = MuonTestContext.Plan().ModelConfiguration;
        OptimizerStateCompatibility persisted = OptimizerStateCompatibility.Derive(
            model,
            MuonTestContext.Configuration(OptimizerVariant.MuonHybrid32),
            "fp32"
        );
        OptimizerConfiguration changed = new(
            OptimizerVariant.MuonHybrid32,
            0.01,
            0.8,
            0.99,
            1e-8,
            0.1,
            new OptimizerVariantPayload(),
            0.25
        );
        // When: ordered admission encounters two changed scalar fields or a changed variant.
        OptimizerConfigurationException scalar = Assert.Throws<OptimizerConfigurationException>(() =>
            persisted.RequireCompatible(OptimizerStateCompatibility.Derive(model, changed, "fp32"))
        );
        OptimizerConfigurationException branch = Assert.Throws<OptimizerConfigurationException>(() =>
            persisted.RequireCompatible(
                OptimizerStateCompatibility.Derive(
                    model,
                    MuonTestContext.Configuration(OptimizerVariant.MuonHybridBlockwise8Bit),
                    "fp32"
                )
            )
        );
        // Then: the first exact field wins and comparison never probes absent fields in another branch.
        Assert.Equal("beta_one", scalar.ParamName);
        Assert.Equal("optimizer_variant", branch.ParamName);
    }

    /// <summary>Branch selection cannot escape the public typed refusal on malformed projection objects.</summary>
    [Fact]
    public void ShouldRefuseWithTheTypedConfigurationErrorWhenTheProjectionHasNoVariant()
    {
        // Given: a strict JSON object without the branch discriminator.
        using JsonDocument missing = JsonDocument.Parse("{}");
        // When: the closed projection parser attempts variant dispatch before field admission.
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            OptimizerStateCompatibility.Parse(missing.RootElement, new string('f', 64))
        );
        // Then: no KeyNotFoundException or partially typed compatibility escapes.
        Assert.Contains("variant", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Each new branch attains its exact bound and rejects the adjacent byte.</summary>
    [Theory]
    [InlineData(
        (int)OptimizerVariant.MuonHybrid32,
        803,
        1487,
        "d79490bb15edb1ce9b66bb17f7b3576bf8162cdeb79eaf3a168017426a31ed78",
        "89e7a2f1299b64ba5c0cd57e280b370ff05148a5207b49b8ed2acfee628ee51d",
        Label = "muon32-maximum"
    )]
    [InlineData(
        (int)OptimizerVariant.MuonHybridBlockwise8Bit,
        819,
        1515,
        "e2b6e4542f9924329ab4604c62299d47aa5a7f38394ebcadc992093ffa9d589e",
        "c88f3c093eef340485ba65c3eacb9771a2855131fd0aca2d920fc688ea5caab5",
        Label = "muon8-maximum"
    )]
    public void ShouldMatchStampedMaximumWhenEachMuonDescriptorIsEncoded(
        int variant,
        int projectionCount,
        int descriptorCount,
        string projectionDigest,
        string descriptorDigest
    )
    {
        // Given: the specified maximal binary32 scalar and fixed-width all-ff identities.
        float coefficient = BitConverter.UInt32BitsToSingle(0x35863973);
        OptimizerConfiguration optimizer = new(
            (OptimizerVariant)variant,
            0.01,
            coefficient,
            coefficient,
            1e-8,
            0.1,
            new OptimizerVariantPayload(),
            coefficient
        );
        OptimizerStateCompatibility basis = OptimizerStateCompatibility.Derive(
            EducationalExecutionTestContext.Model(),
            optimizer,
            "fp32"
        );
        string maximum = Encoding
            .UTF8.GetString(basis.Encode())
            .Replace(basis.ModelSha256, new string('f', 64), StringComparison.Ordinal);
        using JsonDocument projection = JsonDocument.Parse(maximum);
        OptimizerStateCompatibility compatibility = OptimizerStateCompatibility.Parse(
            projection.RootElement,
            projectionDigest
        );
        string digest = new('f', 64);
        OptimizerStateArtifact artifact = new(
            digest,
            compatibility,
            (OptimizerVariant)variant,
            digest,
            new PayloadIdentity(ulong.MaxValue, digest),
            new PayloadIdentity(ulong.MaxValue, digest)
        );
        // When: the existing canonical codec encodes and structurally authenticates the descriptor.
        byte[] payload = OptimizerStateArtifactCodec.Encode(artifact);
        OptimizerStateArtifact decoded = OptimizerStateArtifactCodec.Decode(
            payload,
            (ulong)payload.Length,
            descriptorDigest
        );
        // Then: exact803/819 and1487/1515 KATs agree, while the +1 boundary refuses.
        Assert.Equal(projectionCount, compatibility.Encode().Length);
        Assert.Equal(descriptorCount, payload.Length);
        Assert.Equal(projectionDigest, compatibility.ComputeSha256());
        Assert.Equal(descriptorDigest, OptimizerStateArtifactCodec.Hash(payload));
        Assert.Equal(artifact, decoded);
        byte[] over = [.. payload, (byte)'\n'];
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactCodec.Decode(over, (ulong)over.Length, OptimizerStateArtifactCodec.Hash(over))
        );
        Assert.Contains($"[1,{descriptorCount}]", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Rate, epsilon and decay changes remain compatible, but momentum never does.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8")]
    public void ShouldRefuseMomentumBeforeAdoptionWhenContinuationChangesTheRecurrence(int variant)
    {
        // Given: an independently derived persisted projection and an allowed changed-rate recipe.
        ModelConfiguration model = MuonTestContext.Plan().ModelConfiguration;
        OptimizerStateCompatibility persisted = OptimizerStateCompatibility.Derive(
            model,
            MuonTestContext.Configuration((OptimizerVariant)variant),
            "fp32"
        );
        OptimizerStateCompatibility compatible = OptimizerStateCompatibility.Derive(
            model,
            MuonTestContext.Configuration((OptimizerVariant)variant, rate: 0.02, decay: 0.2),
            "fp32"
        );
        // When: live continuation first changes only policy, then its explicit EMA coefficient.
        persisted.RequireCompatible(compatible);
        OptimizerStateCompatibility changed = OptimizerStateCompatibility.Derive(
            model,
            MuonTestContext.Configuration((OptimizerVariant)variant, momentum: 0.25),
            "fp32"
        );
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            persisted.RequireCompatible(changed)
        );
        // Then: the exact13-field identity catches momentum without rewriting persisted bytes.
        Assert.Contains("momentum", error.Message, StringComparison.Ordinal);
        Assert.Equal(persisted.Encode(), compatible.Encode());
        Assert.NotEqual(persisted.ComputeSha256(), changed.ComputeSha256());
    }
}
