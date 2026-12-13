using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.Educational.Tests.Parameter.Initialization;

/// <summary>Verifies H_FANIN plus down-only D1 against the retained canonical fixture.</summary>
public sealed class WhenAParameterInitializationScaleIsResolved
{
    private const string ScaleInputFixtureSha256 = "18afe1780ec82155dda767b00affccd0671fdf7f20d6687f399314069676bd51";
    private const string ScaleFixtureSha256 = "571eb97ebde355e41ee6982b72da16f4abc767b87149c1610e8797494dce3f22";

    /// <summary>Replays every one of the 30 retained H+D1 scale rows from one fixture.</summary>
    [Fact]
    public void ShouldMatchEveryRetainedHFanInD1RowWhenDescriptorIsAuthenticated()
    {
        // Given: authenticated configuration and retained H+D1 scale fixtures.
        byte[] inputFixtureBytes = ReadFixtureBytes("scale-bit-inputs.json");
        AssertFixtureDigest(ScaleInputFixtureSha256, inputFixtureBytes);
        Dictionary<string, ScaleConfiguration> configurations = ReadConfigurations(inputFixtureBytes);
        byte[] fixtureBytes = ReadFixtureBytes("scale-bits.json");
        AssertFixtureDigest(ScaleFixtureSha256, fixtureBytes);
        using JsonDocument fixture = JsonDocument.Parse(fixtureBytes);
        int replayedRows = 0;

        // When: every retained H+D1 row is replayed through its plan descriptor.
        foreach (JsonElement row in fixture.RootElement.GetProperty("rows").EnumerateArray())
        {
            if (row.GetProperty("family").GetString() != "H" || row.GetProperty("depth_policy").GetString() != "D1")
            {
                continue;
            }

            replayedRows++;
            string configurationId = RequiredString(row, "config");
            ScaleConfiguration source = configurations[configurationId];
            ModelConfiguration configuration = source.ToModelConfiguration();
            ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
            ParameterShapeDescriptor descriptor = DescriptorForRole(plan, RequiredString(row, "role_class"));
            int fanIn = row.GetProperty("fan_in").GetInt32();
            uint expectedBaseBits = ParseBits(row, "base_bits");
            uint expectedDepthBits = ParseBits(row, "depth_bits");
            uint expectedEffectiveBits = ParseBits(row, "effective_bits");

            float baseScale = ParameterInitializationScaleArithmetic.InverseSquareRoot(fanIn);
            float effectiveScale = ParameterInitializationScale.GetEffectiveScale(configuration, descriptor);

            // Then: each base, depth, and effective scale matches its retained bits.
            AssertBits(expectedBaseBits, baseScale, configurationId, descriptor, "base");
            AssertBits(expectedEffectiveBits, effectiveScale, configurationId, descriptor, "effective");

            bool depthApplies = row.GetProperty("depth_applies").GetBoolean();
            if (depthApplies)
            {
                float depthScale = ParameterInitializationScaleArithmetic.InverseSquareRoot(source.BlockCount);
                float multiplied = ParameterInitializationScaleArithmetic.MultiplyPositiveNormal(baseScale, depthScale);
                AssertBits(expectedDepthBits, depthScale, configurationId, descriptor, "depth");
                AssertBits(expectedEffectiveBits, multiplied, configurationId, descriptor, "multiply");
            }
            else
            {
                Assert.Equal(0x3F80_0000U, expectedDepthBits);
                Assert.Equal(expectedBaseBits, expectedEffectiveBits);
            }
        }

        Assert.Equal(30, replayedRows);
    }

    /// <summary>Verifies deterministic parameters cannot borrow a random-matrix scale.</summary>
    [Fact]
    public void ShouldRefuseWhenDescriptorIsNotARandomMatrix()
    {
        // Given: a deterministic normalization-scale descriptor.
        ModelConfiguration configuration = Configuration(modelWidth: 4, intermediateWidth: 7);
        ParameterShapeDescriptor normalization = ParameterShapePlan.Create(configuration)[1];

        // When: an effective random-matrix scale is requested for the descriptor.
        void GetEffectiveScale()
        {
            _ = ParameterInitializationScale.GetEffectiveScale(configuration, normalization);
        }

        // Then: scale resolution rejects the non-random parameter.
        Assert.Throws<InvalidOperationException>(GetEffectiveScale);
    }

    /// <summary>Verifies a same-role descriptor from another configuration cannot choose scale.</summary>
    [Fact]
    public void ShouldRefuseWhenDescriptorDoesNotBelongToConfigurationPlan()
    {
        // Given: a target configuration and a matrix descriptor from a foreign plan.
        ModelConfiguration target = Configuration(modelWidth: 4, intermediateWidth: 7);
        ModelConfiguration foreign = Configuration(modelWidth: 8, intermediateWidth: 9);
        ParameterShapeDescriptor descriptor = ParameterShapePlan.Create(foreign).GetMatrixDescriptor(1);

        // When: the foreign descriptor is used to resolve the target's scale.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            ParameterInitializationScale.GetEffectiveScale(target, descriptor)
        );

        // Then: configuration ownership validation rejects the descriptor.
        Assert.Equal("descriptor", error.ParamName);
        Assert.Contains("configuration-owned", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves the D1 effective-scale path rounds upward when exact bits require it.</summary>
    [Fact]
    public void ShouldRoundUpWhenDownProjectionD1ProductIsAboveMidpoint()
    {
        // Given: a down-projection descriptor whose D1 product lies above a midpoint.
        ModelConfiguration configuration = Configuration(modelWidth: 3, intermediateWidth: 2, blockCount: 5);
        ParameterShapeDescriptor downProjection = ParameterShapePlan.Create(configuration).GetMatrixDescriptor(3);

        // When: its depth-adjusted initialization scale is resolved.
        float scale = ParameterInitializationScale.GetEffectiveScale(configuration, downProjection);

        // Then: the effective scale rounds upward to the retained binary32 bits.
        Assert.Equal(0x3EA1_E89BU, BitConverter.SingleToUInt32Bits(scale));
    }

    private static void AssertBits(
        uint expected,
        float observed,
        string configurationId,
        ParameterShapeDescriptor descriptor,
        string field
    )
    {
        uint observedBits = BitConverter.SingleToUInt32Bits(observed);
        Assert.True(
            observedBits == expected,
            $"{configurationId}/{descriptor.Name.CanonicalName}/{field}: "
                + $"expected {expected:x8}, observed {observedBits:x8}."
        );
    }

    private static ParameterShapeDescriptor DescriptorForRole(ParameterShapePlan plan, string role)
    {
        int matrixIndex = role switch
        {
            "input_projection" => 0,
            "block_up" => 1,
            "block_gate" => 2,
            "block_down" => 3,
            "output_projection" => plan.MatrixCount - 1,
            _ => throw new InvalidDataException($"Unknown scale-fixture role {role}."),
        };
        return plan.GetMatrixDescriptor(matrixIndex);
    }

    private static Dictionary<string, ScaleConfiguration> ReadConfigurations(byte[] fixtureBytes)
    {
        using JsonDocument fixture = JsonDocument.Parse(fixtureBytes);
        Dictionary<string, ScaleConfiguration> configurations = [with(StringComparer.Ordinal)];
        foreach (JsonElement row in fixture.RootElement.GetProperty("configurations").EnumerateArray())
        {
            ScaleConfiguration configuration = new(
                RequiredString(row, "id"),
                row.GetProperty("I").GetInt32(),
                row.GetProperty("D").GetInt32(),
                row.GetProperty("F").GetInt32(),
                row.GetProperty("L").GetInt32(),
                row.GetProperty("O").GetInt32()
            );
            configurations.Add(configuration.Id, configuration);
        }

        return configurations;
    }

    private static byte[] ReadFixtureBytes(string fileName)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "strict_math", fileName);
        return File.ReadAllBytes(path);
    }

    private static void AssertFixtureDigest(string expectedSha256, ReadOnlySpan<byte> fixtureBytes)
    {
        string observedSha256 = Convert.ToHexStringLower(SHA256.HashData(fixtureBytes));
        Assert.Equal(expectedSha256, observedSha256);
    }

    private static string RequiredString(JsonElement row, string propertyName)
    {
        return row.GetProperty(propertyName).GetString()
            ?? throw new InvalidDataException($"Fixture field {propertyName} is null.");
    }

    private static uint ParseBits(JsonElement row, string propertyName)
    {
        return Convert.ToUInt32(RequiredString(row, propertyName), 16);
    }

    private static ModelConfiguration Configuration(int modelWidth, int intermediateWidth, int blockCount = 2)
    {
        return new ModelConfiguration(
            inputWidth: 3,
            modelWidth,
            intermediateWidth,
            blockCount,
            outputWidth: 5,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
    }

    private sealed record ScaleConfiguration(
        string Id,
        int InputWidth,
        int ModelWidth,
        int IntermediateWidth,
        int BlockCount,
        int OutputWidth
    )
    {
        internal ModelConfiguration ToModelConfiguration()
        {
            return new ModelConfiguration(
                InputWidth,
                ModelWidth,
                IntermediateWidth,
                BlockCount,
                OutputWidth,
                outputBias: false,
                rmsEpsilon: 1.0E-6
            );
        }
    }
}
