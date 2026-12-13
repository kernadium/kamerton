using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.Educational.Optimizer.Muon;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Independent linear-code laws and cohort-local row/column addressing.</summary>
public sealed class MuonCodecTests
{
    /// <summary>The prescribed quotient and product expose exact half-integers before ties-to-even.</summary>
    [Fact]
    public void ShouldRoundBothSignsToEvenWhenTheLinearGridReachesAnExactMidpoint()
    {
        // Given: a127 scale and exact half-integer values on either side of zero.
        ParameterShapePlan plan = MuonTestContext.Plan(5, 1);
        ParameterShapeDescriptor descriptor = plan[
            plan.BlockParameterIndex(0, GraphParameterRole.BlockGateProjectionWeight)
        ];
        float[] values = [127.0F, 0.5F, 1.5F, -0.5F, -1.5F];
        Assert.Equal(0.5F, (float)(127.0 * (float)(0.5 / 127.0)));
        Assert.Equal(1.5F, (float)(127.0 * (float)(1.5 / 127.0)));
        // When: the real encoder evaluates quotient/product and then integer RNE.
        MuonMomentumStorage stored = MuonMomentumCodec.Encode(
            descriptor,
            values,
            [true, true, true, true, true],
            MuonMomentumStorage.Fresh(descriptor)
        );
        // Then: both signs select the even integer, with positive-zero code127.
        Assert.Equal(new byte[] { 254, 127, 129, 127, 125 }, stored.Codes.ToArray());
        Assert.Equal(127.0F, stored.Scales[0]);
    }

    /// <summary>Block boundaries cannot turn a partial neuron into two independently active cohorts.</summary>
    [Fact]
    public void ShouldRefuseBeforeEncodingWhenAnActiveMaskSplitsOneNeuronAcrossBlocks()
    {
        // Given: one257-element neuron whose last partial block contradicts its active first block.
        ParameterShapePlan plan = MuonTestContext.Plan(257, 1);
        ParameterShapeDescriptor descriptor = plan[
            plan.BlockParameterIndex(0, GraphParameterRole.BlockGateProjectionWeight)
        ];
        float[] values = new float[257];
        bool[] active = new bool[257];
        Array.Fill(active, true);
        active[^1] = false;
        MuonMomentumStorage before = MuonMomentumStorage.Fresh(descriptor);
        // When: ordinary admission reaches the final block of the same neuron.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            MuonMomentumCodec.Encode(descriptor, values, active, before)
        );
        // Then: the whole-cohort invariant refuses and no original code or scale is repaired.
        Assert.Contains("partial cohort", error.Message, StringComparison.Ordinal);
        Assert.All(before.Codes.ToArray(), code => Assert.Equal((byte)127, code));
        Assert.All(before.Scales.ToArray(), scale => Assert.Equal(0, BitConverter.SingleToInt32Bits(scale)));
    }

    /// <summary>All255 words are exact rational RNE, not the AdamW dynamic table.</summary>
    [Fact]
    public void ShouldMatchEveryLinearWordWhenTheAuthenticatedMuonTableIsLoaded()
    {
        // Given: the exact small integer ratio whose binary64 quotient rounds once to binary32.
        // When: each valid byte indexes the independently authenticated producer table.
        ReadOnlySpan<float> table = MuonCodebook.Values;
        // Then: every code agrees and the middle code is canonical positive zero.
        Assert.Equal(255, table.Length);
        for (int code = 0; code < table.Length; code++)
        {
            float expected = code == 127 ? 0.0F : (float)((double)(code - 127) / 127);
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(table[code]));
        }
    }

    /// <summary>All slice lengths use exact rank-two scales and original row-major code positions.</summary>
    [Theory]
    [InlineData(255, false, Label = "up-255")]
    [InlineData(256, false, Label = "up-256")]
    [InlineData(257, false, Label = "up-257")]
    [InlineData(255, true, Label = "down-255")]
    [InlineData(256, true, Label = "down-256")]
    [InlineData(257, true, Label = "down-257")]
    public void ShouldKeepNeuronBlocksSeparateWhenEitherMatrixOrientationIsEncoded(int width, bool down)
    {
        // Given: two neurons with distinct absmax, including a legal final partial block.
        ParameterShapePlan plan = MuonTestContext.Plan(width, 2);
        ParameterShapeDescriptor descriptor = plan[
            plan.BlockParameterIndex(
                0,
                down ? GraphParameterRole.BlockDownProjectionWeight : GraphParameterRole.BlockUpProjectionWeight
            )
        ];
        MuonBlockLayout layout = new(descriptor);
        float[] values = new float[checked((int)descriptor.Shape.ElementCount)];
        bool[] active = new bool[values.Length];
        Array.Fill(active, true);
        for (int model = 0; model < width; model++)
        {
            values[layout.Element(0, model)] = 1.0F;
            values[layout.Element(1, model)] = -2.0F;
        }
        // When: one fresh exact encoder stores every neuron-local block independently.
        MuonMomentumStorage stored = MuonMomentumCodec.Encode(
            descriptor,
            values,
            active,
            MuonMomentumStorage.Fresh(descriptor)
        );
        // Then: no endpoint, scale or code spills into the other neuron or orientation.
        Assert.Equal(values, stored.Decode(descriptor));
        Assert.Equal(2 * ((width + 255) / 256), stored.Scales.Length);
        for (int block = 0; block < layout.BlocksPerNeuron; block++)
        {
            Assert.Equal(1.0F, stored.Scales[layout.Scale(0, block)]);
            Assert.Equal(2.0F, stored.Scales[layout.Scale(1, block)]);
        }
        Assert.Equal(down ? (ulong)layout.BlocksPerNeuron : 2UL, layout.ScaleShape[0]);
        Assert.Equal(down ? 2UL : (ulong)layout.BlocksPerNeuron, layout.ScaleShape[1]);
    }

    /// <summary>Structural validation preserves non-fixed-point bytes, rather than repairing peers.</summary>
    [Fact]
    public void ShouldPreserveOffEncoderPeerBytesWhenOtherNeuronsFreezeAndReset()
    {
        // Given: valid code126 at the minimum subnormal scale decodes below representable magnitude.
        ParameterShapePlan plan = MuonTestContext.Plan(2, 2);
        ParameterShapeDescriptor descriptor = plan[
            plan.BlockParameterIndex(0, GraphParameterRole.BlockGateProjectionWeight)
        ];
        MuonMomentumStorage original = MuonMomentumStorage.Create(
            descriptor,
            [254, 126, 254, 126],
            [float.Epsilon, float.Epsilon]
        );
        byte[] before = original.Codes.ToArray();
        // When: repeated active-peer updates and explicit resets never select the first neuron.
        MuonMomentumStorage current = original;
        for (int repeat = 0; repeat < 3; repeat++)
        {
            current = MuonMomentumCodec.Encode(
                descriptor,
                [0.0F, 0.0F, 2.0F, -1.0F],
                [false, false, true, true],
                current
            );
            current = MuonMomentumCodec.Reset(descriptor, current, [false, true]);
        }
        // Then: frozen/unselected original code and scale bits survive; selected bytes are canonical zero.
        Assert.Equal(before[..2], current.Codes[..2].ToArray());
        Assert.Equal(1, BitConverter.SingleToInt32Bits(current.Scales[0]));
        Assert.Equal(new byte[] { 127, 127 }, current.Codes[2..].ToArray());
        Assert.Equal(0, BitConverter.SingleToInt32Bits(current.Scales[1]));
        Assert.Equal(before, original.Codes.ToArray());
    }

    /// <summary>Reserved codes, malformed scales and absent endpoints all refuse unchanged source buffers.</summary>
    [Theory]
    [InlineData("reserved", Label = "reserved255")]
    [InlineData("endpoint", Label = "missing-endpoint")]
    [InlineData("zero", Label = "noncanonical-zero")]
    [InlineData("negative-zero", Label = "negative-zero-scale")]
    [InlineData("nonfinite", Label = "nonfinite-scale")]
    [InlineData("count", Label = "wrong-scale-count")]
    public void ShouldRefuseWithoutRepairWhenStoredMuonBlockIsMalformed(string mutation)
    {
        // Given: one small gate matrix with exactly one corrupt structural property.
        ParameterShapePlan plan = MuonTestContext.Plan(2, 2);
        ParameterShapeDescriptor descriptor = plan[
            plan.BlockParameterIndex(0, GraphParameterRole.BlockGateProjectionWeight)
        ];
        byte[] codes = [254, 127, 254, 127];
        float[] scales = mutation == "count" ? [1.0F] : [1.0F, 1.0F];
        if (mutation == "reserved")
        {
            codes[1] = 255;
        }
        if (mutation == "endpoint")
        {
            codes[0] = 128;
        }
        if (mutation == "zero")
        {
            scales[0] = 0.0F;
        }
        if (mutation == "negative-zero")
        {
            scales[0] = -0.0F;
        }
        if (mutation == "nonfinite")
        {
            scales[0] = float.PositiveInfinity;
        }
        byte[] retained = (byte[])codes.Clone();
        // When: the immutable storage factory validates the persisted bytes.
        if (mutation == "nonfinite")
        {
            Assert.Throws<NonFiniteException>(() => MuonMomentumStorage.Create(descriptor, codes, scales));
        }
        else
        {
            Assert.Throws<OptimizerException>(() => MuonMomentumStorage.Create(descriptor, codes, scales));
        }
        // Then: no accepted or sanitized candidate escapes and caller buffers remain exact.
        Assert.Equal(retained, codes);
    }
}
