using System;
using System.Collections.Generic;
using System.Text;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetEvent;

/// <summary>Verifies immutable neuron-reset events and their exact canonical identities.</summary>
public sealed class NeuronResetEventKnownAnswerTests
{
    /// <summary>Verifies the event encoder matches the frozen canonical reference bytes.</summary>
    [Fact]
    public void ShouldMatchCanonicalBytesAndSha256WhenCompleteEventIsEncoded()
    {
        // Given: One complete hybrid event with a null optional policy identity
        NeuronResetEvent eventValue = NeuronResetEventTestContext.CreateEvent();

        // When: The closed event is encoded and hashed
        byte[] payload = NeuronResetEventCodec.Encode(eventValue);
        string sha256 = NeuronResetEventCodec.Hash(payload);

        // Then: RFC 8785 bytes, current semantic wire fields, and exact identity match canonical Python
        Assert.Equal(NeuronResetEventTestContext.CanonicalWire, payload);
        Assert.Equal(2011, payload.Length);
        Assert.Equal("013818d4ca32b6264d4c042d72ed8db77eeb7ad15b57353fbf69e9b5f67ae5c4", sha256);
        Assert.Equal("philox4x32_10_explicit_neuron_reset_v1", NeuronResetMaterialContract.PrngSemanticsId);
        Assert.Equal("kamerton:prng:neuron-reset-weight-slices:1", NeuronResetMaterialContract.RouteIdentity);
        Assert.NotEqual((byte)'\n', payload[^1]);
    }

    /// <summary>Verifies the event factory owns its selected-slice collection.</summary>
    [Fact]
    public void ShouldRetainCapturedSlicesWhenCallerMutatesSourceArray()
    {
        // Given: One caller-owned array containing a valid selected slice
        NeuronResetEventSlice original = NeuronResetEventTestContext.CreateSlice();
        NeuronResetEventSlice[] source = [original];
        NeuronResetEvent eventValue = NeuronResetEventTestContext.CreateEvent(source);

        // When: The caller replaces the source member after factory completion
        source[0] = NeuronResetEventTestContext.CreateSlice(intermediateIndex: 1);

        // Then: The event retains its immutable captured selection
        Assert.Same(original, eventValue.SelectedSlices[0]);
        IList<NeuronResetEventSlice> exposed = Assert.IsAssignableFrom<IList<NeuronResetEventSlice>>(
            eventValue.SelectedSlices
        );
        Assert.Throws<NotSupportedException>(() => exposed[0] = source[0]);
    }

    /// <summary>Verifies equivalent factory inputs produce equivalent immutable values.</summary>
    [Fact]
    public void ShouldCompareStructurallyWhenCompleteEventsHaveEqualValues()
    {
        // Given: Two separately constructed events with equal scalar and selected-slice values
        NeuronResetEvent first = NeuronResetEventTestContext.CreateEvent();
        NeuronResetEvent second = NeuronResetEventTestContext.CreateEvent();

        // When: Structural equality and hash identity are evaluated
        bool equal = first.Equals(second);

        // Then: Collection allocation identity does not change event value equality
        Assert.True(equal);
        Assert.Equal(first.GetHashCode(), second.GetHashCode());
    }

    /// <summary>Verifies slice hashing binds name, shape, and little-endian binary32 bits.</summary>
    [Fact]
    public void ShouldMatchCanonicalSliceSha256WhenBinary32ValuesAreBound()
    {
        // Given: One canonical parameter name and exact values including negative zero
        ParameterName parameterName = new("blocks.00000000.up_projection.weight");
        float[] values = [1.0F, -0.0F, 0.5F];

        // When: The event factory computes the historical v1 reset-slice identity
        string sha256 = NeuronResetSliceDigest.Hash(parameterName, values);

        // Then: The result matches the independently executed canonical reference
        Assert.Equal("21208f589b8155f31b76338064c310e06454753bab4aa386bea9c4c00417968c", sha256);
    }
}

internal static class NeuronResetEventTestContext
{
    internal const string ActionIdentity = "0101010101010101010101010101010101010101010101010101010101010101";
    internal const string InitializationIdentity = "0202020202020202020202020202020202020202020202020202020202020202";
    internal const string PreParameterGeneration = "0303030303030303030303030303030303030303030303030303030303030303";
    internal const string PostParameterGeneration = "0404040404040404040404040404040404040404040404040404040404040404";
    internal const string UpProjectionSha256 = "0505050505050505050505050505050505050505050505050505050505050505";
    internal const string GateProjectionSha256 = "0606060606060606060606060606060606060606060606060606060606060606";
    internal const string DownProjectionSha256 = "0707070707070707070707070707070707070707070707070707070707070707";
    internal const string PreLedgerSha256 = "0808080808080808080808080808080808080808080808080808080808080808";
    internal const string PostLedgerSha256 = "0909090909090909090909090909090909090909090909090909090909090909";

    internal static readonly byte[] CanonicalWire = Encoding.UTF8.GetBytes(
        "{\"action_identity_sha256\":\"010101010101010101010101010101010101010101010101010101010101010"
            + "1\",\"file_format_versions\":{\"configuration\":\"kamerton:configuration:1.0\",\"initialization"
            + "_record\":\"kamerton:initialization:1.0\",\"neuron_reset_event\":\"kamerton.neuron-reset-event"
            + "/v1\",\"neuron_reset_generation_ledger\":\"kamerton.neuron-reset-generation-ledger/v1\",\"opti"
            + "mizer_fp32\":\"fp32_moment_tensors_v1\",\"optimizer_q8\":\"dynamic_blockwise_q8_moment_tensors"
            + "_v1\",\"optimizer_state\":\"kamerton:optimizer_state:1.0\",\"tensorpack\":\"kamerton:tensorpac"
            + "k:1.0\"},\"initialization_event_identity_sha256\":\"02020202020202020202020202020202020202020"
            + "20202020202020202020202\",\"optimizer_variant\":\"hybrid_blockwise_adamw8bit\",\"parameter_s"
            + "eed\":\"0x0123456789abcdef\",\"policy_identity_sha256\":null,\"post_neuron_reset_generation_le"
            + "dger_sha256\":\"0909090909090909090909090909090909090909090909090909090909090909\",\"post_par"
            + "ameter_generation_id\":\"0404040404040404040404040404040404040404040404040404040404040404\",\""
            + "pre_neuron_reset_generation_ledger_sha256\":\"080808080808080808080808080808080808080808080808"
            + "0808080808080808\",\"pre_parameter_generation_id\":\"03030303030303030303030303030303030303030"
            + "30303030303030303030303\",\"protocol_versions\":{\"engine\":\"kamerton:engine_protocol:1.0\"},\""
            + "schema\":\"kamerton.neuron-reset-event/v1\",\"selected_slices\":[{\"block_number\":\"0\",\"interm"
            + "ediate_index\":\"2\",\"neuron_reset_generation\":1,\"reset_slice_sha256\":{\"down_projection_colum"
            + "n\":\"0707070707070707070707070707070707070707070707070707070707070707\",\"gate_projection_row"
            + "\":\"0606060606060606060606060606060606060606060606060606060606060606\",\"up_projection_row\":\""
            + "0505050505050505050505050505050505050505050505050505050505050505\"},\"update_cohort_ordinal\""
            + ":\"3\"}],\"spec_versions\":{\"graph\":\"residual_swiglu_mlp_v1\",\"initialization\":\"h_fanin_d1_v1\","
            + "\"neuron_reset_prng\":\"philox4x32_10_explicit_neuron_reset_v1\",\"optimizer_age\":\"cohort_bi"
            + "as_correction_freeze_reset_v1\",\"parameter_roles\":\"residual_swiglu_mlp_parameter_roles_v1\""
            + ",\"update_cohorts\":\"residual_swiglu_mlp_update_cohorts_v1\"}}"
    );

    internal static NeuronResetEvent CreateEvent(
        IReadOnlyList<NeuronResetEventSlice>? selectedSlices = null,
        string? actionIdentity = ActionIdentity,
        string? policyIdentity = null,
        string? parameterSeed = "0x0123456789abcdef",
        OptimizerVariant optimizerVariant = OptimizerVariant.HybridBlockwiseAdamW8Bit
    )
    {
        return new NeuronResetEvent(
            actionIdentity,
            InitializationIdentity,
            policyIdentity,
            parameterSeed,
            optimizerVariant,
            selectedSlices ?? [CreateSlice()],
            PreParameterGeneration,
            PostParameterGeneration,
            PreLedgerSha256,
            PostLedgerSha256
        );
    }

    internal static NeuronResetEventSlice CreateSlice(
        int blockNumber = 0,
        int intermediateIndex = 2,
        ulong updateCohortOrdinal = 3UL,
        int neuronResetGeneration = 1,
        string? upProjectionSha256 = UpProjectionSha256,
        string? gateProjectionSha256 = GateProjectionSha256,
        string? downProjectionSha256 = DownProjectionSha256
    )
    {
        return new NeuronResetEventSlice(
            blockNumber,
            intermediateIndex,
            updateCohortOrdinal,
            neuronResetGeneration,
            upProjectionSha256,
            gateProjectionSha256,
            downProjectionSha256
        );
    }
}
