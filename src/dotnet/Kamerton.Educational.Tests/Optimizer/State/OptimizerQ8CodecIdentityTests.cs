using System;
using System.Buffers.Binary;
using System.IO;
using System.Text;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Proves an unrecognized Q8 codec identity cannot cross the actual state loader.</summary>
public sealed class OptimizerQ8CodecIdentityTests
{
    /// <summary>Refuses a mismatched codec identity before contained reads while admitting the current codec.</summary>
    /// <param name="streaming">Whether the bounded-source loader is used.</param>
    /// <param name="mismatchCodec">Whether the descriptor names an unrecognized codec.</param>
    [Theory]
    [InlineData(false, true, Label = "buffered-mismatched-codec-refused")]
    [InlineData(true, true, Label = "streamed-mismatched-codec-refused-before-read")]
    [InlineData(false, false, Label = "buffered-current-codec-positive-control")]
    [InlineData(true, false, Label = "streamed-current-codec-positive-control")]
    public void ShouldAuthenticateCodecIdentityBeforePositiveScaleCodeZeroIsDecodedWhenSavedStateIsLoaded(
        bool streaming,
        bool mismatchCodec
    )
    {
        // Given: Complete positive-scale/code-0 state and independently rebound descriptor hashes.
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(
            OptimizerVariant.HybridBlockwiseAdamW8Bit
        );
        OptimizerStateArtifactPayloads payloads = PositiveScalePayload(context);
        if (mismatchCodec)
        {
            payloads = WithMismatchedCodecIdentity(payloads);
        }

        CountingSource stateSource = new(payloads.StateTensorPackBytes.ToArray());
        CountingSource ledgerSource = new(payloads.NeuronResetGenerationLedgerBytes.ToArray());
        using OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
            stateSource,
            ledgerSource
        );
        OptimizerStateAndLedger Load()
        {
            return streaming
                ? OptimizerStateCodec.Load(
                    context.Bindings,
                    sources,
                    (ulong)payloads.DescriptorBytes.Length,
                    OptimizerStateArtifactCodec.Hash(payloads.DescriptorBytes)
                )
                : context.Load(payloads);
        }

        // When: The actual buffered or streamed load authenticates the saved codec identity.
        // Then: Mismatched descriptors refuse before reads; matching descriptors retain scale/code zero.
        if (mismatchCodec)
        {
            OptimizerException error = Assert.Throws<OptimizerException>(Load);
            Assert.NotNull(error.InnerException);
            Assert.Contains("optimizer_state_codec_id", error.InnerException.Message, StringComparison.Ordinal);
            Assert.Equal(0, stateSource.OpenCount);
            Assert.Equal(0, ledgerSource.OpenCount);
        }
        else
        {
            OptimizerStateAndLedger loaded = Load();
            BlockwiseQ8MomentStorage second = Assert.IsType<BlockwiseQ8MomentStorage>(
                loaded.OptimizerState.Payload[0].SecondMoment
            );
            Assert.Equal(1.0F, second.Scales[0]);
            Assert.Equal((byte)0, second.Codes[0]);
            Assert.Equal(streaming, stateSource.OpenCount > 0);
        }
    }

    private static OptimizerStateArtifactPayloads PositiveScalePayload(OptimizerStateCodecTestContext context)
    {
        OptimizerStateArtifactPayloads original = context.Dump();
        TensorPackRecord[] records = OptimizerStateRecords.CreateRecords(
            context.ParameterPlan,
            context.Candidate.OptimizerState
        );
        int selected = 0;
        for (int index = 0; index < records.Length; index++)
        {
            TensorPackRecord record = records[index];
            byte[] payload = record.Payload.ToArray();
            if (record.Name == "input_projection.weight.second_moment.moment_scale")
            {
                BinaryPrimitives.WriteUInt32LittleEndian(payload, 0x3F80_0000U);
            }
            else if (record.Name == "input_projection.weight.second_moment.moment_code")
            {
                payload[255] = byte.MaxValue;
                Assert.Equal((byte)0, payload[0]);
            }
            else
            {
                continue;
            }

            records[index] = new TensorPackRecord(record.Name, record.DType, record.Dimensions, payload);
            selected++;
        }

        Assert.Equal(2, selected);
        byte[] state = TensorPackCodec.WriteTensorPack(records);
        OptimizerStateArtifact basis = OptimizerStateCodecTestContext.Descriptor(original);
        OptimizerStateArtifact descriptor = new(
            basis.ConfigurationSha256,
            basis.OptimizerStateCompatibility,
            basis.OptimizerVariant,
            basis.ParameterGenerationId,
            PayloadIdentity.Create(state),
            basis.NeuronResetGenerationLedger
        );
        return OptimizerStateArtifactPayloads.Capture(
            OptimizerStateArtifactCodec.Encode(descriptor),
            state,
            original.NeuronResetGenerationLedgerBytes
        );
    }

    private static OptimizerStateArtifactPayloads WithMismatchedCodecIdentity(OptimizerStateArtifactPayloads basis)
    {
        JsonObject descriptor = JsonNode.Parse(basis.DescriptorBytes)!.AsObject();
        JsonObject projection = descriptor["optimizer_state_compatibility"]!.AsObject();
        projection["optimizer_state_codec_id"] = "dynamic_blockwise_q8_moment_tensors_v2";
        byte[] projectionBytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(projection.ToJsonString()));
        descriptor["optimizer_state_compatibility_sha256"] = InitializationRecordCodec.ComputeSha256(projectionBytes);
        byte[] payload = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(descriptor.ToJsonString()));
        return OptimizerStateArtifactPayloads.Capture(
            payload,
            basis.StateTensorPackBytes,
            basis.NeuronResetGenerationLedgerBytes
        );
    }

    private sealed class CountingSource(byte[] payload) : IOptimizerBoundedByteSource
    {
        public ulong ByteCount => (ulong)payload.Length;

        internal int OpenCount { get; private set; }

        public Stream OpenSource()
        {
            OpenCount++;
            return new MemoryStream(payload, writable: false);
        }
    }
}
