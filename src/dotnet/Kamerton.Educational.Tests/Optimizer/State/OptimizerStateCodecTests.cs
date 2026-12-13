using System;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Tests.Executions;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies complete optimizer-state artifact known answers and replay.</summary>
public sealed class OptimizerStateCodecKnownAnswerTests
{
    /// <summary>Verifies compatibility identities preserve exact widened binary32 coefficients.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.AdamW32, Label = "adamw32-boundary")]
    [InlineData((int)OptimizerVariant.HybridBlockwiseAdamW8Bit, Label = "q8-boundary")]
    public void ShouldPreserveExactBetaBytesWhenCompatibilityUsesFormatterBoundary(int optimizerVariantValue)
    {
        // Given: a binary32 power of two whose widened value exposes the SDK formatter defect
        const ulong ExpectedBits = 0x3e60000000000000UL;
        double beta = BitConverter.UInt64BitsToDouble(ExpectedBits);
        OptimizerConfiguration optimizer = new(
            (OptimizerVariant)optimizerVariantValue,
            0.001,
            beta,
            beta,
            1e-8,
            0.0,
            new OptimizerVariantPayload()
        );
        OptimizerStateCompatibility compatibility = OptimizerStateCompatibility.Derive(
            EducationalExecutionTestContext.Model(),
            optimizer,
            "fp32"
        );

        // When: the operative continuation projection is encoded and authenticated again
        using JsonDocument document = JsonDocument.Parse(compatibility.Encode());
        OptimizerStateCompatibility parsed = OptimizerStateCompatibility.Parse(
            document.RootElement,
            compatibility.ComputeSha256()
        );

        // Then: both fields use the independently derived ECMAScript shortest string, not its predecessor
        JsonElement betaOne = document.RootElement.GetProperty("beta_one");
        JsonElement betaTwo = document.RootElement.GetProperty("beta_two");
        Assert.Equal("2.9802322387695312e-8", betaOne.GetRawText());
        Assert.Equal("2.9802322387695312e-8", betaTwo.GetRawText());
        Assert.Equal(ExpectedBits, BitConverter.DoubleToUInt64Bits(betaOne.GetDouble()));
        Assert.Equal(ExpectedBits, BitConverter.DoubleToUInt64Bits(betaTwo.GetDouble()));
        Assert.Equal(compatibility, parsed);
        Assert.Equal(compatibility.Encode(), parsed.Encode());
    }

    /// <summary>Verifies both variants preserve all three exact persisted payloads.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    /// <param name="stateByteCount">The exact state TensorPack byte count.</param>
    /// <param name="stateSha256">The exact state TensorPack digest.</param>
    [Theory]
    [InlineData(
        (int)OptimizerVariant.AdamW32,
        2512,
        "c12ca3f0177feb4c22f9a033167112f2e3d94407faa8f649a7deceead39c3f5c",
        Label = "adamw32-small-biased"
    )]
    [InlineData(
        (int)OptimizerVariant.HybridBlockwiseAdamW8Bit,
        49408,
        "c0b2099b004d55cc87aca5bc2f0d6c12391a769ea2a759d26c382674357114da",
        Label = "hybrid-five-full-q8-blocks"
    )]
    public void ShouldRoundTripAllPayloadsByteExactlyWhenEitherVariantIsPersisted(
        int optimizerVariantValue,
        int stateByteCount,
        string stateSha256
    )
    {
        // Given: a fresh state and root ledger under one closed optimizer variant
        OptimizerVariant variant = (OptimizerVariant)optimizerVariantValue;
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(variant);

        // When: dump, load, and a second dump traverse the complete atomic boundary
        OptimizerStateArtifactPayloads first = context.Dump();
        OptimizerStateAndLedger loaded = context.Load(first);
        OptimizerStateArtifactPayloads second = OptimizerStateCodec.Dump(context.Bindings, loaded);

        // Then: all bytes, identities, variant tags, and generation bindings are exact
        Assert.Equal(first.DescriptorBytes.ToArray(), second.DescriptorBytes.ToArray());
        Assert.Equal(first.StateTensorPackBytes.ToArray(), second.StateTensorPackBytes.ToArray());
        Assert.Equal(
            first.NeuronResetGenerationLedgerBytes.ToArray(),
            second.NeuronResetGenerationLedgerBytes.ToArray()
        );
        Assert.Equal(stateByteCount, first.StateTensorPackBytes.Length);
        Assert.Equal(stateSha256, PayloadIdentity.Create(first.StateTensorPackBytes).Sha256);
        Assert.Equal(198, first.NeuronResetGenerationLedgerBytes.Length);
        Assert.Equal(
            "81dd14e70bb5cb6a3954159df1d1cf13764d04ccfb150a3ce8c344a7bdc235f8",
            NeuronResetGenerationLedgerCodec.Hash(first.NeuronResetGenerationLedgerBytes)
        );
        // The approved eight-field maximal descriptor KAT is independently pinned in
        // OptimizerStateArtifactKnownAnswerTests.
        Assert.Equal(
            context.Bindings.Compatibility,
            OptimizerStateCodecTestContext.Descriptor(first).OptimizerStateCompatibility
        );
        Assert.Equal(variant, loaded.OptimizerState.OptimizerVariant);
        Assert.Equal(new string('1', 64), loaded.OptimizerState.ParameterGenerationId.Value);
        Assert.Equal(context.Candidate.NeuronResetGenerationLedger, loaded.NeuronResetGenerationLedger);
    }
}

/// <summary>Verifies authority ordering and whole-candidate refusal for persisted state.</summary>
public sealed class OptimizerStateCodecAuthenticationTests
{
    /// <summary>Verifies outer authority mismatches precede contained payload decoding.</summary>
    /// <param name="mutation">The outer authority field to replace.</param>
    /// <param name="expectedDiagnostic">The diagnostic fragment proving refusal order.</param>
    [Theory]
    [InlineData("generation", "parameter generation", Label = "parameter-generation")]
    [InlineData("variant", "variant", Label = "optimizer-variant")]
    public void ShouldRefuseBeforeContainedDecodeWhenOuterAuthorityDoesNotMatch(
        string mutation,
        string expectedDiagnostic
    )
    {
        // Given: a valid descriptor with one outer authority replaced and malformed state bytes
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads original = context.Dump();
        OptimizerStateArtifact descriptor = OptimizerStateCodecTestContext.Descriptor(original);
        OptimizerStateArtifact changed = new(
            descriptor.ConfigurationSha256,
            mutation == "variant"
                ? OptimizerStateCompatibility.Derive(
                    context.ParameterPlan.ModelConfiguration,
                    EducationalExecutionTestContext.Optimizer(hybrid: true),
                    "fp32"
                )
                : descriptor.OptimizerStateCompatibility,
            mutation == "variant" ? OptimizerVariant.HybridBlockwiseAdamW8Bit : descriptor.OptimizerVariant,
            mutation == "generation" ? new string('d', 64) : descriptor.ParameterGenerationId,
            descriptor.StateTensorPack,
            descriptor.NeuronResetGenerationLedger
        );
        byte[] malformedState = original.StateTensorPackBytes.ToArray();
        malformedState[0] ^= byte.MaxValue;
        OptimizerStateArtifactPayloads payloads = OptimizerStateArtifactPayloads.Capture(
            OptimizerStateArtifactCodec.Encode(changed),
            malformedState,
            original.NeuronResetGenerationLedgerBytes
        );

        // When: load authenticates the descriptor against live operation authorities
        Exception error =
            mutation == "variant"
                ? Assert.Throws<OptimizerConfigurationException>(() => context.Load(payloads))
                : Assert.Throws<OptimizerException>(() => context.Load(payloads));

        // Then: the named outer mismatch wins before malformed TensorPack semantics are observed
        Assert.Contains(expectedDiagnostic, error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Verifies count and digest identities are independent for both contained payloads.</summary>
    /// <param name="payloadRole">The contained payload whose identity is forged.</param>
    /// <param name="identityField">The one identity field to replace.</param>
    [Theory]
    [InlineData("state", "byte_count", Label = "state-byte-count")]
    [InlineData("state", "sha256", Label = "state-sha256")]
    [InlineData("ledger", "byte_count", Label = "ledger-byte-count")]
    [InlineData("ledger", "sha256", Label = "ledger-sha256")]
    public void ShouldRefuseCompleteCandidateWhenContainedIdentityIsForged(string payloadRole, string identityField)
    {
        // Given: canonical payloads whose descriptor has one forged contained identity field
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads original = context.Dump();
        OptimizerStateArtifact descriptor = OptimizerStateCodecTestContext.Descriptor(original);
        PayloadIdentity source =
            payloadRole == "state" ? descriptor.StateTensorPack : descriptor.NeuronResetGenerationLedger;
        PayloadIdentity forged =
            identityField == "byte_count"
                ? new PayloadIdentity(source.ByteCount + 1UL, source.Sha256)
                : new PayloadIdentity(source.ByteCount, new string('d', 64));
        OptimizerStateArtifact changed = new(
            descriptor.ConfigurationSha256,
            descriptor.OptimizerStateCompatibility,
            descriptor.OptimizerVariant,
            descriptor.ParameterGenerationId,
            payloadRole == "state" ? forged : descriptor.StateTensorPack,
            payloadRole == "ledger" ? forged : descriptor.NeuronResetGenerationLedger
        );

        // When: load authenticates both exact contained payload identities
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            context.Load(OptimizerStateCodecTestContext.WithDescriptor(original, changed))
        );

        // Then: no partial state escapes and the selected identity field causes refusal
        Assert.Contains(
            identityField == "byte_count" ? "byte count" : "authentic",
            error.ToString(),
            StringComparison.OrdinalIgnoreCase
        );
    }

    /// <summary>Verifies ledger identity is checked before state semantic parsing.</summary>
    [Fact]
    public void ShouldReportLedgerIdentityWhenBothContainedPayloadsAreMalformed()
    {
        // Given: a valid descriptor with same-length corruptions in both contained payloads
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads original = context.Dump();
        byte[] malformedState = original.StateTensorPackBytes.ToArray();
        byte[] malformedLedger = original.NeuronResetGenerationLedgerBytes.ToArray();
        malformedState[0] ^= byte.MaxValue;
        malformedLedger[0] ^= byte.MaxValue;
        OptimizerStateArtifactPayloads malformed = OptimizerStateArtifactPayloads.Capture(
            original.DescriptorBytes,
            malformedState,
            malformedLedger
        );

        // When: load prepares one complete private adoption candidate
        OptimizerException error = Assert.Throws<OptimizerException>(() => context.Load(malformed));

        // Then: ledger complete-file authentication refuses before state semantic decoding
        Assert.Equal("Neuron reset generation ledger SHA-256 mismatch.", error.Message);
    }

    /// <summary>Verifies named state and ledger members cannot be transposed.</summary>
    [Fact]
    public void ShouldRefuseAtNamedBoundaryWhenPayloadMembersAreSwapped()
    {
        // Given: canonical bytes supplied under the opposite named payload roles
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads original = context.Dump();
        OptimizerStateArtifactPayloads swapped = OptimizerStateArtifactPayloads.Capture(
            original.DescriptorBytes,
            original.NeuronResetGenerationLedgerBytes,
            original.StateTensorPackBytes
        );

        // When: load checks the state member before interpreting either member semantically
        OptimizerException error = Assert.Throws<OptimizerException>(() => context.Load(swapped));

        // Then: the first named member fails its exact descriptor-owned byte count
        Assert.Equal("State TensorPack byte count mismatch.", error.Message);
    }
}

/// <summary>Verifies operation values own bytes and reauthenticate live parameter storage.</summary>
public sealed class OptimizerStateCodecOwnershipTests
{
    /// <summary>Verifies payload construction captures every caller-owned byte array.</summary>
    [Fact]
    public void ShouldRetainAuthenticatedBytesWhenCallerArraysAreLaterMutated()
    {
        // Given: mutable copies of three valid payloads and their independent snapshots
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads original = context.Dump();
        byte[] descriptor = original.DescriptorBytes.ToArray();
        byte[] state = original.StateTensorPackBytes.ToArray();
        byte[] ledger = original.NeuronResetGenerationLedgerBytes.ToArray();
        byte[] expectedDescriptor = (byte[])descriptor.Clone();
        byte[] expectedState = (byte[])state.Clone();
        byte[] expectedLedger = (byte[])ledger.Clone();

        // When: the payload composite captures them before every caller array changes
        OptimizerStateArtifactPayloads captured = OptimizerStateArtifactPayloads.Capture(descriptor, state, ledger);
        descriptor[0] ^= byte.MaxValue;
        state[0] ^= byte.MaxValue;
        ledger[0] ^= byte.MaxValue;
        OptimizerStateAndLedger loaded = context.Load(captured);

        // Then: its private bytes remain exact and the complete candidate still authenticates
        Assert.Equal(expectedDescriptor, captured.DescriptorBytes.ToArray());
        Assert.Equal(expectedState, captured.StateTensorPackBytes.ToArray());
        Assert.Equal(expectedLedger, captured.NeuronResetGenerationLedgerBytes.ToArray());
        Assert.Equal(OptimizerVariant.AdamW32, loaded.OptimizerState.OptimizerVariant);
    }

    /// <summary>Verifies every operation reauthenticates the current parameter generation.</summary>
    /// <param name="operation">The persistence operation attempted after mutation.</param>
    [Theory]
    [InlineData("load", Label = "load-after-generation-change")]
    [InlineData("dump", Label = "dump-after-generation-change")]
    public void ShouldRefuseOldStateWhenLiveParameterGenerationChanges(string operation)
    {
        // Given: persisted state bound to generation one and a source advanced to generation two
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        context.ParameterSource.SetGeneration(new string('2', 64));

        // When: either persistence operation authenticates the live source again
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
        {
            if (operation == "load")
            {
                _ = context.Load(payloads);
            }
            else
            {
                _ = OptimizerStateCodec.Dump(context.Bindings, context.Candidate);
            }
        });

        // Then: the stale generation binding refuses before adoption or payload return
        Assert.Contains("parameter generation", error.Message, StringComparison.OrdinalIgnoreCase);
    }
}
