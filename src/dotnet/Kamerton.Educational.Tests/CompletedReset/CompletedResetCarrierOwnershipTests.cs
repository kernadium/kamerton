using Kamerton.Contracts.V1.Diagnostics;
using Xunit;

namespace Kamerton.Educational.Tests.CompletedReset;

/// <summary>Verifies shared completed-reset carriers own their collection values.</summary>
public sealed class CompletedResetCarrierOwnershipTests
{
    private const string Sha256 = "0000000000000000000000000000000000000000000000000000000000000000";

    /// <summary>Proves replay requests capture selections and compare by complete value.</summary>
    [Fact]
    public void ShouldRetainSelectedSliceWhenReplayRequestSourceArrayChanges()
    {
        // Given: A replay request built from a caller-owned selection array.
        CompletedResetEventSliceSnapshot selected = Slice(intermediateIndex: 1);
        CompletedResetEventSliceSnapshot[] source = [selected];
        CompletedResetMaterialReplayRequest request = Request(source);
        CompletedResetMaterialReplayRequest equivalent = Request([Slice(intermediateIndex: 1)]);

        // When: The caller replaces its array member after request construction.
        source[0] = Slice(intermediateIndex: 2);

        // Then: The request retains its captured selection and complete value identity.
        Assert.Equal(selected, Assert.Single(request.SelectedSlices));
        Assert.Equal(equivalent, request);
        Assert.Equal(equivalent.GetHashCode(), request.GetHashCode());
    }

    /// <summary>Proves raw diagnostic value equality follows identity's exact bit semantics.</summary>
    [Fact]
    public void ShouldDistinguishSignedZeroWhenDiagnosticRawNumbersAreCompared()
    {
        // Given: One finite diagnostic field and results differing only by the zero sign bit.
        DiagnosticFieldDefinition field = new(
            DiagnosticFieldId.FromRegistry("diagnostics.raw.v1.test.signed_zero"),
            DiagnosticLevel.PerNeuron,
            DiagnosticFormulaId.FromRegistry("diagnostics.formula.v1.test.signed_zero"),
            DiagnosticProvenanceClass.EngineSnapshot,
            [new DiagnosticComponentDefinition("value", DiagnosticNumericKind.FiniteNumber)]
        );
        DiagnosticRawNumbers positiveZero = new(field, [DiagnosticRawValue.Finite(0.0)]);
        DiagnosticRawNumbers negativeZero = new(field, [DiagnosticRawValue.Finite(-0.0)]);

        // When: The two deeply owned values are compared.
        bool equal = positiveZero.Equals(negativeZero);

        // Then: Equality preserves the same signed-zero distinction as diagnostic identity hashing.
        Assert.False(equal);
    }

    /// <summary>Proves binary32 payload equality retains distinct NaN payload words.</summary>
    [Fact]
    public void ShouldDistinguishNaNPayloadBitsWhenBinary32PayloadsAreCompared()
    {
        // Given: Two payloads whose sole binary32 lanes are distinct quiet-NaN bit patterns.
        CompletedResetBinary32Payload first = new([unchecked((int)0x7FC1_2345U)], Sha256);
        CompletedResetBinary32Payload second = new([unchecked((int)0x7FC5_4321U)], Sha256);

        // When: The deeply owned payload values are compared.
        bool equal = first.Equals(second);

        // Then: Equality observes the payload bits rather than floating-point NaN semantics.
        Assert.False(equal);
    }

    private static CompletedResetMaterialReplayRequest Request(CompletedResetEventSliceSnapshot[] selectedSlices)
    {
        return new CompletedResetMaterialReplayRequest(Sha256, Sha256, "parameter-seed", Sha256, selectedSlices);
    }

    private static CompletedResetEventSliceSnapshot Slice(int intermediateIndex)
    {
        return new CompletedResetEventSliceSnapshot(0, intermediateIndex, 1UL, 2, Sha256, Sha256, Sha256);
    }
}
