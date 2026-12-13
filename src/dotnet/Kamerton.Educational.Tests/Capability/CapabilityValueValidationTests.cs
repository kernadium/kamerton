using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies canonical scalar and collection validation for capability facts.</summary>
public sealed class WhenCapabilityFactValuesAreConstructed
{
    /// <summary>The shared predicate checks only exact lowercase ASCII shape, never digest authenticity.</summary>
    [Theory]
    [InlineData(0, 'a', false, Label = "empty")]
    [InlineData(63, 'a', false, Label = "short")]
    [InlineData(65, 'a', false, Label = "long")]
    [InlineData(64, 'a', true, Label = "lowercase-a")]
    [InlineData(64, 'f', true, Label = "lowercase-f")]
    [InlineData(64, '0', true, Label = "ascii-digit")]
    [InlineData(64, 'A', false, Label = "uppercase")]
    [InlineData(64, 'g', false, Label = "non-hex-letter")]
    [InlineData(64, '\u0661', false, Label = "non-ascii-digit")]
    [InlineData(64, '\0', false, Label = "nul-character")]
    [InlineData(64, ' ', false, Label = "whitespace")]
    public void ShouldRecognizeLowerSha256WhenExactLexicalShapeIsChecked(int length, char character, bool expected)
    {
        // Given: PROTOCOL-001 fixes 64 lowercase hex characters; adjacent lengths and alphabets are invalid.
        string candidate = new(character, length);
        // When: The common checking-only leaf inspects the string without hashing or normalizing it.
        bool valid = HexDigestFormat.IsLowerSha256(candidate);
        // Then: Only the exact lexical grammar passes; no relationship to associated bytes is claimed.
        Assert.Equal(expected, valid);
    }

    /// <summary>A nullable predicate leaves every caller's existing null or domain exception in that caller.</summary>
    [Fact]
    public void ShouldReturnFalseWhenDigestFormatCandidateIsNull()
    {
        // Given: No digest string is supplied to the shared nullable-string predicate.
        string? candidate = null;
        // When: It checks format without choosing a caller's exception policy.
        bool valid = HexDigestFormat.IsLowerSha256(candidate);
        // Then: Absence is false, not a shared thrown exception or accepted empty identity.
        Assert.False(valid);
    }

    /// <summary>The capability owner keeps its domain exception instead of inheriting a shared null policy.</summary>
    [Fact]
    public void ShouldKeepCapabilityExceptionWhenRequiredDigestIsMissing()
    {
        // Given: A required capability digest is absent, with its caller-provided parameter identity.
        // When: The existing capability guard chooses how to reject that missing value.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            CapabilityContractValidation.RequireSha256(null!, "evidenceSha256")
        );
        // Then: It remains the exact domain exception type and parameter, not ArgumentNullException.
        Assert.Equal("evidenceSha256", error.ParamName);
        Assert.StartsWith("Value must be lowercase SHA-256.", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Every digit and lowercase hex letter may occur in an otherwise exact digest spelling.</summary>
    [Fact]
    public void ShouldAcceptMixedLowercaseHexWhenDigestHasExactWidth()
    {
        // Given: Four complete repetitions of the 16-character lowercase hexadecimal alphabet.
        const string Candidate = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        // When: The common leaf checks its exact PROTOCOL-001 representation.
        bool valid = HexDigestFormat.IsLowerSha256(Candidate);
        // Then: Valid lexical form is accepted without computing a digest or checking any payload.
        Assert.True(valid);
    }

    /// <summary>Invalid characters are rejected throughout the string, not only in its prefix.</summary>
    [Theory]
    [InlineData(0, 'A', Label = "invalid-first-character")]
    [InlineData(31, 'g', Label = "invalid-interior-character")]
    [InlineData(63, '`', Label = "invalid-last-character")]
    public void ShouldRejectDigestWhenAnyCharacterLeavesLowercaseHex(int index, char character)
    {
        // Given: An exact-width lowercase digest with one adjacent invalid character at a stated position.
        char[] characters = new string('a', 64).ToCharArray();
        characters[index] = character;
        // When: The common predicate scans the complete candidate.
        bool valid = HexDigestFormat.IsLowerSha256(new string(characters));
        // Then: A malformed first, interior or last character cannot be overlooked.
        Assert.False(valid);
    }

    /// <summary>Proves positive-u64 values have one canonical spelling.</summary>
    [Theory]
    [InlineData("0", Label = "zero")]
    [InlineData("01", Label = "leading_zero")]
    [InlineData("-1", Label = "negative")]
    [InlineData("18446744073709551616", Label = "overflow")]
    public void ShouldRejectWhenPositiveUInt64IsNotCanonical(string value)
    {
        // Given: A malformed positive-u64 spelling
        void Construct()
        {
            _ = new NativeMatrixTileShape(value, "1", "1");
        }

        // When: A numeric capability value is created
        ArgumentException error = Assert.Throws<ArgumentException>(Construct);

        // Then: The noncanonical value is rejected
        Assert.Contains("positive-u64", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves matrix tile arrays use numeric tuple order, not lexical order.</summary>
    [Fact]
    public void ShouldAcceptWhenTileShapesUseAscendingNumericTupleOrder()
    {
        // Given: Numerically ordered shapes whose decimal strings have different widths
        CapabilityEvidenceReference evidence = CapabilityResultTestData.CreateRuntimeEvidence(
            CapabilityResultTestData.CreateDeviceKey()
        );
        IReadOnlyList<NativeMatrixTileShape> shapes = [new("2", "8", "8"), new("10", "1", "1")];

        // When: A claimed matrix route validates its reported tile collection
        InstructionRoute route = new(
            "bf16",
            "matrix_engine",
            "matrix",
            true,
            CapabilityFactSlot.Reported(shapes, evidence)
        );

        // Then: Numeric tuple order is retained exactly
        Assert.Equal("2", route.NativeMatrixTileShapes.Value![0].Rows);
        Assert.Equal("10", route.NativeMatrixTileShapes.Value[1].Rows);
    }

    /// <summary>Proves duplicate matrix tile shapes are invalid.</summary>
    [Fact]
    public void ShouldRejectWhenTileShapesAreDuplicated()
    {
        // Given: A reported tile collection containing one duplicate tuple
        CapabilityEvidenceReference evidence = CapabilityResultTestData.CreateRuntimeEvidence(
            CapabilityResultTestData.CreateDeviceKey()
        );
        IReadOnlyList<NativeMatrixTileShape> shapes = [new("8", "8", "8"), new("8", "8", "8")];

        // When: A matrix instruction route validates its tile collection
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            new InstructionRoute("bf16", "matrix_engine", "matrix", true, CapabilityFactSlot.Reported(shapes, evidence))
        );

        // Then: Uniqueness and canonical ordering reject the duplicate
        Assert.Contains("unique", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Proves a not-applicable reason is owned by its false registration.</summary>
    [Fact]
    public void ShouldRejectWhenNotApplicableReasonDiffersFromRegistration()
    {
        // Given: A false vector-route predicate paired with a foreign reason
        CapabilityPredicateRegistration vector = CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent;
        CapabilityPredicateReference reference = new(vector.PredicateId, false);

        // When: A not-applicable slot is created
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            CapabilityFactSlot.NotApplicable<string>("foreign_reason", reference)
        );

        // Then: The registration-owned reason is enforced
        Assert.Contains("registration-owned", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves evidence detaches its producer argv from callers.</summary>
    [Fact]
    public void ShouldCaptureProducerArgumentsWhenEvidenceIsCreated()
    {
        // Given: Runtime evidence constructed from a mutable producer argv
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        List<string> arguments = ["capability-probe"];
        CapabilityEvidenceReference evidence = CapabilityEvidenceReference.RuntimeQuery(
            "evidence/capabilities.json",
            "application/json",
            "1",
            CapabilityResultTestData.Sha256,
            "/predicate_value",
            arguments,
            CapabilityResultTestData.Sha256,
            CapabilityResultTestData.Sha256,
            key
        );

        // When: The caller changes the source argument list
        arguments[0] = "changed";

        // Then: Evidence retains the exact original shell-free argv
        Assert.Equal("capability-probe", Assert.Single(evidence.ProducerArgv));
    }
}
