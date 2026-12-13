using Kamerton.Contracts.V1.Configuration;
using Kamerton.TestSupport.CompletedReset;
using Xunit;

namespace Kamerton.Educational.Tests.CompletedReset;

/// <summary>Locks the shared Diagnostics reset-slice digest, which both engines' validators call.</summary>
public sealed class WhenCompletedResetSliceDigestIsComputed
{
    /// <summary>Verifies the frozen domain and exact little-endian binary32 known answer.</summary>
    [Fact]
    public void ShouldMatchFrozenKnownAnswerWhenBitsIncludeSignedZeroAndSubnormal()
    {
        // Given: The shared parameter name and lane bits, including signed zero and a subnormal.
        ParameterName parameterName = new(CompletedResetSliceDigestKat.ParameterCanonicalName);
        int[] bits = CompletedResetSliceDigestKat.CreateLaneBits();

        // When: The shared reset-slice digest primitive evaluates those inputs.
        string actual = Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives.HashResetSlice(
            parameterName,
            bits
        );

        // Then: The common KAT asserts both its domain and its computed digest.
        CompletedResetSliceDigestKat.AssertMatches(
            Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives.ResetSliceDigestDomain,
            actual
        );
    }
}
