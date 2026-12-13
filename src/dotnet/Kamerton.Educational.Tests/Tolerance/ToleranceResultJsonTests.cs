using System;
using System.Linq;
using System.Text;
using System.Text.Json;
using Kamerton.Diagnostics;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;

namespace Kamerton.Educational.Tests.Tolerance;

/// <summary>Exact installed result projection, independent of the deferred empirical comparison policy.</summary>
public sealed class ToleranceResultJsonTests
{
    /// <summary>Checks typed member serialization before reparsing can erase a boundary value.</summary>
    /// <param name="bits">Original typed binary64 bits.</param>
    /// <param name="expected">Independent ECMAScript shortest decimal.</param>
    [Theory]
    [InlineData(0x3e60000000000000UL, "2.9802322387695312e-8", Label = "typed-minus25")]
    [InlineData(0x0410000000000000UL, "4.1045368012983762e-289", Label = "typed-minus958")]
    public void ShouldRetainExactDoubleBitsWhenTypedDiagnosticMemberIsSerialized(ulong bits, string expected)
    {
        // Given: the exact binary64 value whose BCL round-trip formatter is independently known to shorten incorrectly
        NumericComparisonDiagnostic row = NumericComparison.Evaluate(
            "boundary",
            [0],
            [0],
            BitConverter.UInt64BitsToDouble(bits),
            null
        );

        // When: a typed result is projected, serialized and reparsed as the consumer sees it
        using JsonDocument json = JsonDocument.Parse(ToleranceResultJson.Serialize(Verdict(row)));
        JsonElement limit = json.RootElement.GetProperty("comparisons")[0].GetProperty("absolute_limit");

        // Then: both original binary64 bits and exact shortest decimal survive the entire writer path
        Assert.Equal(bits, BitConverter.DoubleToUInt64Bits(limit.GetDouble()));
        Assert.Equal(expected, limit.GetRawText());
    }

    /// <summary>NoEvidence is its own closed variant, retaining the exact original detail order.</summary>
    [Fact]
    public void ShouldRetainClosedNoEvidenceVariantWhenComparisonCannotClaimNumericalVerdict()
    {
        // Given: an unresolved installed-contract result with intentionally non-sorted tuple order
        ComparisonNoEvidence result = new(
            "unresolved_elementary_function_envelope",
            new ComparisonSequence<string>(["z", "a"])
        );

        // When: the existing wire members are projected without a numerical operation
        byte[] bytes = ToleranceResultJson.Serialize(result);

        // Then: there is no empty numerical verdict or fabricated pass and the retained order is unchanged
        Assert.Equal(
            "{\"detail_ids\":[\"z\",\"a\"],\"reason_id\":\"unresolved_elementary_function_envelope\",\"status\":\"no_evidence\"}",
            Encoding.UTF8.GetString(bytes)
        );
    }

    /// <summary>
    /// Preserves complete role order, absent relative/discrete members, and explicit zero instead of conflating them.
    /// </summary>
    [Fact]
    public void ShouldPreserveNullAndZeroWhenOrderedNumericalResultsAreProjected()
    {
        // Given: two existing predicate results with distinct absent and present-zero relative bounds
        NumericComparisonDiagnostic absent = NumericComparison.Evaluate("z", [1], [1], 0, null);
        NumericComparisonDiagnostic zero = NumericComparison.Evaluate("a", [1], [1], 0, 0);
        ToleranceComparisonVerdict result = new(
            new ComparisonSequence<NumericComparisonDiagnostic>([absent, zero]),
            new ComparisonSequence<string>(["exact_update_count"])
        );

        // When: only the typed members are serialized to canonical JSON
        using JsonDocument json = JsonDocument.Parse(ToleranceResultJson.Serialize(result));
        JsonElement[] rows = [.. json.RootElement.GetProperty("comparisons").EnumerateArray()];

        // Then: all sixteen members are present, optional nulls stay null, and exact failures preserve fail
        Assert.Equal("fail", json.RootElement.GetProperty("status").GetString());
        Assert.Equal(["z", "a"], rows.Select(row => row.GetProperty("comparison_id").GetString()));
        Assert.All(rows, row => Assert.Equal(16, row.EnumerateObject().Count()));
        Assert.Equal(JsonValueKind.Null, rows[0].GetProperty("relative_limit").ValueKind);
        Assert.Equal(0, rows[1].GetProperty("relative_limit").GetDouble());
        Assert.Equal(JsonValueKind.Null, rows[0].GetProperty("bf16_mismatch_count").ValueKind);
        Assert.Equal(JsonValueKind.Null, rows[0].GetProperty("first_violating_flat_index").ValueKind);
        Assert.Equal(JsonValueKind.Null, rows[0].GetProperty("max_abs_limit").ValueKind);
        Assert.Equal(JsonValueKind.Null, rows[0].GetProperty("elementwise_violation").ValueKind);
        Assert.Equal("exact_update_count", json.RootElement.GetProperty("exact_failure_reason_ids")[0].GetString());
    }

    /// <summary>
    /// Serializes populated per-element limit and coordinate violation without erasing signed values.
    /// </summary>
    [Fact]
    public void ShouldPreserveElementwiseViolationWhenCoordinateLimitFails()
    {
        // Given: a failed role carrying max_abs_limit and a signed coordinate violation
        NumericComparisonDiagnostic baseline = NumericComparison.Evaluate("weights", [-2], [-2.5], 0.1, null);
        NumericComparisonDiagnostic failed = baseline with
        {
            FailureReasonIds = new(["normwise_limit", "elementwise_limit"]),
            MaxAbsLimit = 0.05,
            ElementwiseViolation = new ElementwiseViolation(
                FlatIndex: 3,
                ElementIndex: new([1, 1]),
                Expected: -2.0,
                Actual: -2.5,
                AbsoluteError: 0.5,
                Limit: 0.05
            ),
        };

        // When: the closed PROTOCOL-001 projection serializes the failed row
        using JsonDocument json = JsonDocument.Parse(ToleranceResultJson.Serialize(Verdict(failed)));
        JsonElement row = json.RootElement.GetProperty("comparisons")[0];
        JsonElement violation = row.GetProperty("elementwise_violation");

        // Then: all sixteen top-level and six nested coordinate fields survive verbatim
        Assert.Equal(16, row.EnumerateObject().Count());
        Assert.Equal(0.05, row.GetProperty("max_abs_limit").GetDouble());
        Assert.Equal(6, violation.EnumerateObject().Count());
        Assert.Equal(3, violation.GetProperty("flat_index").GetInt32());
        Assert.Equal([1, 1], violation.GetProperty("element_index").EnumerateArray().Select(item => item.GetInt32()));
        Assert.Equal(-2.0, violation.GetProperty("expected").GetDouble());
        Assert.Equal(-2.5, violation.GetProperty("actual").GetDouble());
        Assert.Equal(0.5, violation.GetProperty("absolute_error").GetDouble());
        Assert.Equal(0.05, violation.GetProperty("limit").GetDouble());
    }

    /// <summary>
    /// Serializes actual discrete counts and failure order as JSON numbers, never strings or relabeled tuples.
    /// </summary>
    [Fact]
    public void ShouldRetainDiscreteCountsWhenBfloat16ComparisonFails()
    {
        // Given: an actual signed-zero mismatch with no numerical error or distance error
        BFloat16ComparisonInput gate = new(
            new ComparisonSequence<ushort>([0]),
            new ComparisonSequence<ushort>([0x8000]),
            0,
            2,
            new ComparisonSequence<int>([])
        );
        NumericComparisonDiagnostic comparison = NumericComparison.Evaluate("zero", [0], [-0.0], 0, null, gate);

        // When: the installed wire projection serializes its exact diagnostic members
        using JsonDocument json = JsonDocument.Parse(
            ToleranceResultJson.Serialize(
                new ToleranceComparisonVerdict(
                    new ComparisonSequence<NumericComparisonDiagnostic>([comparison]),
                    new ComparisonSequence<string>([])
                )
            )
        );
        JsonElement row = json.RootElement.GetProperty("comparisons")[0];

        // Then: mismatch, allowance, distance, first index and reason are all exact
        Assert.Equal(1, row.GetProperty("bf16_mismatch_count").GetInt32());
        Assert.Equal(0UL, row.GetProperty("bf16_permitted_mismatch_count").GetUInt64());
        Assert.Equal(0, row.GetProperty("maximum_nonexempt_bf16_code_distance").GetInt32());
        Assert.Equal(0, row.GetProperty("first_violating_flat_index").GetInt32());
        Assert.Equal("bf16_mismatch_count", row.GetProperty("failure_reason_ids")[0].GetString());
    }

    /// <summary>Invalid representational values are refused, not rounded, stringified or substituted.</summary>
    /// <param name="nonfinite">Whether this row changes a floating member rather than a count.</param>
    [Theory]
    [InlineData(false, Label = "negative-flat-index")]
    [InlineData(true, Label = "nonfinite-error-norm")]
    public void ShouldRejectInvalidProjectionWhenCountsOrFloatingMembersCannotBeRepresented(bool nonfinite)
    {
        // Given: a valid typed role with deliberately malformed source count and nonfinite members
        NumericComparisonDiagnostic valid = NumericComparison.Evaluate("tensor", [0], [0], 0, null);
        NumericComparisonDiagnostic changed = nonfinite
            ? valid with
            {
                Norms = valid.Norms with { ErrorNorm = double.PositiveInfinity },
            }
            : valid with
            {
                FirstViolatingFlatIndex = -1,
            };

        // When: the ordinary operation receives the supplied control.
        // Then: this independent malformed member refuses rather than inventing a different result.
        Exception? error = Record.Exception(() => ToleranceResultJson.Serialize(Verdict(changed)));
        if (nonfinite)
        {
            Assert.IsType<ArgumentException>(error);
        }
        else
        {
            Assert.IsType<JsonException>(error);
        }
    }

    /// <summary>An empty numerical result cannot supply a local passing verdict.</summary>
    [Fact]
    public void ShouldRejectPassingVerdictWhenNoComparisonWasExecuted()
    {
        // Given: no numerical work and no exact-law evidence.
        ToleranceComparisonVerdict result = new(new([]), new([]));
        // When: the result's closed wire projection is serialized.
        using JsonDocument json = JsonDocument.Parse(ToleranceResultJson.Serialize(result));
        // Then: zero work cannot be represented as pass.
        Assert.Equal("fail", json.RootElement.GetProperty("status").GetString());
    }

    /// <summary>The C# 14 closed result representation cannot serialize a null/default as a verdict.</summary>
    [Fact]
    public void ShouldRefuseDefaultResultWhenNoComparisonVariantWasConstructed()
    {
        // Given: no result variant was constructed.
        ToleranceComparisonResult? result = default;
        // When: the unchanged explicit wire projection is requested.
        // Then: there is no substituted no-evidence payload or numerical success.
        Assert.Throws<ArgumentNullException>(() => ToleranceResultJson.Serialize(result!));
    }

    private static ToleranceComparisonVerdict Verdict(NumericComparisonDiagnostic row)
    {
        return new(new ComparisonSequence<NumericComparisonDiagnostic>([row]), new ComparisonSequence<string>([]));
    }
}
