using System;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>
/// Checks the exact derived discrete gate and cancellation exemptions from retained selected graph rows.
/// </summary>
internal static class RetainedBFloat16Gate
{
    internal static TensorComparisonGate? Read(JsonElement row, string mode, ComparisonSequence<ulong> shape)
    {
        JsonElement gate = row.GetProperty("bfloat16_discrete_gate");
        JsonElement exemptions = row.GetProperty("cancellation_exempt_flat_indices");
        SnapshotJson.RequireArray(exemptions);
        if (mode == "fp32")
        {
            return gate.ValueKind == JsonValueKind.Null && exemptions.GetArrayLength() == 0
                ? null
                : throw new JsonException("Fp32 tolerance rows cannot carry a bf16 discrete gate or exemptions.");
        }
        SnapshotJson.RequireFields(
            gate,
            "tensor_kappa2",
            "exact_zero_reduction",
            "reduction_extent",
            "element_count",
            "allowed_fraction",
            "allowed_fraction_numerator",
            "allowed_fraction_denominator",
            "maximum_discriminating_fraction",
            "permitted_count",
            "maximum_non_exempt_code_distance",
            "physical_reason_ids"
        );
        foreach (string field in new[] { "tensor_kappa2", "exact_zero_reduction", "reduction_extent" })
        {
            SnapshotJson.RequireEqual(
                gate.GetProperty(field),
                row.GetProperty("local_reduction").GetProperty(field),
                "bf16 gate " + field
            );
        }
        ulong elementCount = 1;
        foreach (ulong dimension in shape)
        {
            elementCount = checked(elementCount * dimension);
        }
        ValidateFraction(gate, elementCount);
        double[] floors = ToleranceNumbers.Tensor(row.GetProperty("per_coordinate_concrete_absolute_floors"), shape);
        double[] quantums = ToleranceNumbers.Tensor(
            row.GetProperty("store_floor").GetProperty("per_coordinate_absolute_quantums"),
            shape
        );
        // TOL-001: a coordinate is cancellation-exempt exactly when its floor exceeds two store quantums.
        int[] expected = [.. Enumerable.Range(0, floors.Length).Where(index => floors[index] > 2 * quantums[index])];
        int[] observed = [.. exemptions.EnumerateArray().Select(value => checked((int)ToleranceNumbers.Count(value)))];
        return observed.SequenceEqual(expected)
            ? new TensorComparisonGate(
                ToleranceNumbers.Count(gate.GetProperty("permitted_count")),
                gate.GetProperty("maximum_non_exempt_code_distance").GetInt32(),
                new ComparisonSequence<int>(observed)
            )
            : throw new JsonException(
                "Bf16 cancellation exemptions must be the exact retained floor-to-quantum derivation."
            );
    }

    private static void ValidateFraction(JsonElement gate, ulong elementCount)
    {
        bool exactZero = gate.GetProperty("exact_zero_reduction").GetBoolean();
        double? kappa = ToleranceNumbers.OptionalNonnegative(gate.GetProperty("tensor_kappa2"));
        if (exactZero ? kappa is not null : kappa is null or 0)
        {
            throw new JsonException("Bf16 gate retains unresolved kappa only for an exact-zero reduction.");
        }
        ulong extent = gate.GetProperty("reduction_extent").GetUInt64();
        if (extent == 0 || ToleranceNumbers.Count(gate.GetProperty("element_count")) != elementCount)
        {
            throw new JsonException("Bf16 gate must have its positive extent and exact element count.");
        }
        ExactDyadic exact = ExactDyadic.From(kappa ?? 0);
        // TOL-001: allowed fraction = 2 × kappa₂ × reduction_extent × (2^-8)².
        // Derived: squared bf16 unit roundoff contributes the exact denominator 2^16 = 65536.
        BigInteger numerator = 2 * exact.Integer * extent;
        BigInteger denominator = 65536;
        if (exact.Exponent < 0)
        {
            denominator <<= -exact.Exponent;
        }
        else
        {
            numerator <<= exact.Exponent;
        }
        BigInteger common = BigInteger.GreatestCommonDivisor(numerator, denominator);
        numerator /= common;
        denominator /= common;
        // Integer ceiling: ceil(element_count × numerator / denominator), without floating rounding.
        BigInteger permitted = (numerator * elementCount + denominator - 1) / denominator;
        double fraction = new ExactDyadic(numerator, -checked((int)denominator.GetBitLength()) + 1).ToNearest();
        RequireDerivedValues(gate, numerator, denominator, permitted, fraction);
    }

    private static void RequireDerivedValues(
        JsonElement gate,
        BigInteger numerator,
        BigInteger denominator,
        BigInteger permitted,
        double fraction
    )
    {
        // TOL-001 nondiscrimination cap 1/8 and non-exempt distance rail two are protected constants.
        if (
            numerator * 8 > denominator
            || ToleranceNumbers.DecimalInteger(gate.GetProperty("allowed_fraction_numerator")) != numerator
            || ToleranceNumbers.DecimalInteger(gate.GetProperty("allowed_fraction_denominator")) != denominator
            || ToleranceNumbers.Count(gate.GetProperty("permitted_count")) != permitted
        )
        {
            throw new JsonException(
                "Bf16 discrete allowance or permitted mismatch count differs from its exact derived fraction."
            );
        }
        if (
            ToleranceNumbers.Nonnegative(gate.GetProperty("allowed_fraction")) != fraction
            || ToleranceNumbers.Nonnegative(gate.GetProperty("maximum_discriminating_fraction")) != 0.125
            || gate.GetProperty("maximum_non_exempt_code_distance").GetInt32() != 2
            || !gate.GetProperty("physical_reason_ids")
                .EnumerateArray()
                .Select(SelftestComparisonRecords.Text)
                .SequenceEqual(["bf16_any_mismatch_fraction", "bf16_non_exempt_code_distance"])
        )
        {
            throw new JsonException(
                "Bf16 discrete rail or physical-reason metadata differs from the selected contract."
            );
        }
    }
}
