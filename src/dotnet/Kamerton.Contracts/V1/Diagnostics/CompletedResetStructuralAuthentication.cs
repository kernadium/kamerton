using System;
using System.Globalization;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>
/// Authenticates event bindings whose correctness depends only on immutable contract values.
/// Ledger transitions, cohort addressing, and parameter material remain engine-owned.
/// </summary>
internal static class CompletedResetEventStructuralAuthentication
{
    internal static string ParameterSeedIdentity(ulong parameterSeed)
    {
        return string.Concat("0x", parameterSeed.ToString("x16", CultureInfo.InvariantCulture));
    }

    internal static void RequireActionIdentity(string? actionIdentitySha256, string? expectedActionIdentitySha256)
    {
        if (
            !HexDigestFormat.IsLowerSha256(expectedActionIdentitySha256)
            || !string.Equals(actionIdentitySha256, expectedActionIdentitySha256, StringComparison.Ordinal)
        )
        {
            throw Failure(
                CompletedResetValidationRule.EventActionIdentity,
                "Reset event does not bind the trusted action identity."
            );
        }
    }

    internal static void RequireGenerationBindings(
        string eventPreParameterGenerationId,
        string eventPostParameterGenerationId,
        string beforeParameterGenerationId,
        string afterParameterGenerationId,
        string eventPreLedgerSha256,
        string eventPostLedgerSha256,
        string beforeLedgerSha256,
        string afterLedgerSha256,
        string eventInitializationIdentitySha256,
        string beforeInitializationIdentitySha256,
        string afterInitializationIdentitySha256
    )
    {
        if (string.Equals(eventPreParameterGenerationId, eventPostParameterGenerationId, StringComparison.Ordinal))
        {
            throw Failure(
                CompletedResetValidationRule.EventGenerationBinding,
                "Completed reset must change the authenticated parameter generation."
            );
        }

        if (
            !string.Equals(eventPreParameterGenerationId, beforeParameterGenerationId, StringComparison.Ordinal)
            || !string.Equals(eventPostParameterGenerationId, afterParameterGenerationId, StringComparison.Ordinal)
            || !string.Equals(eventPreLedgerSha256, beforeLedgerSha256, StringComparison.Ordinal)
            || !string.Equals(eventPostLedgerSha256, afterLedgerSha256, StringComparison.Ordinal)
            || !string.Equals(
                eventInitializationIdentitySha256,
                beforeInitializationIdentitySha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                eventInitializationIdentitySha256,
                afterInitializationIdentitySha256,
                StringComparison.Ordinal
            )
        )
        {
            throw Failure(
                CompletedResetValidationRule.EventGenerationBinding,
                "Reset event does not bind the generations, ledgers, or lineage."
            );
        }
    }

    internal static void RequirePlanBindings(
        int selectedSliceCount,
        int plannedSelectionCount,
        string? eventPolicyIdentitySha256,
        string plannedPolicyIdentitySha256,
        string eventParameterSeed,
        string expectedParameterSeed,
        string planConfigurationSha256,
        string configurationSha256,
        string eventOptimizerVariantId,
        string expectedOptimizerVariantId,
        string beforeOptimizerVariantId,
        string afterOptimizerVariantId
    )
    {
        if (
            selectedSliceCount != plannedSelectionCount
            || !string.Equals(eventPolicyIdentitySha256, plannedPolicyIdentitySha256, StringComparison.Ordinal)
            || !string.Equals(eventParameterSeed, expectedParameterSeed, StringComparison.Ordinal)
            || !string.Equals(planConfigurationSha256, configurationSha256, StringComparison.Ordinal)
            || !string.Equals(eventOptimizerVariantId, expectedOptimizerVariantId, StringComparison.Ordinal)
            || !string.Equals(eventOptimizerVariantId, beforeOptimizerVariantId, StringComparison.Ordinal)
            || !string.Equals(eventOptimizerVariantId, afterOptimizerVariantId, StringComparison.Ordinal)
        )
        {
            throw Failure(
                CompletedResetValidationRule.EventPlanBinding,
                "Reset event does not bind the plan, policy, seed, or optimizer."
            );
        }
    }

    internal static void RequireSliceDigests(
        string? upProjectionRowSha256,
        string? gateProjectionRowSha256,
        string? downProjectionColumnSha256
    )
    {
        if (
            !HexDigestFormat.IsLowerSha256(upProjectionRowSha256)
            || !HexDigestFormat.IsLowerSha256(gateProjectionRowSha256)
            || !HexDigestFormat.IsLowerSha256(downProjectionColumnSha256)
        )
        {
            throw Failure(
                CompletedResetValidationRule.EventSliceDigest,
                "Reset event slice digests are not lowercase SHA-256 values."
            );
        }
    }

    private static DiagnosticException Failure(CompletedResetValidationRule rule, string message)
    {
        return new DiagnosticException(rule, message);
    }
}

/// <summary>
/// Authenticates snapshot schema and carrier shape independently of engine numerical validation.
/// Finite-domain checks, q8 eligibility, ledger addressing, and payload hashing remain engine-owned.
/// </summary>
internal static class CompletedResetSnapshotStructuralAuthentication
{
    internal static void RequireAuthority(
        string snapshotSchema,
        string expectedSchema,
        string snapshotConfigurationSha256,
        string configurationSha256,
        string snapshotOptimizerVariantId,
        string expectedOptimizerVariantId,
        string? parameterGenerationId,
        int parameterCount,
        int expectedParameterCount,
        string role
    )
    {
        if (
            !string.Equals(snapshotSchema, expectedSchema, StringComparison.Ordinal)
            || !string.Equals(snapshotConfigurationSha256, configurationSha256, StringComparison.Ordinal)
            || !string.Equals(snapshotOptimizerVariantId, expectedOptimizerVariantId, StringComparison.Ordinal)
            || !HexDigestFormat.IsLowerSha256(parameterGenerationId)
            || parameterCount != expectedParameterCount
        )
        {
            throw Failure(
                CompletedResetValidationRule.SnapshotAuthority,
                $"The {role} snapshot authority or parameter inventory is inconsistent."
            );
        }
    }

    internal static void RequireLedgerLineageIdentity(string? initializationIdentitySha256, string role)
    {
        if (!HexDigestFormat.IsLowerSha256(initializationIdentitySha256))
        {
            throw Failure(
                CompletedResetValidationRule.LedgerDomain,
                $"The {role} reset ledger lineage identity is invalid."
            );
        }
    }

    internal static void RequireMomentShape(
        string representationId,
        string expectedRepresentationId,
        bool hasBinary32,
        bool hasCodes,
        bool hasScales,
        string binary32RepresentationId,
        string role
    )
    {
        if (!string.Equals(representationId, expectedRepresentationId, StringComparison.Ordinal))
        {
            throw Failure(
                CompletedResetValidationRule.SnapshotRepresentation,
                $"The {role} optimizer moment representation is not admitted."
            );
        }

        bool binary32 = string.Equals(expectedRepresentationId, binary32RepresentationId, StringComparison.Ordinal);
        bool complete = binary32 ? hasBinary32 && !hasCodes && !hasScales : !hasBinary32 && hasCodes && hasScales;
        if (!complete)
        {
            string representation = binary32 ? "binary32" : "blockwise-q8";
            throw Failure(
                CompletedResetValidationRule.SnapshotRepresentation,
                $"The {role} {representation} moment schema is incomplete."
            );
        }
    }

    internal static void RequireParameterInventory(
        string actualCanonicalName,
        string expectedCanonicalName,
        bool dimensionsMatch,
        string role
    )
    {
        if (!string.Equals(expectedCanonicalName, actualCanonicalName, StringComparison.Ordinal) || !dimensionsMatch)
        {
            throw Failure(
                CompletedResetValidationRule.SnapshotInventory,
                $"The {role} snapshot inventory disagrees with the graph plan."
            );
        }
    }

    private static DiagnosticException Failure(CompletedResetValidationRule rule, string message)
    {
        return new DiagnosticException(rule, message);
    }
}
