using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Closed, typed refusal laws for exact completed-reset validation.</summary>
internal enum CompletedResetValidationRule
{
    InputAuthentication,
    SnapshotAuthority,
    SnapshotInventory,
    SnapshotRepresentation,
    SnapshotPayload,
    SnapshotFiniteDomain,
    LedgerDomain,
    EventActionIdentity,
    EventPlanBinding,
    EventGenerationBinding,
    EventSliceInventory,
    EventSliceDigest,
    LedgerAdvance,
    EventCohortBinding,
    MaterialReplay,
    UntouchedParameter,
    SelectedParameterMaterial,
    Binary32MomentImage,
    Q8MomentReplay,
    Q8MomentImage,
    CohortInventory,
    CohortValues,
}

/// <summary>Stable protocol spellings for the closed completed-reset rule set.</summary>
internal static class CompletedResetValidationRuleContract
{
    private const string Prefix = "diagnostics.completed_reset.";
    private static readonly string[] Suffixes =
    [
        "input_authentication",
        "snapshot_authority",
        "snapshot_inventory",
        "snapshot_representation",
        "snapshot_payload",
        "snapshot_finite_domain",
        "ledger_domain",
        "event_action_identity",
        "event_plan_binding",
        "event_generation_binding",
        "event_slice_inventory",
        "event_slice_digest",
        "ledger_advance",
        "event_cohort_binding",
        "material_replay",
        "untouched_parameter",
        "selected_parameter_material",
        "binary32_moment_image",
        "q8_moment_replay",
        "q8_moment_image",
        "cohort_inventory",
        "cohort_values",
    ];
    private static readonly ReadOnlyCollection<string> Ids = BuildIds();

    internal static IReadOnlyList<string> AllIds => Ids;

    internal static string GetId(CompletedResetValidationRule rule)
    {
        int index = (int)rule;
        return (uint)index < (uint)Suffixes.Length
            ? string.Concat(Prefix, Suffixes[index])
            : throw new ArgumentOutOfRangeException(
                nameof(rule),
                "Completed-reset validation rule is outside the closed set."
            );
    }

    private static ReadOnlyCollection<string> BuildIds()
    {
        CompletedResetValidationRule[] rules = Enum.GetValues<CompletedResetValidationRule>();
        string[] ids = new string[rules.Length];
        for (int index = 0; index < rules.Length; index++)
        {
            ids[index] = GetId(rules[index]);
        }

        return Array.AsReadOnly(ids);
    }
}
