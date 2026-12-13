using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics.CompletedReset;
using static Kamerton.TestSupport.CompletedReset.CompletedResetTestMutations;

namespace Kamerton.Educational.Tests.CompletedReset;

internal static class CompletedResetValidationForgeryTestData
{
    internal static CompletedResetValidationRequest Mutate(CompletedResetValidationRequest valid, string mutation)
    {
        if (mutation == "input_authentication")
        {
            return valid with { ExpectedActionIdentitySha256 = null! };
        }

        if (mutation == "event_plan_binding")
        {
            return valid with { ResetPlan = MutatePlan(valid.ResetPlan, changeCoordinate: false) };
        }

        if (mutation == "event_slice_inventory")
        {
            return valid with { ResetPlan = MutatePlan(valid.ResetPlan, changeCoordinate: true) };
        }

        if (mutation == "material_replay")
        {
            return valid with { MaterialReplay = new MissingCompletedResetMaterialReplay() };
        }

        CompletedResetStateSnapshot source = valid.After.CaptureAuthenticated();
        ParameterShapePlan plan = ParameterShapePlan.Create(valid.Configuration.ModelConfiguration);
        return valid with
        {
            After = new FixedCompletedResetMutationSnapshotSource(ForgeSnapshot(plan, source, mutation)),
        };
    }

    private static DiagnosticResetPlan MutatePlan(DiagnosticResetPlan source, bool changeCoordinate)
    {
        NeuronCoordinate[] selections = new NeuronCoordinate[source.Selections.Count];
        for (int index = 0; index < selections.Length; index++)
        {
            NeuronCoordinate selection = source.Selections[index];
            selections[index] = new NeuronCoordinate(
                selection.BlockNumber,
                changeCoordinate && index == 0
                    ? (selection.IntermediateIndex == 0 ? 1 : 0)
                    : selection.IntermediateIndex
            );
        }

        return new DiagnosticResetPlan(
            changeCoordinate ? source.ConfigurationSha256 : AlternateSha256(source.ConfigurationSha256),
            source.InspectionIdentitySha256,
            source.PolicyIdentitySha256,
            selections
        );
    }

    private static CompletedResetStateSnapshot ForgeSnapshot(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot source,
        string mutation
    )
    {
        return mutation switch
        {
            var value when value.StartsWith("snapshot_", StringComparison.Ordinal) => ForgeSnapshotSchema(
                source,
                value
            ),
            var value when value.StartsWith("ledger_", StringComparison.Ordinal) => ForgeLedger(plan, source, value),
            _ => Replace(source, resetEvent: ForgeEvent(source.LastResetEvent!, mutation)),
        };
    }

    private static CompletedResetStateSnapshot ForgeSnapshotSchema(CompletedResetStateSnapshot source, string mutation)
    {
        CompletedResetParameterSnapshot[] parameters = Copy(source.Parameters);
        CompletedResetCohortSnapshot cohorts = source.Cohorts;
        string optimizerVariantId = source.OptimizerVariantId;
        if (mutation == "snapshot_authority_variant")
        {
            optimizerVariantId = optimizerVariantId == "adamw32" ? "hybrid_blockwise_adamw8bit" : "adamw32";
        }
        else if (mutation == "snapshot_inventory_name")
        {
            CompletedResetParameterSnapshot parameter = parameters[0];
            parameters[0] = ReplaceParameterName(parameter);
        }
        else if (mutation == "snapshot_representation")
        {
            CompletedResetParameterSnapshot parameter = parameters[0];
            parameters[0] = new CompletedResetParameterSnapshot(
                parameter.CanonicalName,
                Copy(parameter.Dimensions),
                parameter.Parameter,
                parameter.FirstMoment with
                {
                    RepresentationId = "forged",
                },
                parameter.SecondMoment
            );
        }
        else if (mutation == "snapshot_payload_extent")
        {
            int[] shortened = Copy(cohorts.FirstBetaProduct.Bits);
            Array.Resize(ref shortened, shortened.Length - 1);
            cohorts = cohorts with { FirstBetaProduct = Binary32(shortened) };
        }
        else if (mutation == "snapshot_finite_domain")
        {
            int[] invalid = Copy(cohorts.FirstBetaProduct.Bits);
            invalid[0] = BitConverter.SingleToInt32Bits(1.5F);
            cohorts = cohorts with { FirstBetaProduct = Binary32(invalid) };
        }
        else if (mutation == "snapshot_payload_digest")
        {
            CompletedResetParameterSnapshot parameter = parameters[0];
            parameters[0] = new CompletedResetParameterSnapshot(
                parameter.CanonicalName,
                Copy(parameter.Dimensions),
                new CompletedResetBinary32Payload(
                    Copy(parameter.Parameter.Bits),
                    AlternateSha256(parameter.Parameter.Sha256)
                ),
                parameter.FirstMoment,
                parameter.SecondMoment
            );
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(mutation));
        }

        return Replace(source, parameters, cohorts, optimizerVariantId: optimizerVariantId);
    }

    private static CompletedResetParameterSnapshot ReplaceParameterName(CompletedResetParameterSnapshot parameter)
    {
        return new CompletedResetParameterSnapshot(
            string.Concat(parameter.CanonicalName, ".forged"),
            Copy(parameter.Dimensions),
            parameter.Parameter,
            parameter.FirstMoment,
            parameter.SecondMoment
        );
    }

    private static CompletedResetStateSnapshot ForgeLedger(
        ParameterShapePlan plan,
        CompletedResetStateSnapshot source,
        string mutation
    )
    {
        CompletedResetLedgerSnapshot ledger = source.Ledger;
        CompletedResetEventSnapshot resetEvent = source.LastResetEvent!;
        if (mutation == "ledger_domain")
        {
            string invalidIdentity = string.Concat("g", ledger.InitializationIdentitySha256.AsSpan(1));
            byte[] payload = ReplaceAscii(
                ledger.CanonicalPayload,
                ledger.InitializationIdentitySha256,
                invalidIdentity
            );
            ledger = new CompletedResetLedgerSnapshot(
                invalidIdentity,
                ledger.Entries,
                payload,
                CompletedResetValidationPrimitives.HashBytes(payload)
            );
            return Replace(source, ledger: ledger);
        }

        CompletedResetLedgerEntrySnapshot[] entries = AdvanceSelectedEntry(
            ledger.Entries,
            resetEvent.SelectedSlices[0]
        );
        NeuronResetGenerationEntry[] authenticatedEntries = new NeuronResetGenerationEntry[entries.Length];
        for (int index = 0; index < entries.Length; index++)
        {
            authenticatedEntries[index] = new NeuronResetGenerationEntry(
                entries[index].BlockNumber,
                entries[index].IntermediateIndex,
                entries[index].ResetGeneration
            );
        }

        NeuronResetGenerationLedger forged = new(ledger.InitializationIdentitySha256, authenticatedEntries);
        byte[] canonical = NeuronResetGenerationLedgerCodec.Encode(plan, forged);
        ledger = new CompletedResetLedgerSnapshot(
            forged.InitializationEventIdentitySha256,
            entries,
            canonical,
            NeuronResetGenerationLedgerCodec.Hash(canonical)
        );
        resetEvent = ReauthenticateEvent(resetEvent, postLedgerSha256: ledger.PayloadSha256);
        return Replace(source, ledger: ledger, resetEvent: resetEvent);
    }

    private static CompletedResetLedgerEntrySnapshot[] AdvanceSelectedEntry(
        IReadOnlyList<CompletedResetLedgerEntrySnapshot> source,
        CompletedResetEventSliceSnapshot selected
    )
    {
        CompletedResetLedgerEntrySnapshot[] entries = new CompletedResetLedgerEntrySnapshot[source.Count];
        for (int index = 0; index < entries.Length; index++)
        {
            CompletedResetLedgerEntrySnapshot entry = source[index];
            entries[index] =
                entry.BlockNumber == selected.BlockNumber && entry.IntermediateIndex == selected.IntermediateIndex
                    ? entry with
                    {
                        ResetGeneration = checked(entry.ResetGeneration + 1),
                    }
                    : entry;
        }

        return entries;
    }

    private static CompletedResetEventSnapshot ForgeEvent(CompletedResetEventSnapshot source, string mutation)
    {
        if (mutation == "event_generation_binding")
        {
            return ReauthenticateEvent(
                source,
                preParameterGenerationId: AlternateSha256(source.PreParameterGenerationId)
            );
        }

        CompletedResetEventSliceSnapshot[] slices = Copy(source.SelectedSlices);
        if (mutation == "event_cohort_binding")
        {
            slices[0] = slices[0] with { UpdateCohortOrdinal = checked(slices[0].UpdateCohortOrdinal + 1) };
            return ReauthenticateEvent(source, slices);
        }

        ArgumentOutOfRangeException.ThrowIfNotEqual(mutation, "event_slice_digest");

        string original = slices[0].UpProjectionRowSha256;
        string invalid = string.Concat("g", original.AsSpan(1));
        slices[0] = slices[0] with { UpProjectionRowSha256 = invalid };
        byte[] payload = ReplaceAscii(source.CanonicalPayload, original, invalid);
        return SnapshotEvent(source, slices, payload);
    }
}
