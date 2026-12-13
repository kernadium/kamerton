using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedReset;

/// <summary>Checks one parameter's snapshot against its descriptor, the optimizer variant and the role.</summary>
/// <typeparam name="TDescriptor">The engine's parameter descriptor.</typeparam>
internal delegate void CompletedResetEntryCheck<in TDescriptor>(
    TDescriptor expected,
    CompletedResetParameterSnapshot actual,
    string optimizerVariantId,
    string role
)
    where TDescriptor : IGraphParameterMetadata;

/// <summary>
/// The authentication of a completed-reset state snapshot that does not depend on the engine: its authority, one entry
/// per planned parameter, its cohort products, its generation ledger and its last reset event. An engine with its own
/// optimizer payloads replaces the entry check and adds a check of the cohort products.
/// </summary>
internal static class CompletedResetSnapshotChecks
{
    /// <summary>Authenticates the snapshot against the configuration and the plan.</summary>
    /// <param name="configuration">The admitted configuration the snapshot must belong to.</param>
    /// <param name="parameterPlan">The engine's plan, in canonical parameter order.</param>
    /// <param name="snapshot">The snapshot to authenticate.</param>
    /// <param name="role">Names the snapshot in the refusal text.</param>
    /// <param name="requireEntry">
    /// The check of one parameter's entry; <see cref="RequireEntry{TDescriptor}"/> when null.
    /// </param>
    /// <param name="requireOptimizerProducts">An extra check of the cohort products; none when null.</param>
    internal static void RequireInventory<TDescriptor>(
        IAdmittedConfiguration configuration,
        IReadOnlyList<TDescriptor> parameterPlan,
        CompletedResetStateSnapshot snapshot,
        string role,
        CompletedResetEntryCheck<TDescriptor>? requireEntry = null,
        Action<IAdmittedConfiguration, CompletedResetCohortSnapshot>? requireOptimizerProducts = null
    )
        where TDescriptor : IGraphParameterMetadata
    {
        OptimizerConfiguration optimizer = configuration.OptimizerConfiguration
            ?? throw Failure(
                CompletedResetValidationRule.InputAuthentication,
                "Completed-reset validation requires an optimizer configuration."
            );
        string expectedVariant = OptimizerVariantContract.GetId(optimizer.OptimizerVariant);
        CompletedResetSnapshotStructuralAuthentication.RequireAuthority(
            snapshot.Schema,
            CompletedResetStateSnapshot.SchemaId,
            snapshot.ConfigurationSha256,
            configuration.ConfigurationSha256,
            snapshot.OptimizerVariantId,
            expectedVariant,
            snapshot.ParameterGenerationId,
            snapshot.Parameters.Count,
            parameterPlan.Count,
            role
        );

        CompletedResetEntryCheck<TDescriptor> checkEntry = requireEntry ?? RequireEntry;
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            checkEntry(parameterPlan[parameterIndex], snapshot.Parameters[parameterIndex], expectedVariant, role);
        }

        RequireCohorts(configuration.ModelConfiguration, snapshot.Cohorts, role);
        requireOptimizerProducts?.Invoke(configuration, snapshot.Cohorts);
        RequireLedger(configuration.ModelConfiguration, snapshot.Ledger, role);
        if (snapshot.LastResetEvent is CompletedResetEventSnapshot resetEvent)
        {
            RequireCanonicalPayloadDigest(
                resetEvent.CanonicalPayload,
                resetEvent.PayloadSha256,
                string.Concat(role, " reset event"),
                CompletedResetValidationRule.SnapshotPayload
            );
        }
    }

    /// <summary>The entry of an AdamW-owned parameter: its payload and both moments.</summary>
    internal static void RequireEntry<TDescriptor>(
        TDescriptor expected,
        CompletedResetParameterSnapshot actual,
        string optimizerVariantId,
        string role
    )
        where TDescriptor : IGraphParameterMetadata
    {
        RequireParameter(expected, actual, role);
        RequireMoments(expected, actual, optimizerVariantId, role);
    }

    /// <summary>The identity and finite binary32 payload of one parameter.</summary>
    internal static void RequireParameter(
        IGraphParameterMetadata expected,
        CompletedResetParameterSnapshot actual,
        string role
    )
    {
        CompletedResetSnapshotStructuralAuthentication.RequireParameterInventory(
            actual.CanonicalName,
            expected.Name.CanonicalName,
            EqualDimensions(actual.Dimensions, expected.Shape),
            role
        );

        RequireBinary32Payload(
            actual.Parameter,
            checked((int)expected.Shape.ElementCount),
            string.Concat(role, " parameter"),
            CompletedResetValidationRule.SnapshotPayload
        );
        RequireFinite(actual.Parameter.Bits, requireNonnegative: false, role: "parameter");
    }

    /// <summary>Both moments of one parameter in the representation its optimizer variant selects.</summary>
    internal static void RequireMoments(
        IGraphParameterMetadata expected,
        CompletedResetParameterSnapshot actual,
        string optimizerVariantId,
        string role
    )
    {
        int elementCount = checked((int)expected.Shape.ElementCount);
        string expectedRepresentation = ExpectedRepresentation(optimizerVariantId, expected);
        RequireMoment(actual.FirstMoment, expectedRepresentation, elementCount, expected, role);
        RequireMoment(actual.SecondMoment, expectedRepresentation, elementCount, expected, role);
        if (string.Equals(expectedRepresentation, Binary32Representation, StringComparison.Ordinal))
        {
            RequireFinite(actual.FirstMoment.Binary32!.Bits, requireNonnegative: false, role: "first moment");
            RequireFinite(actual.SecondMoment.Binary32!.Bits, requireNonnegative: true, role: "second moment");
        }
    }

    /// <summary>Every value is finite, and nonnegative when asked.</summary>
    internal static void RequireFinite(IReadOnlyList<int> bits, bool requireNonnegative, string role)
    {
        for (int index = 0; index < bits.Count; index++)
        {
            float value = BitConverter.Int32BitsToSingle(bits[index]);
            if (!float.IsFinite(value) || (requireNonnegative && value < 0.0F))
            {
                throw Failure(
                    CompletedResetValidationRule.SnapshotFiniteDomain,
                    $"Completed-reset {role} payload is outside its finite domain."
                );
            }
        }
    }

    private static void RequireMoment(
        CompletedResetMomentSnapshot moment,
        string expectedRepresentation,
        int elementCount,
        IGraphParameterMetadata descriptor,
        string role
    )
    {
        CompletedResetSnapshotStructuralAuthentication.RequireMomentShape(
            moment.RepresentationId,
            expectedRepresentation,
            moment.Binary32 is not null,
            moment.Codes is not null,
            moment.Scales is not null,
            Binary32Representation,
            role
        );

        if (string.Equals(expectedRepresentation, Binary32Representation, StringComparison.Ordinal))
        {
            RequireBinary32Payload(
                moment.Binary32!,
                elementCount,
                string.Concat(role, " moment"),
                CompletedResetValidationRule.SnapshotPayload
            );
            return;
        }

        int scaleCount = checked(
            (int)(
                (descriptor.Shape.ElementCount / BlockwiseQ8BlockSize)
                + (descriptor.Shape.ElementCount % BlockwiseQ8BlockSize == 0 ? 0UL : 1UL)
            )
        );
        RequireBytePayload(
            moment.Codes!,
            elementCount,
            string.Concat(role, " moment code"),
            CompletedResetValidationRule.SnapshotPayload
        );
        RequireBinary32Payload(
            moment.Scales!,
            scaleCount,
            string.Concat(role, " moment scale"),
            CompletedResetValidationRule.SnapshotPayload
        );
        RequireFinite(moment.Scales!.Bits, requireNonnegative: true, role: "moment scale");
    }

    private static void RequireCohorts(
        ModelConfiguration configuration,
        CompletedResetCohortSnapshot cohorts,
        string role
    )
    {
        int expectedCount = checked((int)ExpectedCohortCount(configuration));
        RequireBinary32Payload(
            cohorts.FirstBetaProduct,
            expectedCount,
            string.Concat(role, " first-beta cohort"),
            CompletedResetValidationRule.SnapshotPayload
        );
        RequireBinary32Payload(
            cohorts.SecondBetaProduct,
            expectedCount,
            string.Concat(role, " second-beta cohort"),
            CompletedResetValidationRule.SnapshotPayload
        );
        RequireProductDomain(cohorts.FirstBetaProduct.Bits, role);
        RequireProductDomain(cohorts.SecondBetaProduct.Bits, role);
    }

    /// <summary>
    /// Every cohort product is a finite value of the closed unit interval; negative zero is outside it.
    /// </summary>
    internal static void RequireProductDomain(IReadOnlyList<int> bits, string role)
    {
        for (int index = 0; index < bits.Count; index++)
        {
            float value = BitConverter.Int32BitsToSingle(bits[index]);
            if (!float.IsFinite(value) || bits[index] == int.MinValue || value is < 0.0F or > 1.0F)
            {
                throw Failure(
                    CompletedResetValidationRule.SnapshotFiniteDomain,
                    $"The {role} cohort product leaves its exact closed-unit domain."
                );
            }
        }
    }

    private static void RequireLedger(
        ModelConfiguration configuration,
        CompletedResetLedgerSnapshot ledger,
        string role
    )
    {
        RequireCanonicalPayloadDigest(
            ledger.CanonicalPayload,
            ledger.PayloadSha256,
            string.Concat(role, " reset ledger"),
            CompletedResetValidationRule.SnapshotPayload
        );
        CompletedResetSnapshotStructuralAuthentication.RequireLedgerLineageIdentity(
            ledger.InitializationIdentitySha256,
            role
        );

        RequireLedgerEntries(configuration, ledger.Entries, role);
    }

    /// <summary>
    /// Entries are strictly increasing by coordinate, inside the model, with generations in the PRNG domain.
    /// </summary>
    internal static void RequireLedgerEntries(
        ModelConfiguration configuration,
        IReadOnlyList<CompletedResetLedgerEntrySnapshot> entries,
        string role
    )
    {
        CompletedResetLedgerEntrySnapshot? prior = null;
        foreach (CompletedResetLedgerEntrySnapshot entry in entries)
        {
            RequireLedgerEntry(configuration, prior, entry, role);
            prior = entry;
        }
    }

    private static void RequireLedgerEntry(
        ModelConfiguration configuration,
        CompletedResetLedgerEntrySnapshot? prior,
        CompletedResetLedgerEntrySnapshot entry,
        string role
    )
    {
        bool ordered =
            prior is null
            || entry.BlockNumber > prior.BlockNumber
            || (entry.BlockNumber == prior.BlockNumber && entry.IntermediateIndex > prior.IntermediateIndex);
        if (
            !ordered
            || entry.BlockNumber < 0
            || entry.BlockNumber >= configuration.BlockCount
            || entry.IntermediateIndex < 0
            || entry.IntermediateIndex >= configuration.IntermediateWidth
            || entry.ResetGeneration is < 1 or > MaximumResetGeneration
        )
        {
            throw Failure(
                CompletedResetValidationRule.LedgerDomain,
                $"The {role} reset ledger extent or domain is invalid."
            );
        }
    }
}
