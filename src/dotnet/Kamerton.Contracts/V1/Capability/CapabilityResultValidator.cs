using System;
using System.Collections.Generic;
using System.Linq;

namespace Kamerton.Contracts.V1.Capability;

internal static class CapabilityResultValidator
{
    private static readonly string[] DtypePredicateKinds =
    [
        "type_present",
        "library_accelerated",
        "native_matrix_core_on_this_device",
    ];

    internal static void Validate(CapabilitiesResult result)
    {
        if (!string.Equals(result.DtypeDenominatorId, ProtocolConstants.ContractId, StringComparison.Ordinal))
        {
            throw new ArgumentException("Dtype denominator identity must equal the engine protocol contract identity.");
        }

        ValidateDeviceOrder(result.DeviceRows);
        ValidateResidencyRows(result, result.TrainingStateResidency);
        if (result.ResidentForwardSequence is not null)
        {
            ValidateResidencyRows(result, result.ResidentForwardSequence);
        }
        ValidatePredicateOrder(result.PredicateRows);
        foreach (CapabilityPredicateRow predicateRow in result.PredicateRows)
        {
            ValidatePredicateRow(predicateRow, result);
        }

        foreach (CapabilityDeviceRow deviceRow in result.DeviceRows)
        {
            ValidateDeviceRow(deviceRow, result);
        }
    }

    private static void ValidateResidencyRows(CapabilitiesResult result, IReadOnlyList<TrainingStateResidencyRow> rows)
    {
        string? previousRoute = null;
        foreach (TrainingStateResidencyRow row in rows)
        {
            ExecutionConfiguration execution = row.ResolvedExecution;
            if (
                !result.DeviceRows.Any(device =>
                    device.EngineId == execution.EngineId
                    && device.BackendId == execution.BackendId
                    && device.ProviderId == execution.ProviderId
                    && device.DeviceId == execution.DeviceId
                )
            )
            {
                throw new ArgumentException(
                    "Training residency execution must belong to a declared capability device."
                );
            }
            string route = row.RouteSha256;
            if (previousRoute is not null && string.CompareOrdinal(previousRoute, route) >= 0)
            {
                throw new ArgumentException("Training residency routes must be unique and in route-digest order.");
            }
            previousRoute = route;
        }
    }

    private static void ValidateDeviceOrder(IReadOnlyList<CapabilityDeviceRow> rows)
    {
        for (int index = 1; index < rows.Count; index++)
        {
            if (CapabilityContractValidation.CompareDeviceKeys(rows[index - 1].DeviceKey, rows[index].DeviceKey) >= 0)
            {
                throw new ArgumentException("Device rows must have unique keys in ascending ordinal order.");
            }
        }
    }

    private static void ValidatePredicateOrder(IReadOnlyList<CapabilityPredicateRow> rows)
    {
        for (int index = 1; index < rows.Count; index++)
        {
            int comparison = CapabilityContractValidation.CompareDeviceKeys(
                rows[index - 1].DeviceKey,
                rows[index].DeviceKey
            );
            comparison =
                comparison != 0
                    ? comparison
                    : string.CompareOrdinal(rows[index - 1].PredicateId, rows[index].PredicateId);
            if (comparison >= 0)
            {
                throw new ArgumentException("Predicate rows must have unique keys in ascending ordinal order.");
            }
        }
    }

    private static void ValidatePredicateRow(CapabilityPredicateRow row, CapabilitiesResult result)
    {
        if (FindDevice(result.DeviceRows, row.DeviceKey) is null)
        {
            throw new ArgumentException("Every predicate row must resolve one device row.");
        }

        CapabilityPredicateRegistration registration = CapabilityRegistry.RequirePredicateRegistration(row.PredicateId);
        if (!string.Equals(registration.ProviderRouteId, row.DeviceKey.ProviderRouteId, StringComparison.Ordinal))
        {
            throw new ArgumentException("Predicate registration and device provider route must match.");
        }

        if (row.PredicateValue.IsNotClaimed)
        {
            return;
        }
        CapabilityEvidenceReference evidence = row.EvidenceReference!;

        if (!string.Equals(registration.EvaluationClassification, evidence.ProvenanceClass, StringComparison.Ordinal))
        {
            throw new ArgumentException("Predicate evidence class must equal its registration classification.");
        }

        CapabilityDeviceValidator.ValidatePredicateEvidence(row, result);
        if (
            ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics)
            && evidence.ProvenanceClass == "runtime_query"
        )
        {
            _ = CapabilityContractValidation.RequireSha256(evidence.QueryId!, nameof(evidence.QueryId));
        }
    }

    private static void ValidateDeviceRow(CapabilityDeviceRow row, CapabilitiesResult result)
    {
        ValidateDtypeDenominator(row.DtypeCapabilities);
        ValidatePredicateCompleteness(row, result);
        ValidateDtypePredicateEquality(row, result);
        CapabilityDeviceValidator.Validate(row, result);
    }

    private static void ValidateDtypeDenominator(IReadOnlyList<DtypeCapabilityRow> rows)
    {
        if (rows.Count != 2)
        {
            throw new ArgumentException("Dtype capabilities must contain exactly bf16, fp32 rows.");
        }

        for (int index = 0; index < rows.Count; index++)
        {
            if (rows[index].Dtype != (index == 0 ? "bf16" : "fp32"))
            {
                throw new ArgumentException("Dtype capabilities must be exactly bf16, fp32 in that order.");
            }
        }
    }

    private static void ValidatePredicateCompleteness(CapabilityDeviceRow device, CapabilitiesResult result)
    {
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            if (string.Equals(registration.ProviderRouteId, device.DeviceKey.ProviderRouteId, StringComparison.Ordinal))
            {
                _ = RequirePredicate(result, device.DeviceKey, registration.PredicateId);
            }
        }
    }

    private static void ValidateDtypePredicateEquality(CapabilityDeviceRow device, CapabilitiesResult result)
    {
        foreach (DtypeCapabilityRow dtypeRow in device.DtypeCapabilities)
        {
            foreach (string predicateKind in DtypePredicateKinds)
            {
                CapabilityPredicateRegistration registration = RequireDtypeRegistration(
                    device.DeviceKey.ProviderRouteId,
                    dtypeRow.Dtype,
                    predicateKind
                );
                CapabilityPredicateRow predicate = RequirePredicate(result, device.DeviceKey, registration.PredicateId);
                if (predicate.PredicateValue != dtypeRow.ValueForPredicateKind(predicateKind))
                {
                    throw new ArgumentException("Every dtype field must equal its exact same-device predicate row.");
                }
            }
        }
    }

    private static CapabilityPredicateRegistration RequireDtypeRegistration(
        string providerRouteId,
        string dtype,
        string predicateKind
    )
    {
        CapabilityPredicateRegistration? match = null;
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            bool matches =
                string.Equals(registration.ProviderRouteId, providerRouteId, StringComparison.Ordinal)
                && string.Equals(registration.Dtype, dtype, StringComparison.Ordinal)
                && string.Equals(registration.PredicateKind, predicateKind, StringComparison.Ordinal);
            if (matches && match is not null)
            {
                throw new ArgumentException("Dtype predicate registration is ambiguous.");
            }

            match = matches ? registration : match;
        }

        return match ?? throw new ArgumentException("Dtype predicate registration is missing.");
    }

    private static CapabilityDeviceRow? FindDevice(IReadOnlyList<CapabilityDeviceRow> rows, CapabilityDeviceKey key)
    {
        foreach (CapabilityDeviceRow row in rows)
        {
            if (row.DeviceKey == key)
            {
                return row;
            }
        }

        return null;
    }

    internal static CapabilityPredicateRow RequirePredicate(
        CapabilitiesResult result,
        CapabilityDeviceKey deviceKey,
        string predicateId
    )
    {
        CapabilityPredicateRow? match = null;
        foreach (CapabilityPredicateRow row in result.PredicateRows)
        {
            if (row.DeviceKey == deviceKey && string.Equals(row.PredicateId, predicateId, StringComparison.Ordinal))
            {
                if (match is not null)
                {
                    throw new ArgumentException("Predicate row key is duplicated.");
                }

                match = row;
            }
        }

        return match ?? throw new ArgumentException("Required predicate row is missing.");
    }
}
