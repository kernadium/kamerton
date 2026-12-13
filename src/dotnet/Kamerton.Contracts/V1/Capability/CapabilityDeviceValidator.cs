using System;
using System.Linq;

namespace Kamerton.Contracts.V1.Capability;

internal static class CapabilityDeviceValidator
{
    internal static void Validate(CapabilityDeviceRow device, CapabilitiesResult result)
    {
        ValidateInstructionRoutes(device);
        ValidateTopology(device.Topology, device.DeviceKey, result);
        foreach (InstructionRoute route in device.InstructionRoutes)
        {
            ValidateFactSlot(route.NativeMatrixTileShapes, device.DeviceKey, result);
        }
    }

    internal static void ValidatePredicateEvidence(CapabilityPredicateRow predicate, CapabilitiesResult result)
    {
        ValidateEvidence(predicate.EvidenceReference!, predicate.DeviceKey, predicate, result);
    }

    private static void ValidateInstructionRoutes(CapabilityDeviceRow device)
    {
        foreach (InstructionRoute route in device.InstructionRoutes)
        {
            if (!device.DtypeCapabilities.Any(dtype => dtype.Dtype == route.Dtype))
            {
                throw new ArgumentException("Every instruction route must resolve one advertised dtype row.");
            }
        }

        for (int index = 1; index < device.InstructionRoutes.Count; index++)
        {
            InstructionRoute left = device.InstructionRoutes[index - 1];
            InstructionRoute right = device.InstructionRoutes[index];
            int comparison = CapabilityContractValidation
                .DtypeIndex(left.Dtype)
                .CompareTo(CapabilityContractValidation.DtypeIndex(right.Dtype));
            comparison =
                comparison != 0
                    ? comparison
                    : string.CompareOrdinal(left.InstructionMechanism, right.InstructionMechanism);
            if (comparison >= 0)
            {
                throw new ArgumentException("Instruction routes must have unique canonical keys in canonical order.");
            }
        }

        foreach (DtypeCapabilityRow dtype in device.DtypeCapabilities)
        {
            ValidateDtypeInstructionRoutes(dtype, device);
        }
    }

    private static void ValidateDtypeInstructionRoutes(DtypeCapabilityRow dtype, CapabilityDeviceRow device)
    {
        bool claimedMatrix = false;
        foreach (InstructionRoute route in device.InstructionRoutes)
        {
            if (route.Dtype == dtype.Dtype && route.MechanismKind == "matrix" && route.Claimed)
            {
                claimedMatrix = true;
            }

            if (
                route.Dtype == dtype.Dtype
                && route.MechanismKind == "vector"
                && route.Claimed
                && device.Topology.WaveWidth.SlotState != "reported"
            )
            {
                throw new ArgumentException("A claimed vector route requires a reported wave width.");
            }
        }

        if (claimedMatrix != dtype.NativeMatrixCoreOnThisDevice.IsTrue)
        {
            throw new ArgumentException("Native matrix capability must equal existence of a claimed matrix route.");
        }
    }

    private static void ValidateTopology(
        CapabilityTopology topology,
        CapabilityDeviceKey deviceKey,
        CapabilitiesResult result
    )
    {
        ValidateFactSlot(topology.ComputeUnitCount, deviceKey, result);
        ValidateFactSlot(topology.WaveWidth, deviceKey, result);
        ValidateFactSlot(topology.SharedMemorySize, deviceKey, result);
        ValidateCacheLevel(topology.CacheHierarchy.L1, deviceKey, result);
        ValidateCacheLevel(topology.CacheHierarchy.L2, deviceKey, result);
        ValidateCacheLevel(topology.CacheHierarchy.Llc, deviceKey, result);
    }

    private static void ValidateCacheLevel(CacheLevel level, CapabilityDeviceKey deviceKey, CapabilitiesResult result)
    {
        ValidateFactSlot(level.Capacity, deviceKey, result);
        ValidateFactSlot(level.LineSize, deviceKey, result);
    }

    private static void ValidateFactSlot<TValue>(
        CapabilityFactSlot<TValue> slot,
        CapabilityDeviceKey deviceKey,
        CapabilitiesResult result
    )
        where TValue : class
    {
        if (slot.RoutePredicate is not null)
        {
            CapabilityPredicateRow predicate = CapabilityResultValidator.RequirePredicate(
                result,
                deviceKey,
                slot.RoutePredicate.PredicateId
            );
            if (!predicate.PredicateValue.IsFalse || slot.RoutePredicate.PredicateValue)
            {
                throw new ArgumentException("A not-applicable route predicate must resolve same-device false.");
            }
        }

        CapabilityEvidenceReference? evidence = slot.Provenance ?? slot.NonExposureEvidence;
        if (evidence is not null)
        {
            ValidateEvidence(evidence, deviceKey, null, result);
        }
    }

    private static void ValidateEvidence(
        CapabilityEvidenceReference evidence,
        CapabilityDeviceKey deviceKey,
        CapabilityPredicateRow? expectedPredicate,
        CapabilitiesResult result
    )
    {
        if (evidence.ProvenanceClass == "runtime_query" && evidence.ExecutedDeviceIdentity != deviceKey)
        {
            throw new ArgumentException("Runtime-query evidence must bind the exact executed device key.");
        }

        if (evidence.ProvenanceClass != "compile_target")
        {
            return;
        }

        if (evidence.TargetIdentity != deviceKey.TargetIdentity)
        {
            throw new ArgumentException("Compile-target evidence must bind the exact device target identity.");
        }

        CapabilityPredicateReference reference = evidence.CapabilityPredicate!;
        CapabilityPredicateRow resolved = CapabilityResultValidator.RequirePredicate(
            result,
            deviceKey,
            reference.PredicateId
        );
        if (
            resolved.PredicateValue != reference.PredicateValue
            || (expectedPredicate is not null && !ReferenceEquals(resolved, expectedPredicate))
        )
        {
            throw new ArgumentException("Compile-target evidence predicate must resolve the exact same-device row.");
        }
    }
}
