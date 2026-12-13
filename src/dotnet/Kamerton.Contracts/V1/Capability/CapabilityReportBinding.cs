using System;

namespace Kamerton.Contracts.V1.Capability;

/// <summary>Binds a capability result's embedded evidence to its retained report output.</summary>
internal static class CapabilityReportBinding
{
    internal const string EvidenceMediaType = "application/json";
    internal const string EvidenceOutputName = "capability_evidence";

    internal static bool IsValid(EngineReport report)
    {
        return HasValidOutputEnvelope(report) && ReferencesMatch(report.Capabilities!, report.Outputs[0]);
    }

    private static bool HasValidOutputEnvelope(EngineReport report)
    {
        if (report.Capabilities is null || report.Outputs.Count != 1)
        {
            return false;
        }

        ArtifactReference output = report.Outputs[0];
        return string.Equals(output.Name, EvidenceOutputName, StringComparison.Ordinal)
            && string.Equals(output.ContractId, ProtocolConstants.ContractId, StringComparison.Ordinal)
            && string.Equals(output.MediaType, EvidenceMediaType, StringComparison.Ordinal);
    }

    private static bool ReferencesMatch(CapabilitiesResult capabilities, ArtifactReference output)
    {
        foreach (CapabilityPredicateRow predicate in capabilities.PredicateRows)
        {
            if (!Matches(predicate.EvidenceReference, output))
            {
                return false;
            }
        }

        foreach (CapabilityDeviceRow device in capabilities.DeviceRows)
        {
            if (!Matches(device.Topology, output))
            {
                return false;
            }

            foreach (InstructionRoute route in device.InstructionRoutes)
            {
                if (!Matches(route.NativeMatrixTileShapes, output))
                {
                    return false;
                }
            }
        }

        return true;
    }

    private static bool Matches(CapabilityTopology topology, ArtifactReference output)
    {
        return Matches(topology.ComputeUnitCount, output)
            && Matches(topology.WaveWidth, output)
            && Matches(topology.SharedMemorySize, output)
            && Matches(topology.CacheHierarchy.L1, output)
            && Matches(topology.CacheHierarchy.L2, output)
            && Matches(topology.CacheHierarchy.Llc, output);
    }

    private static bool Matches(CacheLevel level, ArtifactReference output)
    {
        return Matches(level.Capacity, output) && Matches(level.LineSize, output);
    }

    private static bool Matches<TValue>(CapabilityFactSlot<TValue> slot, ArtifactReference output)
        where TValue : class
    {
        return Matches(slot.Provenance, output) && Matches(slot.NonExposureEvidence, output);
    }

    private static bool Matches(CapabilityEvidenceReference? evidence, ArtifactReference output)
    {
        return evidence is null
            || (
                string.Equals(evidence.EvidencePath, output.Path, StringComparison.Ordinal)
                && string.Equals(evidence.EvidenceMediaType, output.MediaType, StringComparison.Ordinal)
                && string.Equals(evidence.EvidenceByteCount, output.ByteCount, StringComparison.Ordinal)
                && string.Equals(evidence.EvidenceSha256, output.Sha256, StringComparison.Ordinal)
            );
    }
}
