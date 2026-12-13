using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics;

/// <summary>
/// Caller-owned policy port. The operation supplies no threshold, default, or hidden judgment.
/// </summary>
internal interface IDiagnosticResetPolicy
{
    string PolicyIdentitySha256 { get; }

    IReadOnlyList<NeuronCoordinate> Select(DiagnosticInspection inspection);
}

/// <summary>Typed input for the side-effect-free advisory reset-plan operation.</summary>
internal sealed record DiagnosticResetPlanRequest(DiagnosticInspection Inspection, IDiagnosticResetPolicy Policy);

/// <summary>Validates a caller policy's exact output without executing any reset.</summary>
internal static class DiagnosticResetPlanOperation
{
    internal static DiagnosticResetPlan ProposeResetPlan(DiagnosticResetPlanRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Inspection);
        ArgumentNullException.ThrowIfNull(request.Policy);
        string policyIdentity = DiagnosticIdentity.RequireSha256(
            request.Policy.PolicyIdentitySha256,
            "Diagnostic reset policy"
        );
        IReadOnlyList<NeuronCoordinate> proposed = request.Policy.Select(request.Inspection)
            ?? throw new DiagnosticException("Diagnostic reset policy returned a missing selection collection.");

        HashSet<NeuronCoordinate> available = [];
        foreach (DiagnosticMetric metric in request.Inspection.Metrics)
        {
            if (metric.SubjectId.Level == DiagnosticLevel.PerNeuron)
            {
                available.Add(
                    new NeuronCoordinate(metric.SubjectId.PrimaryOrdinal, metric.SubjectId.MemberOrdinal!.Value)
                );
            }
        }

        if (proposed.Count > available.Count)
        {
            throw new DiagnosticException("Diagnostic reset policy returned more selections than inspected neurons.");
        }

        NeuronCoordinate[] captured = new NeuronCoordinate[proposed.Count];
        HashSet<NeuronCoordinate> seen = [];
        for (int index = 0; index < captured.Length; index++)
        {
            NeuronCoordinate coordinate = proposed[index];
            if (!available.Contains(coordinate) || !seen.Add(coordinate))
            {
                throw new DiagnosticException(
                    "Diagnostic reset selections must be unique inspected neuron coordinates."
                );
            }

            captured[index] = coordinate;
        }

        Array.Sort(captured, static (left, right) =>
        {
            int block = left.BlockNumber.CompareTo(right.BlockNumber);
            return block != 0 ? block : left.IntermediateIndex.CompareTo(right.IntermediateIndex);
        });
        return new DiagnosticResetPlan(
            request.Inspection.ConfigurationSha256,
            request.Inspection.InspectionIdentitySha256,
            policyIdentity,
            captured
        );
    }
}
