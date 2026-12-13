using System;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Reauthenticates dotnet_optimized's observed SIMD instruction route.</summary>
internal static class OptimizedCapabilityInstructionRouteVerifier
{
    internal static void Verify(
        CapabilityDeviceRow device,
        JsonElement evidence,
        OptimizedCapabilityAssessment assessment
    )
    {
        JsonElement vectorRoute = evidence.GetProperty("vector_route");
        Require(
            vectorRoute.GetProperty("present").GetBoolean() == assessment.VectorInstructionRoutePresent,
            "Retained vector-route presence differs from the engine observation."
        );
        if (!assessment.VectorInstructionRoutePresent)
        {
            RequireAbsentRoute(device, vectorRoute);
            return;
        }

        Require(
            device.InstructionRoutes.Count == 0,
            "Unproved matrix applicability cannot support an instruction-route claim."
        );
        Require(RouteMatches(vectorRoute, assessment), "Vector execution facts do not bind the observed kernel route.");
    }

    private static void RequireAbsentRoute(CapabilityDeviceRow device, JsonElement vectorRoute)
    {
        Require(
            device.InstructionRoutes.Count == 0
                && !vectorRoute.TryGetProperty("executed_operation_id", out _)
                && !vectorRoute.TryGetProperty("executed_vector_chunk_count", out _)
                && !vectorRoute.TryGetProperty("instruction_mechanism", out _)
                && !vectorRoute.TryGetProperty("lane_count", out _),
            "An absent SIMD route cannot produce an instruction route."
        );
    }

    private static bool RouteMatches(JsonElement vectorRoute, OptimizedCapabilityAssessment assessment)
    {
        return string.Equals(
                vectorRoute.GetProperty("executed_operation_id").GetString(),
                OptimizedCapabilityAssessment.VectorProbeOperationId,
                StringComparison.Ordinal
            )
            && string.Equals(
                vectorRoute.GetProperty("instruction_mechanism").GetString(),
                assessment.InstructionMechanism,
                StringComparison.Ordinal
            )
            && string.Equals(
                vectorRoute.GetProperty("executed_vector_chunk_count").GetString(),
                assessment.ExecutedVectorChunkCount!.Value.ToString(System.Globalization.CultureInfo.InvariantCulture),
                StringComparison.Ordinal
            );
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
        {
            throw Invalid(message);
        }
    }

    private static InvalidOperationException Invalid(string message)
    {
        return new InvalidOperationException(message);
    }
}
