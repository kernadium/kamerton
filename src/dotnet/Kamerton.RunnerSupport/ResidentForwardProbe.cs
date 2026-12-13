using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.RunnerSupport;

internal sealed record ResidentForwardProbeFailure(string Status, int ExitCode, ProtocolError Error);

internal sealed record ResidentForwardProbeResult<TValue>(TValue? Value, ResidentForwardProbeFailure? Failure);

/// <summary>Fixed probe data and failed-query classification, not an engine capability decision.</summary>
internal static class ResidentForwardProbe
{
    internal static ModelConfiguration Model =>
        new(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 2,
            blockCount: 1,
            outputWidth: 2,
            outputBias: false,
            rmsEpsilon: 0.25
        );

    internal static Dictionary<string, TTensor> Parameters<TTensor>(Func<float[], ulong[], TTensor> capture)
    {
        // Derived nontrivial, exactly representable primaries; no RNG admission,
        // expected output, golden authority or numerical qualification is involved.
        return new Dictionary<string, TTensor>(StringComparer.Ordinal)
        {
            ["input_projection.weight"] = capture([0.5F, 0.25F, -0.25F, 0.5F], [2, 2]),
            ["blocks.00000000.normalization_scale"] = capture([1.0F, 1.0F], [2]),
            ["blocks.00000000.up_projection.weight"] = capture([0.25F, -0.5F, 0.5F, 0.25F], [2, 2]),
            ["blocks.00000000.gate_projection.weight"] = capture([0.5F, 0.25F, -0.25F, 0.5F], [2, 2]),
            ["blocks.00000000.down_projection.weight"] = capture([0.25F, 0.5F, -0.5F, 0.25F], [2, 2]),
            ["final_normalization.normalization_scale"] = capture([1.0F, 1.0F], [2]),
            ["output_projection.weight"] = capture([0.5F, 0.25F, -0.25F, 0.5F], [2, 2]),
        };
    }

    internal static TTensor[] Inputs<TTensor>(Func<float[], ulong[], TTensor> capture)
    {
        return [capture([0.25F, -0.5F], [1, 2]), capture([-0.5F, 0.25F], [1, 2])];
    }

    internal static ResidentForwardProbeResult<IReadOnlyList<TrainingStateResidencyRow>> ObserveRoutes(
        IReadOnlyList<ExecutionConfiguration> routes,
        Func<ExecutionConfiguration, bool> observeRoute,
        Func<Exception, bool> isNonfinite
    )
    {
        ArgumentNullException.ThrowIfNull(routes);
        ArgumentNullException.ThrowIfNull(observeRoute);
        ArgumentNullException.ThrowIfNull(isNonfinite);
        ResidentForwardProbeResult<TrainingStateResidencyRow[]> probe = Observe<TrainingStateResidencyRow[]>(
            () =>
                [
                    .. routes.Select(route => new TrainingStateResidencyRow(
                        route,
                        observeRoute(route)
                            ? TrainingStateResidencyRow.Implemented
                            : TrainingStateResidencyRow.NotStarted
                    )),
                ],
            isNonfinite
        );
        return probe.Failure is ResidentForwardProbeFailure failure
            ? new ResidentForwardProbeResult<IReadOnlyList<TrainingStateResidencyRow>>(null, failure)
            : new ResidentForwardProbeResult<IReadOnlyList<TrainingStateResidencyRow>>(
                Array.AsReadOnly(probe.Value!),
                null
            );
    }

    internal static ResidentForwardProbeResult<TValue> Observe<TValue>(
        Func<TValue> observe,
        Func<Exception, bool> isNonfinite
    )
    {
        try
        {
            return new ResidentForwardProbeResult<TValue>(observe(), null);
        }
        catch (Exception error)
        {
            // This is the existing query-failure boundary, moved once from both
            // adapters. An internal failure NEVER becomes a not_started row.
            bool nonfinite = isNonfinite(error);
            string reason =
                error is OutOfMemoryException ? "allocation_failed"
                : nonfinite ? "non_finite"
                : "resident_forward_probe_failed";
            string message = error.InnerException is null
                ? error.Message
                : error.Message + " Cause: " + error.GetBaseException().Message;
            return new ResidentForwardProbeResult<TValue>(
                default,
                new ResidentForwardProbeFailure(
                    nonfinite ? ProtocolConstants.NonFiniteStatus : ProtocolConstants.FailedStatus,
                    nonfinite ? ProtocolConstants.NonFiniteExitCode : ProtocolConstants.FailedExitCode,
                    new ProtocolError(reason, message)
                )
            );
        }
    }
}
