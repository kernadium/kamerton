using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.RunnerSupport.Selftest;

/// <summary>Engine-owned callbacks and inputs for running one prepared selftest operation.</summary>
internal sealed record SelftestOperationRequest(
    EngineRequest Request,
    string RequestSha256,
    ArtifactPublicationPlan PublicationPlan,
    Assembly EngineAssembly,
    IReadOnlyList<ExecutionConfiguration> SelftestRoutes,
    SelftestEngineBindings Engine,
    Func<CapabilityRefusal?> AssessCapability,
    Func<Exception, CapabilityRefusal?> ExtractCapabilityRefusal,
    Func<Exception, bool> IsHandledFailure,
    Func<Exception, bool, int> PublishFailure,
    Action<ArtifactPublicationPlan, EngineReport> PublishReport,
    Func<JsonElement> GetProvenance,
    Func<string, byte[]>? ReadResource = null
);

/// <summary>
/// Shared selftest operation orchestration; capability assessment, engine execution,
/// exception classification, and publication callbacks remain engine-owned.
/// </summary>
internal static class SelftestOperationOrchestrator
{
    internal static int Execute(SelftestOperationRequest operation)
    {
        ArgumentNullException.ThrowIfNull(operation);
        bool started = false;
        try
        {
            SelftestRuntimeResources source = SelftestRuntimeResources.ReadEmbedded(
                operation.EngineAssembly,
                operation.ReadResource
            );
            DeclaredSelftestRoster roster = source.Inventory.Expand(operation.SelftestRoutes);
            if (operation.AssessCapability() is CapabilityRefusal refusal)
            {
                return PublishCapabilityRefusal(
                    operation.Request,
                    operation.RequestSha256,
                    operation.PublicationPlan,
                    "selftest",
                    refusal,
                    operation.GetProvenance(),
                    operation.PublishReport
                );
            }

            // No reviewed elementary route has been admitted; never borrow the canonical catalog's route.
            EngineReport report = ExecutePrepared(
                operation.Request,
                operation.RequestSha256,
                roster,
                operation.Engine,
                source.Inventory.ReadObject,
                static _ => new([]),
                source.Catalog,
                operation.GetProvenance(),
                () => started = true
            );
            operation.PublishReport(operation.PublicationPlan, report);
            return report.ExitCode;
        }
        catch (Exception error) when (operation.ExtractCapabilityRefusal(error) is not null)
        {
            return PublishCapabilityRefusal(
                operation.Request,
                operation.RequestSha256,
                operation.PublicationPlan,
                operation.Request.Verb,
                operation.ExtractCapabilityRefusal(error),
                operation.GetProvenance(),
                operation.PublishReport
            );
        }
        catch (Exception error)
            when (error
                    is ArgumentException
                        or OverflowException
                        or InvalidOperationException
                        or JsonException
                        or IOException
                        or UnauthorizedAccessException
                || operation.IsHandledFailure(error)
            )
        {
            return operation.PublishFailure(error, started);
        }
    }

    internal static EngineReport ExecutePrepared(
        EngineRequest request,
        string requestSha256,
        DeclaredSelftestRoster roster,
        SelftestEngineBindings engine,
        Func<string, byte[]> read,
        Func<ExecutionConfiguration, ComparisonSequence<ElementaryRouteBinding>> bindings,
        ElementaryEnvelopeCatalog catalog,
        JsonElement provenance,
        Action? numericalStarted = null
    )
    {
        ArgumentNullException.ThrowIfNull(engine);
        RunnerRequestMechanics.RequireClosedSelftestRequest(request);
        SelftestExecutionResult result = engine.ExecuteSelected(
            roster,
            request.RequestedExecution,
            read,
            bindings,
            catalog,
            numericalStarted
        );
        return SelftestReportBinding.Create(
            request,
            requestSha256,
            request.RequestedExecution,
            roster,
            result,
            provenance
        );
    }

    private static int PublishCapabilityRefusal(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        string verb,
        CapabilityRefusal? refusal,
        JsonElement provenance,
        Action<ArtifactPublicationPlan, EngineReport> publishReport
    )
    {
        EngineReport report = new(
            ProtocolConstants.ContractId,
            request.RequestId,
            requestSha256,
            verb,
            ProtocolConstants.CapabilityRefusedStatus,
            ProtocolConstants.CapabilityRefusedExitCode,
            request.RequestedExecution,
            request.RequestedExecution,
            [],
            [],
            refusal,
            null,
            null,
            provenance
        );
        publishReport(plan, report);
        return ProtocolConstants.CapabilityRefusedExitCode;
    }
}
