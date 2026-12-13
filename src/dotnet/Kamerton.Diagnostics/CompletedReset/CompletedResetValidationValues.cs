using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.CompletedReset;

/// <summary>Typed ports for exact section-6 PRE/POST and independent replay validation.</summary>
internal sealed record CompletedResetValidationRequest<TDescriptor>(
    IAdmittedConfiguration Configuration,
    DiagnosticResetPlan ResetPlan,
    string ExpectedActionIdentitySha256,
    IReadOnlyCompletedResetSnapshotSource Before,
    IReadOnlyCompletedResetSnapshotSource After,
    ICompletedResetMaterialReplay MaterialReplay,
    ICompletedResetQ8Replay<TDescriptor> Q8Replay
)
    where TDescriptor : IGraphParameterMetadata;

/// <summary>Captured immutable evidence used throughout one validation transaction.</summary>
internal sealed record CompletedResetValidationContext<TDescriptor>(
    IAdmittedConfiguration Configuration,
    DiagnosticResetPlan ResetPlan,
    CompletedResetStateSnapshot Before,
    CompletedResetStateSnapshot After,
    CompletedResetEventSnapshot ResetEvent,
    string ExpectedActionIdentitySha256,
    ICompletedResetMaterialReplay MaterialReplay,
    ICompletedResetQ8Replay<TDescriptor> Q8Replay
)
    where TDescriptor : IGraphParameterMetadata;

/// <summary>
/// One q8 moment replay: the parameter, the moment, its state before the reset and the selected elements.
/// </summary>
internal sealed record CompletedResetQ8ReplayRequest<TDescriptor>(
    TDescriptor Parameter,
    CompletedResetMomentKind MomentKind,
    CompletedResetMomentSnapshot Before,
    IReadOnlyList<bool> SelectedElements
)
    where TDescriptor : IGraphParameterMetadata;

/// <summary>Independent source of the q8 moment a completed reset must have produced.</summary>
internal interface ICompletedResetQ8Replay<TDescriptor>
    where TDescriptor : IGraphParameterMetadata
{
    CompletedResetMomentSnapshot Replay(CompletedResetQ8ReplayRequest<TDescriptor> request);
}
