using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.CompletedReset;

/// <summary>Independent source of the reset material that a completed reset must have drawn.</summary>
internal interface ICompletedResetMaterialReplay
{
    IReadOnlyList<CompletedResetMaterialSlice> Replay(CompletedResetMaterialReplayRequest request);
}
