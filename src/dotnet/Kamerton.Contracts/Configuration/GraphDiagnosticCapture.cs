using System;

namespace Kamerton.Contracts.Configuration;

/// <summary>
/// Selects retained same-run tensors; native inspection remains distinct from exported signal groups.
/// </summary>
[Flags]
internal enum GraphDiagnosticCapture
{
    None = 0,
    GatedActivationGradients = 1,
    LayerActivationGradients = 2,
    OutputGradient = 4,
    PerSampleLosses = 8,
    NativeInspection = 16,
}
