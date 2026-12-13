using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner.Diagnostic;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Forward;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.Graph;

/// <summary>
/// The records each declared graph output publishes, shared by the backward and train-step operations.
/// </summary>
internal static class GraphOutputRecords
{
    /// <summary>
    /// Selects one output's records; "output" exists only when the operation also published its forward.
    /// </summary>
    internal static TensorPackRecord[] Capture(
        string outputName,
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionBackwardResult backward,
        GraphDiagnosticCapture selection,
        string? cacheSha256,
        TensorView? forwardOutput
    )
    {
        return outputName switch
        {
            "output" when forwardOutput is not null => [ForwardTensorArtifacts.Capture("output", forwardOutput)],
            "gradient_snapshot" =>
            [
                .. backward.Gradients.Select(entry => ForwardTensorArtifacts.Capture(entry.Key, entry.Value)),
            ],
            "diagnostic_capture" => DiagnosticCaptureArtifacts.Capture(
                configuration,
                execution,
                backward.DiagnosticEvidence!,
                selection,
                cacheSha256!
            ),
            _ =>
            [
                ForwardTensorArtifacts.Capture("input_gradient", backward.InputGradient),
                ForwardTensorArtifacts.Capture(
                    "loss",
                    TensorView.AdmitContiguous([backward.Loss], new TensorShape([]), ElementDType.Binary32)
                ),
            ],
        };
    }
}
