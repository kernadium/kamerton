using System;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Canonical retained comparison-site names, not numerical transformations or backend policy.</summary>
internal static class SelftestGraphRecordNames
{
    internal static string Comparison(string recordName, bool forward)
    {
        return forward
            ? recordName == "prediction"
                ? "output_projection"
                : recordName
            : recordName switch
            {
                "loss" => "loss",
                "input_gradient" => "input_projection.input_gradient",
                _ => Gradient(recordName),
            };
    }

    internal static string Gradient(string parameterName)
    {
        return parameterName switch
        {
            "final_normalization.normalization_scale" => "final_normalization.scale_gradient",
            _ when parameterName.EndsWith(".normalization_scale", StringComparison.Ordinal) => parameterName[
                ..^".normalization_scale".Length
            ] + ".normalization.scale_gradient",
            _ when parameterName.EndsWith(".weight", StringComparison.Ordinal) => parameterName[..^".weight".Length]
                + ".weight_gradient",
            _ when parameterName.EndsWith(".bias", StringComparison.Ordinal) => parameterName[..^".bias".Length]
                + ".bias_gradient",
            _ => throw new ArgumentException("The retained graph comparison requires a canonical parameter name."),
        };
    }
}
