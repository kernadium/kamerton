using Xunit;

namespace Kamerton.TestSupport.Execution;

/// <summary>Shared labeled xUnit theory matrices for execution parity, forward, and training tests.</summary>
public static class ExecutionMatrixData
{
    /// <summary>Eight storage, loss, and output-bias combinations for prediction parity tests.</summary>
    public static TheoryData<bool, bool, bool> PredictionParityCases =>
        [
            new TheoryDataRow<bool, bool, bool>(false, false, false) { Label = "fp32-mse-bias-free" },
            new TheoryDataRow<bool, bool, bool>(false, false, true) { Label = "fp32-mse-biased" },
            new TheoryDataRow<bool, bool, bool>(false, true, false) { Label = "fp32-ce-bias-free" },
            new TheoryDataRow<bool, bool, bool>(false, true, true) { Label = "fp32-ce-biased" },
            new TheoryDataRow<bool, bool, bool>(true, false, false) { Label = "bf16-mse-bias-free" },
            new TheoryDataRow<bool, bool, bool>(true, false, true) { Label = "bf16-mse-biased" },
            new TheoryDataRow<bool, bool, bool>(true, true, false) { Label = "bf16-ce-bias-free" },
            new TheoryDataRow<bool, bool, bool>(true, true, true) { Label = "bf16-ce-biased" },
        ];

    /// <summary>Eight storage, loss, and cache-retention combinations for forward workload tests.</summary>
    public static TheoryData<bool, bool, bool> ForwardWorkloadCases =>
        [
            new TheoryDataRow<bool, bool, bool>(false, false, false) { Label = "fp32-mse-no-cache" },
            new TheoryDataRow<bool, bool, bool>(false, false, true) { Label = "fp32-mse-cache" },
            new TheoryDataRow<bool, bool, bool>(false, true, false) { Label = "fp32-ce-no-cache" },
            new TheoryDataRow<bool, bool, bool>(false, true, true) { Label = "fp32-ce-cache" },
            new TheoryDataRow<bool, bool, bool>(true, false, false) { Label = "bf16-mse-no-cache" },
            new TheoryDataRow<bool, bool, bool>(true, false, true) { Label = "bf16-mse-cache" },
            new TheoryDataRow<bool, bool, bool>(true, true, false) { Label = "bf16-ce-no-cache" },
            new TheoryDataRow<bool, bool, bool>(true, true, true) { Label = "bf16-ce-cache" },
        ];

    /// <summary>Sixteen storage, loss, optimizer, and output-bias cases for split-phase optimizer tests.</summary>
    public static TheoryData<bool, bool, bool, bool> ExecutionOptimizerCompositionCases =>
        [
            new TheoryDataRow<bool, bool, bool, bool>(false, false, false, false)
            {
                Label = "fp32-mse-adamw32-no-bias",
            },
            new TheoryDataRow<bool, bool, bool, bool>(false, false, false, true) { Label = "fp32-mse-adamw32-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(false, false, true, false) { Label = "fp32-mse-q8-no-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(false, false, true, true) { Label = "fp32-mse-q8-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(false, true, false, false) { Label = "fp32-ce-adamw32-no-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(false, true, false, true) { Label = "fp32-ce-adamw32-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(false, true, true, false) { Label = "fp32-ce-q8-no-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(false, true, true, true) { Label = "fp32-ce-q8-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, false, false, false) { Label = "bf16-mse-adamw32-no-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, false, false, true) { Label = "bf16-mse-adamw32-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, false, true, false) { Label = "bf16-mse-q8-no-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, false, true, true) { Label = "bf16-mse-q8-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, true, false, false) { Label = "bf16-ce-adamw32-no-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, true, false, true) { Label = "bf16-ce-adamw32-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, true, true, false) { Label = "bf16-ce-q8-no-bias" },
            new TheoryDataRow<bool, bool, bool, bool>(true, true, true, true) { Label = "bf16-ce-q8-bias" },
        ];

    /// <summary>Eight storage, optimizer, and loss combinations for executable training-route tests.</summary>
    public static TheoryData<bool, bool, bool> TrainingRouteCases =>
        [
            new TheoryDataRow<bool, bool, bool>(false, false, false) { Label = "fp32-adam-mse" },
            new TheoryDataRow<bool, bool, bool>(true, false, false) { Label = "bf16-adam-mse" },
            new TheoryDataRow<bool, bool, bool>(false, true, false) { Label = "fp32-q8-mse" },
            new TheoryDataRow<bool, bool, bool>(true, true, false) { Label = "bf16-q8-mse" },
            new TheoryDataRow<bool, bool, bool>(false, false, true) { Label = "fp32-adam-ce" },
            new TheoryDataRow<bool, bool, bool>(true, false, true) { Label = "bf16-adam-ce" },
            new TheoryDataRow<bool, bool, bool>(false, true, true) { Label = "fp32-q8-ce" },
            new TheoryDataRow<bool, bool, bool>(true, true, true) { Label = "bf16-q8-ce" },
        ];
}
