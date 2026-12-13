using System;

namespace Kamerton.Contracts.V1;

/// <summary>Rejects the recognized FP16 token in recipe declarations before numerical admission.</summary>
public static class TrainingRecipeDtype
{
    /// <summary>Refuses FP16 parameters, compute, accumulation or storage without a hardware claim.</summary>
    public static void RequireAllowed(ExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        if (
            execution.MasterDtype == "fp16"
            || execution.ComputeDtype == "fp16"
            || execution.AccumulationDtype == "fp16"
            || execution.StorageDtype == "fp16"
        )
        {
            throw new TrainingRecipeDtypeException();
        }
    }
}

/// <summary>An exit-2 recipe/configuration error, not a hardware capability refusal.</summary>
public sealed class TrainingRecipeDtypeException : ArgumentException
{
    /// <summary>Creates the fixed FP16 recipe refusal.</summary>
    public TrainingRecipeDtypeException()
        : base("FP16 is not in the training recipe; the recipe uses BF16 with FP32 master weights.") { }
}
