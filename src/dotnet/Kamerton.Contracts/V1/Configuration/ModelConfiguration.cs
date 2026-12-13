using System;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Validated immutable value identity for one GRAPH-001 model configuration.</summary>
public sealed record class ModelConfiguration
{
    // Contract: GRAPH-001 dimensions are positive signed-32-bit values, while block names reserve
    // exactly eight decimal digits. Changing either maximum changes the graph configuration law.
    private const int MaximumDimension = int.MaxValue;

    /// <summary>Gets the maximum block count admitted by GRAPH-001 parameter names.</summary>
    public const int MaximumBlockCount = 100_000_000;

    // Contract: every primary parameter is one binary32 value. The byte-count check prevents a
    // configuration whose logical inventory cannot be represented by ARCH-001 u64 arithmetic.
    private const ulong Binary32ByteCount = 4UL;
    private const ulong ProjectionCountPerBlock = 3UL;

    /// <summary>Creates a model configuration after validating scalar and inventory bounds.</summary>
    public ModelConfiguration(
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int blockCount,
        int outputWidth,
        bool outputBias,
        double rmsEpsilon
    )
    {
        RequireDimension(inputWidth, nameof(inputWidth), MaximumDimension);
        RequireDimension(modelWidth, nameof(modelWidth), MaximumDimension);
        RequireDimension(intermediateWidth, nameof(intermediateWidth), MaximumDimension);
        RequireDimension(blockCount, nameof(blockCount), MaximumBlockCount);
        RequireDimension(outputWidth, nameof(outputWidth), MaximumDimension);
        if (!double.IsFinite(rmsEpsilon) || rmsEpsilon <= 0.0)
        {
            throw new ModelConfigurationException(
                "rmsEpsilon must be finite and greater than zero.",
                nameof(rmsEpsilon)
            );
        }

        ValidateParameterArithmetic(inputWidth, modelWidth, intermediateWidth, blockCount, outputWidth, outputBias);

        InputWidth = inputWidth;
        ModelWidth = modelWidth;
        IntermediateWidth = intermediateWidth;
        BlockCount = blockCount;
        OutputWidth = outputWidth;
        OutputBias = outputBias;
        RmsEpsilon = rmsEpsilon;
    }

    /// <summary>Gets the input feature width.</summary>
    public int InputWidth { get; }

    /// <summary>Gets the residual-stream width.</summary>
    public int ModelWidth { get; }

    /// <summary>Gets the SwiGLU intermediate width.</summary>
    public int IntermediateWidth { get; }

    /// <summary>Gets the repeated residual-block count.</summary>
    public int BlockCount { get; }

    /// <summary>Gets the output projection width.</summary>
    public int OutputWidth { get; }

    /// <summary>Gets whether the output projection owns a bias.</summary>
    public bool OutputBias { get; }

    /// <summary>Gets the finite positive RMSNorm epsilon.</summary>
    public double RmsEpsilon { get; }

    private static void RequireDimension(int value, string parameterName, int maximum)
    {
        if (value < 1 || value > maximum)
        {
            throw new ModelConfigurationException(
                $"{parameterName} must be an integer in [1,{maximum}].",
                parameterName
            );
        }
    }

    private static void ValidateParameterArithmetic(
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int blockCount,
        int outputWidth,
        bool outputBias
    )
    {
        ulong inputProjectionScalarCount = CheckedMultiply(
            (ulong)modelWidth,
            (ulong)inputWidth,
            "input projection scalar count"
        );
        ulong oneBlockProjectionScalarCount = CheckedMultiply(
            (ulong)modelWidth,
            (ulong)intermediateWidth,
            "one block projection scalar count"
        );
        ulong oneBlockMatrixScalarCount = CheckedMultiply(
            oneBlockProjectionScalarCount,
            ProjectionCountPerBlock,
            "one block matrix scalar count"
        );
        ulong allBlockMatrixScalarCount = CheckedMultiply(
            oneBlockMatrixScalarCount,
            (ulong)blockCount,
            "all block matrix scalar count"
        );
        ulong outputProjectionScalarCount = CheckedMultiply(
            (ulong)outputWidth,
            (ulong)modelWidth,
            "output projection scalar count"
        );
        ulong normalizationScaleScalarCount = CheckedMultiply(
            (ulong)modelWidth,
            checked((ulong)blockCount + 1UL),
            "normalization scale scalar count"
        );

        ulong totalScalarCount = CheckedAdd(
            inputProjectionScalarCount,
            allBlockMatrixScalarCount,
            "parameter scalar count after block matrices"
        );
        totalScalarCount = CheckedAdd(
            totalScalarCount,
            outputProjectionScalarCount,
            "parameter scalar count after output projection"
        );
        totalScalarCount = CheckedAdd(
            totalScalarCount,
            normalizationScaleScalarCount,
            "parameter scalar count after normalization scales"
        );
        totalScalarCount = CheckedAdd(
            totalScalarCount,
            outputBias ? (ulong)outputWidth : 0UL,
            "parameter scalar count after output bias"
        );

        _ = CheckedMultiply(totalScalarCount, Binary32ByteCount, "fp32 master parameter byte count");
    }

    private static ulong CheckedMultiply(ulong left, ulong right, string role)
    {
        try
        {
            return checked(left * right);
        }
        catch (OverflowException error)
        {
            throw ArithmeticOverflow(role, error);
        }
    }

    private static ulong CheckedAdd(ulong left, ulong right, string role)
    {
        try
        {
            return checked(left + right);
        }
        catch (OverflowException error)
        {
            throw ArithmeticOverflow(role, error);
        }
    }

    private static ModelConfigurationException ArithmeticOverflow(string role, OverflowException error)
    {
        return new ModelConfigurationException(
            $"{role} overflows unsigned 64-bit arithmetic.",
            parameterName: null,
            error
        );
    }
}

/// <summary>Raised when model configuration leaves its protected domain.</summary>
/// <param name="message">Human-readable validation failure.</param>
/// <param name="parameterName">Offending parameter, or null for inventory arithmetic.</param>
/// <param name="innerException">Optional underlying arithmetic failure.</param>
public sealed class ModelConfigurationException(string message, string? parameterName, Exception? innerException = null)
    : ArgumentException(message, parameterName, innerException) { }
