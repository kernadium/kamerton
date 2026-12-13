using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Optimized.Tests.BFloat16Route;

/// <summary>Independent canonical BF16 stores and fp32 boundary-matrix gradients.</summary>
internal sealed record BFloat16GraphKnownAnswer(
    uint[] Output,
    uint[] InputGradient,
    uint[] InputWeightGradient,
    uint[] OutputWeightGradient
);

/// <summary>
/// Canonical forward/backward in bf16 mode, using OptimizedGraphKnownAnswerData's two-block
/// inputs and primary parameters. These are local unit fixtures, not a golden-set regeneration.
/// Biased-head answers use the canonical single-store computation;
/// its independent forward/backward evaluation leaves both bias-free answers unchanged.
/// </summary>
internal static class BFloat16GraphKnownAnswerData
{
    internal static BFloat16GraphKnownAnswer Get(LossIdentity loss, bool outputBias)
    {
        return (loss, outputBias) switch
        {
            (LossIdentity.MeanSquaredError, false) => new(
                [0x3F460000, 0xBF470000, 0xBF310000, 0x3F490000],
                [0x3D5E0000, 0xBD610000, 0xBD9B0000, 0x3DBB0000],
                [0x3DD3DD80, 0xBE472400, 0xBD952480, 0x3E0EE880],
                [0x3EF47800, 0xBE8EEA00, 0xBEA26500, 0x3E49FB00]
            ),
            (LossIdentity.MeanSquaredError, true) => new(
                [0x3F6D0000, 0xBF7A0000, 0xBF0A0000, 0x3F160000],
                [0x3D700000, 0xBDB70000, 0xBD330000, 0x3D450000],
                [0x3DC2FF00, 0xBE2BCD00, 0xBDB51400, 0x3E1B7C00],
                [0x3EFB7A00, 0xBE8B1B00, 0xBEAB8F00, 0x3E400500]
            ),
            (LossIdentity.SoftmaxCrossEntropy, false) => new(
                [0x3F460000, 0xBF470000, 0xBF310000, 0x3F490000],
                [0x3D310000, 0xBE170000, 0xBE220000, 0x3E440000],
                [0x3E2E5100, 0xBEAB0900, 0xBE5B3900, 0x3EC77300],
                [0x3F4BE800, 0xBEF62E00, 0xBF4BE800, 0x3EF62E00]
            ),
            (LossIdentity.SoftmaxCrossEntropy, true) => new(
                [0x3F6D0000, 0xBF7A0000, 0xBF0A0000, 0x3F160000],
                [0x3D390000, 0xBE200000, 0xBE170000, 0x3E370000],
                [0x3E2B5B00, 0xBEA66D80, 0xBE5E0200, 0x3EC7C500],
                [0x3F4BA900, 0xBEF31900, 0xBF4BA900, 0x3EF31900]
            ),
            _ => throw new System.ArgumentOutOfRangeException(nameof(loss)),
        };
    }
}
