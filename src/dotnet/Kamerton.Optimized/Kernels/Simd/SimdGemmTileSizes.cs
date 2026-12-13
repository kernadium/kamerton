using System.Numerics;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Named cache-blocking tile extents for pure managed FP32 FMA GEMM kernels.</summary>
internal static class SimdGemmTileSizes
{
    // Tile sizes target 48 KiB private L1d and 1 MiB private L2 per physical core (Zen 5);
    // other CPUs compute the exact same ascending-K FP32 FMA results, only slower.

    // Minimum batch size for packed cache blocking; batch < 8 keeps the direct unblocked path.
    internal const int BlockedBatchThreshold = 8;

    // Wide AVX-512 row block (fixed by the micro-kernel layout: 8x32 uses 16 ZMM accumulators in 32-ZMM register file).
    internal const int WideMr = 8;

    // Wide AVX-512 column block (fixed by the micro-kernel layout: 2 x 16 fp32 lanes = 32 floats = 2 cache lines).
    internal const int WideNr = 32;

    // Portable Vector<float> row block (fixed by the micro-kernel layout: 4 x 2*LaneCount fits 16-YMM registers).
    internal const int PortableMr = 4;

    // Reduction-panel depth: B micro-panel (256x32 fp32 = 32 KiB) + A micro-panel (256x8 fp32 = 8 KiB) fit 48 KiB L1d.
    internal const int Kc = 256;

    // Output-row macro-panel: A_pack (128x256 fp32 = 128 KiB) fits comfortably inside 1 MiB private L2.
    internal const int Mc = 128;

    // Input-column macro-panel: B_pack (256x256 fp32 = 256 KiB) co-resides with A_pack and C strip in 1 MiB private L2.
    internal const int Nc = 256;

    internal const int APackFloats = Mc * Kc;
    internal const int BPackFloats = Kc * Nc;

    // Output FP32 accumulator scratch: Mc x Nc (128x256 fp32 = 128 KiB) co-resides with A_pack and B_pack in 1 MiB L2.
    internal const int CScratchFloats = Mc * Nc;

    internal static int PortableNr => Vector<float>.Count * 2;
}
