using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>
/// GRAPH-001 regions of an ordered parameter plan: the input projection weight, the repeated
/// residual blocks, then the final normalization scale, the output projection weight and the
/// optional output bias. Counts only; descriptor roles and dimensions are admitted elsewhere.
/// </summary>
/// <param name="BlockCount">The number of residual blocks.</param>
/// <param name="FinalNormalizationIndex">Index of the final normalization scale, after the input
/// projection and the blocks; the output projection weight follows it.</param>
/// <param name="HasOutputBias">Whether the plan ends with the output projection bias.</param>
internal readonly record struct GraphParameterRegions(int BlockCount, int FinalNormalizationIndex, bool HasOutputBias)
{
    // Contract: GRAPH-001 gives every residual block one normalization scale plus the up, gate
    // and down projection weights; another count would change the repeated block records.
    internal const int DescriptorsPerBlock = 4;

    // Contract: outside the repeated blocks GRAPH-001 has the input projection weight, the final
    // normalization scale and the output projection weight, plus the output bias when configured;
    // other counts would misplace the repeated block region and the fixed records.
    private const int TerminalDescriptorCountWithoutBias = 3;
    private const int TerminalDescriptorCountWithBias = 4;

    /// <summary>Splits a descriptor count into GRAPH-001 regions or refuses an impossible count.</summary>
    /// <param name="descriptorCount">The number of descriptors in the ordered plan.</param>
    /// <param name="descriptorsPerBlock">The plan's descriptors per residual block.</param>
    internal static GraphParameterRegions Admit(int descriptorCount, int descriptorsPerBlock)
    {
        int terminalCount = (descriptorCount % descriptorsPerBlock) switch
        {
            0 => TerminalDescriptorCountWithBias,
            TerminalDescriptorCountWithoutBias => TerminalDescriptorCountWithoutBias,
            _ => throw new OptimizerException("Parameter plan has an invalid GRAPH-001 descriptor count."),
        };
        int blockDescriptorCount = descriptorCount - terminalCount;
        if (blockDescriptorCount < descriptorsPerBlock || blockDescriptorCount % descriptorsPerBlock != 0)
        {
            throw new OptimizerException("Parameter plan has an invalid GRAPH-001 block region.");
        }

        return new GraphParameterRegions(
            blockDescriptorCount / descriptorsPerBlock,
            1 + blockDescriptorCount,
            terminalCount == TerminalDescriptorCountWithBias
        );
    }
}
