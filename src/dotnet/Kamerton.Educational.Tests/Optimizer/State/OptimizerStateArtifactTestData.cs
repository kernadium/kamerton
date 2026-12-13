using System;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Tests.Executions;

namespace Kamerton.Educational.Tests.Optimizer.State;

internal static class OptimizerStateArtifactTestData
{
    internal const string MaximumCompatibilitySha256 =
        "4a92c111b88598da2c096137ad10c8c3ab8abf8583c33b1d57f69c759b35aa3a";

    internal static OptimizerStateCompatibility Compatibility(OptimizerVariant variant)
    {
        return OptimizerStateCompatibility.Derive(
            EducationalExecutionTestContext.Model(),
            new OptimizerConfiguration(variant, 0.01, 0.9, 0.99, 1.0E-8, 0.1, new OptimizerVariantPayload()),
            "fp32"
        );
    }

    internal static OptimizerStateCompatibility MaximumCompatibility()
    {
        // Contract: the approved 707-byte packet fixes both beta bits and the maximal model digest.
        float beta = BitConverter.UInt32BitsToSingle(0x35863973);
        OptimizerStateCompatibility basis = OptimizerStateCompatibility.Derive(
            EducationalExecutionTestContext.Model(),
            new OptimizerConfiguration(
                OptimizerVariant.HybridBlockwiseAdamW8Bit,
                0.01,
                beta,
                beta,
                1.0E-8,
                0.1,
                new OptimizerVariantPayload()
            ),
            "fp32"
        );
        string payload = Encoding
            .UTF8.GetString(basis.Encode())
            .Replace(basis.ModelSha256, new string('f', 64), StringComparison.Ordinal);
        using JsonDocument document = JsonDocument.Parse(payload);
        return OptimizerStateCompatibility.Parse(document.RootElement, MaximumCompatibilitySha256);
    }
}
