using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;

namespace Kamerton.Educational.Tests.Optimizer.State;

internal sealed class OptimizerStateCodecTestContext
{
    internal const string ConfigurationSha256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    internal const string InitializationSha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    private OptimizerStateCodecTestContext(
        ParameterShapePlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        MutableCodecParameterSource parameterSource,
        OptimizerStateAndLedger candidate
    )
    {
        ParameterPlan = parameterPlan;
        OptimizerConfiguration = optimizerConfiguration;
        ParameterSource = parameterSource;
        Candidate = candidate;
    }

    internal OptimizerStateAndLedger Candidate { get; }

    internal OptimizerConfiguration OptimizerConfiguration { get; }

    internal ParameterShapePlan ParameterPlan { get; }

    internal MutableCodecParameterSource ParameterSource { get; }

    internal OptimizerStateBindings Bindings =>
        new(ParameterPlan, OptimizerConfiguration, ConfigurationSha256, ParameterSource, "fp32");

    internal static OptimizerStateCodecTestContext Create(OptimizerVariant variant)
    {
        ModelConfiguration model =
            variant == OptimizerVariant.AdamW32
                ? OptimizerStateRecordTestFixture.SmallModel()
                : OptimizerStateRecordTestFixture.HybridModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerConfiguration optimizerConfiguration = new(
            variant,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
        MutableCodecParameterSource source = new(plan, new string('1', 64));
        OptimizerState state = OptimizerStateFactory.Create(optimizerConfiguration, plan, source);
        return new OptimizerStateCodecTestContext(
            plan,
            optimizerConfiguration,
            source,
            new OptimizerStateAndLedger(
                state,
                NeuronResetGenerationLedger.CreateRoot(InitializationSha256),
                ConfigurationSha256
            )
        );
    }

    internal OptimizerStateArtifactPayloads Dump()
    {
        return OptimizerStateCodec.Dump(Bindings, Candidate);
    }

    internal OptimizerStateAndLedger Load(OptimizerStateArtifactPayloads payloads)
    {
        return OptimizerStateCodec.Load(
            Bindings,
            payloads,
            (ulong)payloads.DescriptorBytes.Length,
            OptimizerStateArtifactCodec.Hash(payloads.DescriptorBytes)
        );
    }

    internal static OptimizerStateArtifact Descriptor(OptimizerStateArtifactPayloads payloads)
    {
        return OptimizerStateArtifactCodec.Decode(
            payloads.DescriptorBytes,
            (ulong)payloads.DescriptorBytes.Length,
            OptimizerStateArtifactCodec.Hash(payloads.DescriptorBytes)
        );
    }

    internal static OptimizerStateArtifactPayloads WithDescriptor(
        OptimizerStateArtifactPayloads payloads,
        OptimizerStateArtifact descriptor
    )
    {
        return OptimizerStateArtifactPayloads.Capture(
            OptimizerStateArtifactCodec.Encode(descriptor),
            payloads.StateTensorPackBytes,
            payloads.NeuronResetGenerationLedgerBytes
        );
    }
}

internal sealed class MutableCodecParameterSource : IOptimizerParameterSource
{
    private readonly ParameterShapePlan parameterPlan;
    private string generationSha256;

    internal MutableCodecParameterSource(ParameterShapePlan parameterPlan, string generationSha256)
    {
        this.parameterPlan = parameterPlan;
        this.generationSha256 = generationSha256;
    }

    public int Count => parameterPlan.Count;

    public OptimizerParameterGenerationId GenerationId => OptimizerParameterGenerationId.Parse(generationSha256);

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        ParameterShapeDescriptor descriptor = parameterPlan[index];
        return new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape);
    }

    public void CopyParameterBlock(int index, ulong elementOffset, Span<float> destination)
    {
        ulong elementCount = parameterPlan[index].Shape.ElementCount;
        if (elementOffset > elementCount || (ulong)destination.Length > elementCount - elementOffset)
        {
            throw new ArgumentOutOfRangeException(nameof(elementOffset));
        }

        destination.Fill(0.25F);
    }

    internal void SetGeneration(string value)
    {
        generationSha256 = value;
    }
}
