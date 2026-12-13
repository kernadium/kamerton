using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.OptimizerSupport;

/// <summary>One borrowed engine update context; arithmetic and freeze ownership stay in that engine.</summary>
internal interface IOptimizerParameterUpdateContext
{
    ParameterName Name { get; }
    TensorShape Shape { get; }
    void CopyParameterBlock(ulong elementOffset, Span<float> destination);
    void CopyGradientBlock(ulong elementOffset, Span<float> destination);
    bool HasActiveElement(ulong elementOffset, int elementCount);
    void UpdateActiveElements(
        ulong elementOffset,
        Span<float> parameterValues,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoment,
        Span<float> secondMoment
    );
    void WriteParameterBlock(ulong elementOffset, ReadOnlySpan<float> parameterValues);
}

/// <summary>Streams fp32 moments in fixed 256-element chunks without changing arithmetic ownership.</summary>
internal static class OptimizerBinary32ParameterTransition
{
    internal const int BlockElementCount = 256;

    internal static OptimizerParameterMomentState ApplyBinary32(
        IOptimizerParameterUpdateContext context,
        Binary32MomentStorage currentFirstMoment,
        Binary32MomentStorage currentSecondMoment
    )
    {
        ulong elementCount = context.Shape.ElementCount;
        float[] nextFirstMoment = OptimizerArrayAllocation.Allocate<float>(elementCount, "first-moment candidate");
        float[] nextSecondMoment = OptimizerArrayAllocation.Allocate<float>(elementCount, "second-moment candidate");
        currentFirstMoment.Values.CopyTo(nextFirstMoment);
        currentSecondMoment.Values.CopyTo(nextSecondMoment);

        int scratchLength = checked((int)Math.Min((ulong)BlockElementCount, elementCount));
        float[] parameterScratch = OptimizerArrayAllocation.Allocate<float>(
            (ulong)scratchLength,
            "parameter update scratch"
        );
        float[] gradientScratch = OptimizerArrayAllocation.Allocate<float>(
            (ulong)scratchLength,
            "gradient update scratch"
        );

        for (
            ulong elementOffset = 0;
            elementOffset < elementCount;
            elementOffset = checked(elementOffset + (ulong)scratchLength)
        )
        {
            int count = checked((int)Math.Min((ulong)scratchLength, elementCount - elementOffset));
            Span<float> parameterBlock = parameterScratch.AsSpan(0, count);
            context.CopyParameterBlock(elementOffset, parameterBlock);
            if (context.HasActiveElement(elementOffset, count))
            {
                Span<float> gradientBlock = gradientScratch.AsSpan(0, count);
                context.CopyGradientBlock(elementOffset, gradientBlock);
                int momentOffset = checked((int)elementOffset);
                context.UpdateActiveElements(
                    elementOffset,
                    parameterBlock,
                    gradientBlock,
                    nextFirstMoment.AsSpan(momentOffset, count),
                    nextSecondMoment.AsSpan(momentOffset, count)
                );
            }

            context.WriteParameterBlock(elementOffset, parameterBlock);
        }

        return new OptimizerParameterMomentState(
            context.Name,
            Binary32MomentStorage.CreateOwnedCandidate(context.Shape, OptimizerMomentKind.First, nextFirstMoment),
            Binary32MomentStorage.CreateOwnedCandidate(context.Shape, OptimizerMomentKind.Second, nextSecondMoment)
        );
    }
}
