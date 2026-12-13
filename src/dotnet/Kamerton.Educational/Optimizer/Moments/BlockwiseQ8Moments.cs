using System;
using Kamerton.Educational.Optimizer.Parameter;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Resets;

namespace Kamerton.Educational.Optimizer.Moments;

/// <summary>Streams one blockwise-q8 moment transition using bounded fp32 scratch.</summary>
internal sealed class BlockwiseQ8Moments(
    BlockwiseQ8MomentStorage currentFirstMoment,
    BlockwiseQ8MomentStorage currentSecondMoment
) : ParameterMoments
{
    private const int BlockElementCount = (int)OptimizerParameterSemantics.BlockwiseQ8BlockSize;
    private readonly BlockwiseQ8MomentStorage currentFirstMoment = currentFirstMoment;
    private readonly BlockwiseQ8MomentStorage currentSecondMoment = currentSecondMoment;

    internal override OptimizerParameterMomentState Update(ParameterUpdate context)
    {
        Q8TransitionBuffers buffers = new(context.Descriptor, currentFirstMoment);
        for (int blockNumber = 0; blockNumber < currentFirstMoment.Scales.Length; blockNumber++)
        {
            ApplyBlock(context, buffers, blockNumber);
        }

        return new OptimizerParameterMomentState(
            context.Descriptor.Name,
            BlockwiseQ8MomentStorage.CreateOwnedCandidate(
                context.Descriptor,
                OptimizerMomentKind.First,
                buffers.FirstMomentCodes,
                buffers.FirstMomentScales
            ),
            BlockwiseQ8MomentStorage.CreateOwnedCandidate(
                context.Descriptor,
                OptimizerMomentKind.Second,
                buffers.SecondMomentCodes,
                buffers.SecondMomentScales
            )
        );
    }

    internal override OptimizerParameterMomentState Reset(
        ParameterShapeDescriptor descriptor,
        NeuronResetSelectionIndex selection
    )
    {
        return new OptimizerParameterMomentState(
            descriptor.Name,
            ResetQ8(descriptor, currentFirstMoment, OptimizerMomentKind.First, selection),
            ResetQ8(descriptor, currentSecondMoment, OptimizerMomentKind.Second, selection)
        );
    }

    private void ApplyBlock(ParameterUpdate context, Q8TransitionBuffers buffers, int blockNumber)
    {
        ulong elementOffset = checked((ulong)blockNumber * (ulong)BlockElementCount);
        int count = checked(
            (int)Math.Min((ulong)BlockElementCount, context.Descriptor.Shape.ElementCount - elementOffset)
        );
        Span<float> parameterBlock = buffers.Parameters.AsSpan(0, count);
        context.Parameters.CopyParameterBlock(context.ParameterIndex, elementOffset, parameterBlock);

        int codeOffset = checked(blockNumber * BlockElementCount);
        if (!context.HasActiveElement(elementOffset, count))
        {
            currentFirstMoment
                .Codes.Slice(codeOffset, count)
                .CopyTo(buffers.FirstMomentCodes.AsSpan(codeOffset, count));
            currentSecondMoment
                .Codes.Slice(codeOffset, count)
                .CopyTo(buffers.SecondMomentCodes.AsSpan(codeOffset, count));
            buffers.FirstMomentScales[blockNumber] = currentFirstMoment.Scales[blockNumber];
            buffers.SecondMomentScales[blockNumber] = currentSecondMoment.Scales[blockNumber];
            context.Transaction.WriteParameterBlock(context.ParameterIndex, elementOffset, parameterBlock);
            return;
        }

        Span<float> gradientBlock = buffers.Gradients.AsSpan(0, count);
        Span<float> firstMomentBlock = buffers.FirstMoment.AsSpan(0, count);
        Span<float> secondMomentBlock = buffers.SecondMoment.AsSpan(0, count);
        context.Gradients.CopyGradientBlock(context.ParameterIndex, elementOffset, gradientBlock);
        OptimizerQ8MomentTraversal.DecodeBlock<OptimizerQ8Binary32Arithmetic>(
            currentFirstMoment,
            blockNumber,
            firstMomentBlock
        );
        OptimizerQ8MomentTraversal.DecodeBlock<OptimizerQ8Binary32Arithmetic>(
            currentSecondMoment,
            blockNumber,
            secondMomentBlock
        );
        context.UpdateActiveElements(elementOffset, parameterBlock, gradientBlock, firstMomentBlock, secondMomentBlock);
        buffers.FirstMomentScales[blockNumber] = OptimizerQ8MomentCodec.EncodeBlock(
            OptimizerMomentKind.First,
            firstMomentBlock,
            buffers.FirstMomentCodes.AsSpan(codeOffset, count)
        );
        buffers.SecondMomentScales[blockNumber] = OptimizerQ8MomentCodec.EncodeBlock(
            OptimizerMomentKind.Second,
            secondMomentBlock,
            buffers.SecondMomentCodes.AsSpan(codeOffset, count)
        );
        context.Transaction.WriteParameterBlock(context.ParameterIndex, elementOffset, parameterBlock);
    }

    private static BlockwiseQ8MomentStorage ResetQ8(
        ParameterShapeDescriptor descriptor,
        BlockwiseQ8MomentStorage current,
        OptimizerMomentKind momentKind,
        NeuronResetSelectionIndex selectionIndex
    )
    {
        byte[] codes = current.Codes.ToArray();
        float[] scales = current.Scales.ToArray();
        float[] logicalScratch = new float[BlockElementCount];
        for (int blockNumber = 0; blockNumber < scales.Length; blockNumber++)
        {
            int blockStart = checked(blockNumber * BlockElementCount);
            int blockLength = Math.Min(BlockElementCount, codes.Length - blockStart);
            if (!BlockContainsSelection(descriptor, selectionIndex, blockStart, blockLength))
            {
                continue;
            }

            Span<float> logicalBlock = logicalScratch.AsSpan(0, blockLength);
            OptimizerQ8MomentTraversal.DecodeBlock<OptimizerQ8Binary32Arithmetic>(current, blockNumber, logicalBlock);
            for (int blockOffset = 0; blockOffset < blockLength; blockOffset++)
            {
                if (selectionIndex.TryGetReplacement(descriptor, checked((ulong)(blockStart + blockOffset)), out _))
                {
                    logicalBlock[blockOffset] = 0.0F;
                }
            }

            scales[blockNumber] = OptimizerQ8MomentCodec.EncodeBlock(
                momentKind,
                logicalBlock,
                codes.AsSpan(blockStart, blockLength)
            );
        }

        return BlockwiseQ8MomentStorage.CreateOwnedCandidate(descriptor, momentKind, codes, scales);
    }

    private static bool BlockContainsSelection(
        ParameterShapeDescriptor descriptor,
        NeuronResetSelectionIndex selectionIndex,
        int blockStart,
        int blockLength
    )
    {
        for (int blockOffset = 0; blockOffset < blockLength; blockOffset++)
        {
            if (selectionIndex.TryGetReplacement(descriptor, checked((ulong)(blockStart + blockOffset)), out _))
            {
                return true;
            }
        }

        return false;
    }

    private sealed class Q8TransitionBuffers
    {
        internal Q8TransitionBuffers(ParameterShapeDescriptor descriptor, BlockwiseQ8MomentStorage storage)
        {
            FirstMomentCodes = OptimizerArrayAllocation.Allocate<byte>(
                descriptor.Shape.ElementCount,
                "first-moment code candidate"
            );
            SecondMomentCodes = OptimizerArrayAllocation.Allocate<byte>(
                descriptor.Shape.ElementCount,
                "second-moment code candidate"
            );
            FirstMomentScales = OptimizerArrayAllocation.Allocate<float>(
                (ulong)storage.Scales.Length,
                "first-moment scale candidate"
            );
            SecondMomentScales = OptimizerArrayAllocation.Allocate<float>(
                (ulong)storage.Scales.Length,
                "second-moment scale candidate"
            );
            Parameters = OptimizerArrayAllocation.Allocate<float>((ulong)BlockElementCount, "parameter update scratch");
            Gradients = OptimizerArrayAllocation.Allocate<float>((ulong)BlockElementCount, "gradient update scratch");
            FirstMoment = OptimizerArrayAllocation.Allocate<float>(
                (ulong)BlockElementCount,
                "first-moment update scratch"
            );
            SecondMoment = OptimizerArrayAllocation.Allocate<float>(
                (ulong)BlockElementCount,
                "second-moment update scratch"
            );
        }

        internal float[] FirstMoment { get; }
        internal byte[] FirstMomentCodes { get; }
        internal float[] FirstMomentScales { get; }
        internal float[] Gradients { get; }
        internal float[] Parameters { get; }
        internal float[] SecondMoment { get; }
        internal byte[] SecondMomentCodes { get; }
        internal float[] SecondMomentScales { get; }
    }
}
