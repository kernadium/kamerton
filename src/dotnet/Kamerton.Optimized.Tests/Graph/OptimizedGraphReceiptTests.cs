using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Kernels.Kernel;
using Xunit;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using OptimizedGraphBackwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphBackwardResult<float>;
using OptimizedGraphEngine = Kamerton.Optimized.Engine.Graph.OptimizedGraphEngine<float>;
using OptimizedGraphForwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphForwardResult<float>;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>Verifies graph receipts retain complete immutable leaf evidence.</summary>
public sealed class OptimizedGraphReceiptTests
{
    /// <summary>Verifies forward exposes an exact immutable operation identity and leaf roster.</summary>
    [Fact]
    public void ShouldRetainImmutableFullReceiptsWhenForwardCompletes()
    {
        // Given: One optimized graph engine and one valid two-value input row.
        // When: Forward executes the complete graph once.
        OptimizedGraphForwardResult result = CreateGraphEngine(CreateConfiguration())
            .Forward(Workload(), ContiguousView([3, 4], [1, 2]), "receipt_batch");

        // Then: The graph receipt retains every leaf in exact execution order.
        AssertGraphReceipt(result.Receipt, "engine.forward", expectedLeafCount: 9);
        Assert.Equal(
            [
                "matrix_multiplication",
                "rms_norm_forward",
                "matrix_multiplication",
                "matrix_multiplication",
                "swiglu_forward",
                "matrix_multiplication",
                "residual_forward",
                "rms_norm_forward",
                "matrix_multiplication",
            ],
            result.Receipt.KernelOperations
        );
        Assert.Equal(
            new ulong?[] { null, 1, null, null, 2, null, null, 3, null },
            result.Receipt.LeafReceipts.Select(receipt => receipt.CacheSequence)
        );
        AssertImmutable(result.Receipt);
    }

    /// <summary>Verifies every projection-backward GEMM remains a distinct graph leaf.</summary>
    [Fact]
    public void ShouldRetainEighteenFullLeafReceiptsWhenBiasFreeBackwardCompletes()
    {
        // Given: One current forward cache for a bias-free optimized graph.
        OptimizedGraphEngine engine = CreateGraphEngine(CreateConfiguration());
        OptimizedGraphForwardResult forward = engine.Forward(
            Workload(),
            ContiguousView([3, 4], [1, 2]),
            "receipt_batch"
        );

        // When: Backward consumes the cache and evaluates the complete reverse graph.
        OptimizedGraphBackwardResult result = engine.Backward(
            Workload(),
            forward.ActivationCache,
            ContiguousView([0, 0], [1, 2]),
            "receipt_batch"
        );

        // Then: All eighteen leaves, including both projection GEMMs, remain explicit.
        AssertGraphReceipt(result.Receipt, "engine.backward", expectedLeafCount: 18);
        Assert.Equal(
            [
                "mean_squared_error_forward",
                "mean_squared_error_backward",
                "matrix_multiplication",
                "matrix_multiplication",
                "rms_norm_backward",
                "residual_backward",
                "matrix_multiplication",
                "matrix_multiplication",
                "swiglu_backward",
                "matrix_multiplication",
                "matrix_multiplication",
                "matrix_multiplication",
                "matrix_multiplication",
                "residual_forward",
                "rms_norm_backward",
                "residual_forward",
                "matrix_multiplication",
                "matrix_multiplication",
            ],
            result.Receipt.KernelOperations
        );
        Assert.Equal(
            new ulong?[]
            {
                4,
                4,
                null,
                null,
                3,
                null,
                null,
                null,
                2,
                null,
                null,
                null,
                null,
                null,
                1,
                null,
                null,
                null,
            },
            result.Receipt.LeafReceipts.Select(receipt => receipt.CacheSequence)
        );
        AssertImmutable(result.Receipt);
    }

    private static void AssertGraphReceipt(OptimizedGraphReceipt receipt, string operationId, int expectedLeafCount)
    {
        Assert.Equal(operationId, receipt.OperationId);
        Assert.Equal(expectedLeafCount, receipt.LeafReceipts.Count);
        Assert.Equal(expectedLeafCount, receipt.KernelOperations.Count);
        Assert.Equal(receipt.KernelOperations, receipt.LeafReceipts.Select(leaf => leaf.OperationId));
        Assert.All(receipt.LeafReceipts, leaf =>
        {
            Assert.Same(receipt.Scope, leaf.Scope);
            Assert.Same(receipt.Route, leaf.Route);
            Assert.NotEmpty(leaf.InputViewClasses);
            Assert.Equal("direct_execution", leaf.ExecutionDisposition);
            Assert.Equal(0, leaf.MaterializationRecordCount);
            Assert.All(leaf.InputViewClasses, viewClass => Assert.True(Enum.IsDefined(viewClass)));
        });
        Assert.Equal("receipt_batch", receipt.Scope.BatchIdentity.Value);
        Assert.Equal(64, receipt.Scope.ParameterGenerationId.Value.Length);
        Assert.NotEmpty(receipt.Route.ResolvedRouteIdentity);
    }

    private static void AssertImmutable(OptimizedGraphReceipt receipt)
    {
        IList<KernelExecutionReceipt> leaves = (IList<KernelExecutionReceipt>)receipt.LeafReceipts;
        IList<string> operations = (IList<string>)receipt.KernelOperations;
        Assert.Throws<NotSupportedException>(() => leaves[0] = leaves[1]);
        Assert.Throws<NotSupportedException>(() => operations[0] = "changed");
        Assert.NotEqual("changed", receipt.KernelOperations[0]);
    }
}
