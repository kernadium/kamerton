using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.State;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>Both engines exercise the same generic owned-state refusal boundaries.</summary>
public sealed class OwnedStateHookTests
{
    private sealed record OwnedShape(ParameterName Name, TensorShape Shape) : IOptimizerParameterShape;

    private sealed class OwnedStorage(TensorShape shape) : OptimizerMomentStorage(shape);

    private static OwnedShape Parameter() => new(new ParameterName("input_projection.weight"), new TensorShape([2]));

    private static OptimizerStateRecordRole OwnedRole =>
        (OptimizerStateRecordRole)((int)OptimizerStateRecordRole.UpdateCount + 1);

    private static OptimizerStateRecordDescriptor Entry(OwnedShape parameter) =>
        new(parameter.Name.CanonicalName + ".owned", ElementDType.Binary32, parameter.Shape, OwnedRole, 0);

    /// <summary>Invalid record authority is refused before any record values are requested.</summary>
    [Theory]
    [InlineData("empty", Label = "empty")]
    [InlineData("index", Label = "foreign-index")]
    [InlineData("prefix", Label = "foreign-prefix")]
    [InlineData("shared", Label = "shared-role")]
    [InlineData("unknown", Label = "unknown-role")]
    [InlineData("duplicate", Label = "duplicate-name")]
    public void ShouldRefuseOwnedEntriesWhenRecordAuthorityDiffers(string mutation)
    {
        // Given: one valid parameter and an adjacent malformed owned record inventory.
        OwnedShape parameter = Parameter();
        OptimizerStateRecordDescriptor original = Entry(parameter);
        OptimizerStateRecordDescriptor changed = new(
            mutation == "prefix" ? "output_projection.weight.owned" : original.Name,
            original.DType,
            original.Shape,
            mutation == "shared" ? OptimizerStateRecordRole.Binary32FirstMoment
                : mutation == "unknown" ? (OptimizerStateRecordRole)int.MaxValue
                : original.Role,
            mutation == "index" ? 1 : 0
        );
        OptimizerStateRecordDescriptor[] entries = mutation switch
        {
            "empty" => [],
            "duplicate" => [changed, changed],
            _ => [changed],
        };
        // When: shared layout admission authenticates the engine's declared entries.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerOwnedState.RequireEntries(parameter, 0, entries)
        );
        // Then: malformed ownership never reaches a writer or an untyped dictionary failure.
        Assert.Contains("Owned parameter record", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Engine-owned one-moment state does not masquerade as a shared AdamW pair.</summary>
    [Fact]
    public void ShouldExposeOnlyOneMomentWhenAnOwnedStateIsConstructed()
    {
        // Given: one engine-owned storage object and the ordinary shared binary32 representation.
        OwnedShape parameter = Parameter();
        OwnedStorage storage = new(parameter.Shape);
        // When: the generic one-moment constructor and debugger view inspect it.
        OptimizerParameterMomentState state = new(parameter.Name, storage);
        OptimizerParameterMomentStateDebugView debug = new(state);
        // Then: the second moment refuses, debugger access stays safe, and shared storage is refused.
        Assert.Equal(OptimizerMomentStorageKind.EngineOwned, storage.StorageKind);
        Assert.False(state.HasSecondMoment);
        Assert.Null(debug.SecondMoment);
        Assert.Throws<OptimizerException>(() => state.SecondMoment);
        Assert.Throws<OptimizerException>(() =>
            new OptimizerParameterMomentState(parameter.Name, Binary32MomentStorage.CreateFresh(parameter.Shape))
        );
        Assert.Single(OptimizerOwnedState.RequireEntries(parameter, 0, [Entry(parameter)]));
    }

    /// <summary>The lookup cannot expose another parameter or an age record.</summary>
    [Fact]
    public void ShouldRefuseForeignRecordsWhenAnOwnedDecoderRequestsThem()
    {
        // Given: a lookup limited to one declared parameter record.
        OwnedShape parameter = Parameter();
        OptimizerOwnedRecordLookup records = new([Entry(parameter)], new Dictionary<string, TensorPackRecord>());
        // When: the decoder tries to read outside its declared names.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            records.Binary32("optimizer_state.first_beta_product").ToArray()
        );
        // Then: denial happens before the underlying record map is read.
        Assert.Contains("another parameter", error.Message, StringComparison.Ordinal);
    }

    /// <summary>A planted larger per-variant limit controls the initial bounded read.</summary>
    [Fact]
    public void ShouldDeriveTheReadCapWhenTheRegisteredMaximumChanges()
    {
        // Given: current exact descriptor limits and a planted larger bound.
        ulong maximum = OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount;
        // When: the same production derivation consumes that larger registry.
        ulong observed = OptimizerStateArtifactCodec.RegisteredDescriptorMaximum([1404, maximum, maximum + 1]);
        // Then: the maximum is derived, while empty or zero registries cannot pass.
        Assert.Equal(1515UL, maximum);
        Assert.Equal(maximum + 1, observed);
        Assert.Throws<OptimizerException>(() => OptimizerStateArtifactCodec.RegisteredDescriptorMaximum([]));
        Assert.Throws<OptimizerException>(() => OptimizerStateArtifactCodec.RegisteredDescriptorMaximum([0]));
    }

    /// <summary>An engine-owned representation never falls through the shared q8 branch.</summary>
    [Fact]
    public void ShouldRefuseOwnedStorageWhenTheSharedInventoryIsCalledDirectly()
    {
        // Given: an engine-owned kind, which only an engine policy can describe.
        OwnedShape parameter = Parameter();
        // When: shared AdamW layout is called without that policy.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateRecordInventory.CreateParameterEntries(parameter, OptimizerMomentStorageKind.EngineOwned, 0)
        );
        // Then: no q8 inventory is fabricated for an unknown representation.
        Assert.Contains("engine-owned", error.Message, StringComparison.Ordinal);
    }

    private readonly struct AliasingPolicy : IOptimizerMomentStoragePolicy<OwnedShape>
    {
        public static OptimizerMomentStorageKind GetMomentStorageKind(
            OptimizerVariant variant,
            OwnedShape descriptor
        ) => OptimizerMomentStorageKind.EngineOwned;

        public static OptimizerParameterMomentState CaptureOwnedParameterState(
            OwnedShape descriptor,
            OptimizerParameterMomentState state
        ) => state;

        public static void RequireOwnedParameterState(
            OptimizerVariant variant,
            OwnedShape descriptor,
            OptimizerParameterMomentState state
        ) { }
    }

    private readonly struct WrongCountPolicy : IOptimizerMomentStoragePolicy<OwnedShape>
    {
        public static OptimizerMomentStorageKind GetMomentStorageKind(
            OptimizerVariant variant,
            OwnedShape descriptor
        ) => OptimizerMomentStorageKind.EngineOwned;

        public static OptimizerStateRecordValues SelectOwnedRecordValues(
            OptimizerStateRecordDescriptor record,
            OptimizerParameterMomentState state
        ) => OptimizerStateRecordValues.Binary32(new float[1]);
    }

    private readonly struct WrongTypePolicy : IOptimizerMomentStoragePolicy<OwnedShape>
    {
        public static OptimizerMomentStorageKind GetMomentStorageKind(
            OptimizerVariant variant,
            OwnedShape descriptor
        ) => OptimizerMomentStorageKind.EngineOwned;

        public static OptimizerStateRecordValues SelectOwnedRecordValues(
            OptimizerStateRecordDescriptor record,
            OptimizerParameterMomentState state
        ) => OptimizerStateRecordValues.Unsigned8(new byte[2]);
    }

    /// <summary>An owned value producer must satisfy the declared record's dtype and extent.</summary>
    [Theory]
    [InlineData(false, Label = "wrong-count")]
    [InlineData(true, Label = "wrong-dtype")]
    public void ShouldRefuseMismatchedValuesWhenAnOwnedEncoderSelectsItsPayload(bool wrongType)
    {
        // Given: a correct binary32 two-element record and an intentionally faulty engine policy.
        OwnedShape parameter = Parameter();
        OptimizerParameterMomentState state = new(parameter.Name, new OwnedStorage(parameter.Shape));
        UpdateCohortAgeState ages = UpdateCohortAgeState.CreateFresh(1);
        // When: the real selector calls that policy before whole or streamed encoding.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
        {
            if (wrongType)
            {
                _ = OptimizerStateRecordValues
                    .Select<OwnedShape, WrongTypePolicy>(Entry(parameter), [state], ages)
                    .Encode();
            }
            else
            {
                _ = OptimizerStateRecordValues
                    .Select<OwnedShape, WrongCountPolicy>(Entry(parameter), [state], ages)
                    .Encode();
            }
        });
        // Then: a wrong physical representation never reaches a record source.
        Assert.Contains("wrong dtype or element count", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Returning the original owned state is not an immutable emission capture.</summary>
    [Fact]
    public void ShouldRefuseAliasingWhenAnOwnedCaptureReturnsItsInput()
    {
        // Given: a planted capture policy that returns exactly the original object.
        OwnedShape parameter = Parameter();
        OptimizerParameterMomentState state = new(parameter.Name, new OwnedStorage(parameter.Shape));
        // When: the actual shared capture path asks that policy for independent storage.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerMomentStateAdmission.CreateAuthenticatedEntries<OwnedShape, AliasingPolicy>(
                [parameter],
                OptimizerVariant.AdamW32,
                [state]
            )
        );
        // Then: no shared reference is emitted as a captured immutable payload.
        Assert.Contains("independent storage", error.Message, StringComparison.Ordinal);
    }
}
