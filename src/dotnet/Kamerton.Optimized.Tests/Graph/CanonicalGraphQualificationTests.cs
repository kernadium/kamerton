using System;
using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;
using Kamerton.TestSupport.StoredAnswerComparison;
using Xunit;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>Actual optimized graph captures judged by the current canonical tolerance implementation.</summary>
public sealed class CanonicalGraphQualificationTests
{
    /// <summary>
    /// The public prepared API reaches real BF16 vector chunks and tails against retained canonical data.
    /// </summary>
    [Fact]
    public async Task ShouldMatchRetainedCanonicalOutputWhenPreparedPredictionExecutesVectorTails()
    {
        // Given: authenticated case1b inputs/parameters and existing calibrated canonical answers.
        RetainedSelftestArtifact source = SelftestFixtureInventory.Current.ReadCaseManifest("1b", "bf16");
        byte[] manifest = source.CopyBytes();
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(
            manifest,
            source.ByteCount,
            source.Identity.Sha256,
            CanonicalStoredAnswerTransport.Current.ReadRetainedGoldenObject
        );
        (OptimizedExecution<BFloat16> owner, TensorViewBinding input, WorkloadConfiguration workload) =
            CanonicalGraphQualificationInputs.PreparedInputs(fixture);
        Assert.True(owner.ModelConfiguration.ModelWidth >= SimdExecution.LaneCount);
        Assert.NotEqual(0, owner.ModelConfiguration.IntermediateWidth % SimdExecution.LaneCount);
        BFloat16[] output = new BFloat16[checked(workload.BatchSize * owner.ModelConfiguration.OutputWidth)];
        // When: the non-friend consumer executes the actual prepared API, not retained expected bytes.
        OptimizedExecutionPublicConsumer.PredictInto(owner, workload, input, output);
        (SnapshotArtifactSource forward, SnapshotArtifactSource backward) = GraphSelftestExecution.Execute(
            fixture,
            ExecutionConfigurations.BFloat16Route
        );
        using (forward)
        using (backward)
        {
            TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
                StoredAnswerCaseCatalog.ReadVerifiedSnapshotBytes(forward),
                forward.Sha256,
                new TensorPackResourceBudget(forward.ByteCount, 64, forward.ByteCount)
            );
            int prediction = Array.FindIndex(records, record => record.Name == "prediction");
            Assert.True(prediction >= 0);
            byte[] payload = new byte[checked(output.Length * sizeof(ushort))];
            for (int index = 0; index < output.Length; index++)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(
                    payload.AsSpan(index * sizeof(ushort)),
                    BitConverter.BFloat16ToUInt16Bits(output[index])
                );
            }
            TensorPackRecord previous = records[prediction];
            records[prediction] = new(
                previous.Name,
                ElementDType.BFloat16,
                [(ulong)workload.BatchSize, (ulong)owner.ModelConfiguration.OutputWidth],
                payload
            );
            using SnapshotArtifactSource observed = SnapshotTensorArtifacts.Prepare([.. records]);
            using JsonDocument judged = await CanonicalStoredAnswerTransport.Current.ComparePhase01GraphCaptureAsync(
                manifest,
                observed,
                backward
            );
            // Then: the SAME independent canonical judge accepts, and rejects an authenticated zero-output mutation.
            JsonElement role = Assert.Single(judged.RootElement[0].GetProperty("roles").EnumerateArray(), row =>
                row.GetProperty("stored_name").GetString() is "prediction" or "logits"
            );
            Assert.True(role.GetProperty("result").GetProperty("passed").GetBoolean(), role.GetRawText());
            records[prediction] = new(
                previous.Name,
                ElementDType.BFloat16,
                previous.Dimensions,
                new byte[payload.Length]
            );
            using SnapshotArtifactSource changed = SnapshotTensorArtifacts.Prepare([.. records]);
            using JsonDocument rejected = await CanonicalStoredAnswerTransport.Current.ComparePhase01GraphCaptureAsync(
                manifest,
                changed,
                backward
            );
            JsonElement wrong = Assert.Single(rejected.RootElement[0].GetProperty("roles").EnumerateArray(), row =>
                row.GetProperty("stored_name").GetString() is "prediction" or "logits"
            );
            Assert.False(wrong.GetProperty("result").GetProperty("passed").GetBoolean());
        }
    }

    /// <summary>
    /// Every case1b persisted role requires a genuine canonical verdict; case1a keeps its seven declared gaps.
    /// </summary>
    /// <param name="rosterId">The current BF16 scenario selected by semantic roster identity.</param>
    /// <param name="persistedRoleCount">Complete forward/backward persisted role closure.</param>
    /// <param name="unqualifiedRoleCount">The installed policy's explicit NoEvidence count.</param>
    [Theory]
    [InlineData("1b", 16, 0, Label = "case1b")]
    [InlineData("1a", 17, 7, Label = "case1a-unqualified")]
    public async Task ShouldJudgeEveryNativeRoleWhenRetainedScenarioExecutes(
        string rosterId,
        int persistedRoleCount,
        int unqualifiedRoleCount
    )
    {
        // Given: authenticated independent scenario inputs, not injected expected activations.
        RetainedSelftestArtifact source = SelftestFixtureInventory.Current.ReadCaseManifest(rosterId, "bf16");
        string manifestDigest = source.Identity.Sha256;
        byte[] manifest = source.CopyBytes();
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(
            manifest,
            (ulong)manifest.LongLength,
            manifestDigest,
            CanonicalStoredAnswerTransport.Current.ReadRetainedGoldenObject
        );

        // When: two fresh optimized owners execute the exact same admitted SIMD BF16 route.
        (SnapshotArtifactSource firstForward, SnapshotArtifactSource firstBackward) = GraphSelftestExecution.Execute(
            fixture,
            ExecutionConfigurations.BFloat16Route
        );
        (SnapshotArtifactSource repeatedForward, SnapshotArtifactSource repeatedBackward) =
            GraphSelftestExecution.Execute(fixture, ExecutionConfigurations.BFloat16Route);
        using (firstForward)
        using (firstBackward)
        using (repeatedForward)
        using (repeatedBackward)
        using (
            JsonDocument judged = await CanonicalStoredAnswerTransport.Current.ComparePhase01GraphCaptureAsync(
                manifest,
                firstForward,
                firstBackward
            )
        )
        {
            // Then: same-route repeatability is separate from the independent canonical numerical verdicts.
            Assert.Equal(firstForward.Sha256, repeatedForward.Sha256);
            Assert.Equal(firstBackward.Sha256, repeatedBackward.Sha256);
            JsonElement[] phases = [.. judged.RootElement.EnumerateArray()];
            Assert.Equal(["forward", "backward"], phases.Select(phase => phase.GetProperty("phase").GetString()));
            Assert.All(phases, phase => Assert.Equal(manifestDigest, phase.GetProperty("manifest_sha256").GetString()));
            Assert.Equal(firstForward.Sha256, phases[0].GetProperty("observed_sha256").GetString());
            Assert.Equal(firstBackward.Sha256, phases[1].GetProperty("observed_sha256").GetString());
            JsonElement[] roles = [.. phases.SelectMany(phase => phase.GetProperty("roles").EnumerateArray())];
            Assert.Equal(persistedRoleCount, roles.Length);
            Assert.Equal(
                fixture.ComparisonSites.Order(StringComparer.Ordinal),
                roles.Select(role => role.GetProperty("stored_name").GetString()).Order(StringComparer.Ordinal)
            );
            Assert.Equal(
                unqualifiedRoleCount,
                roles.Count(role => role.GetProperty("result").TryGetProperty("status", out _))
            );
            Assert.All(roles, RequireVerdictOrDeclaredGap);
        }
    }

    /// <summary>
    /// Transport authentication rejects a changed native stream without rewriting its recorded identity.
    /// </summary>
    [Fact]
    public async Task ShouldRefuseChangedCaptureWhenNativeBytesNoLongerMatchTheirIdentity()
    {
        // Given: a real native forward/backward capture from independently retained inputs.
        RetainedSelftestArtifact source = SelftestFixtureInventory.Current.ReadCaseManifest("1b", "bf16");
        string digest = source.Identity.Sha256;
        byte[] manifest = source.CopyBytes();
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(
            manifest,
            (ulong)manifest.LongLength,
            digest,
            CanonicalStoredAnswerTransport.Current.ReadRetainedGoldenObject
        );
        (SnapshotArtifactSource forward, SnapshotArtifactSource backward) = GraphSelftestExecution.Execute(
            fixture,
            ExecutionConfigurations.BFloat16Route
        );
        using (forward)
        using (backward)
        {
            forward.Source.Position = 0;
            byte[] copy = new byte[checked((int)forward.ByteCount)];
            forward.Source.ReadExactly(copy);
            using SnapshotArtifactSource changed = SnapshotArtifactSource.Authenticate(
                new MemoryStream(copy),
                forward.ByteCount,
                forward.Sha256,
                new TensorPackResourceBudget(
                    forward.ByteCount,
                    checked((uint)forward.Inventory.GetArrayLength()),
                    forward.ByteCount
                )
            );
            // When: the actual source stream changes after its physical inventory was authenticated.
            changed.Source.Position = 0;
            int original = changed.Source.ReadByte();
            changed.Source.Position = 0;
            changed.Source.WriteByte((byte)(original ^ 1));

            // Then: the existing SHA binding refuses before a numerical verdict can be consumed.
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                CanonicalStoredAnswerTransport.Current.ComparePhase01GraphCaptureAsync(manifest, changed, backward)
            );
        }
    }

    private static void RequireVerdictOrDeclaredGap(JsonElement role)
    {
        JsonElement result = role.GetProperty("result");
        if (result.TryGetProperty("status", out JsonElement status))
        {
            Assert.Equal("no_evidence", status.GetString());
            Assert.Equal("calibrated_required_control_evidence", result.GetProperty("reason_id").GetString());
            Assert.False(result.TryGetProperty("passed", out _));
            Assert.NotEmpty(result.GetProperty("unresolved_requirement_ids").EnumerateArray());
        }
        else
        {
            Assert.True(result.GetProperty("passed").GetBoolean(), result.GetRawText());
        }
    }

    /// <summary>A valid physical pack must still satisfy every independent role, shape and numerical check.</summary>
    /// <param name="defect">One deliberately incorrect but freshly authenticated native output.</param>
    [Theory]
    [InlineData("missing-role", Label = "missing-role")]
    [InlineData("wrong-shape", Label = "wrong-shape")]
    [InlineData("wrong-value", Label = "wrong-value")]
    public async Task ShouldRejectIncorrectNativeOutputWhenPhysicalIdentityIsValid(string defect)
    {
        // Given: actual case1b outputs with a deliberate defect, not a changed golden or tolerance.
        RetainedSelftestArtifact source = SelftestFixtureInventory.Current.ReadCaseManifest("1b", "bf16");
        string digest = source.Identity.Sha256;
        byte[] manifest = source.CopyBytes();
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(
            manifest,
            (ulong)manifest.LongLength,
            digest,
            CanonicalStoredAnswerTransport.Current.ReadRetainedGoldenObject
        );
        (SnapshotArtifactSource forward, SnapshotArtifactSource backward) = GraphSelftestExecution.Execute(
            fixture,
            ExecutionConfigurations.BFloat16Route
        );
        using (forward)
        using (backward)
        {
            TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
                StoredAnswerCaseCatalog.ReadVerifiedSnapshotBytes(forward),
                forward.Sha256,
                new TensorPackResourceBudget(forward.ByteCount, 3, forward.ByteCount)
            );
            if (defect == "missing-role")
            {
                records = [.. records.Skip(1)];
            }
            else
            {
                TensorPackRecord output = records[^1];
                byte[] payload = output.Payload.ToArray();
                ulong[] shape = output.Dimensions.ToArray();
                if (defect == "wrong-shape")
                {
                    Array.Reverse(shape);
                }
                else
                {
                    BinaryPrimitives.WriteUInt16LittleEndian(payload, 0x4700); // Exactly 32768 in BF16, not an epsilon.
                }
                records[^1] = new TensorPackRecord(output.Name, output.DType, shape, payload);
            }
            // When: the ordinary codec authenticates this new physical pack before the SAME canonical judge runs.
            using SnapshotArtifactSource changed = SnapshotTensorArtifacts.Prepare([.. records]);

            // Then: role/shape contradictions refuse, while a complete wrong value produces a numerical FAIL.
            if (defect == "wrong-value")
            {
                using JsonDocument judged =
                    await CanonicalStoredAnswerTransport.Current.ComparePhase01GraphCaptureAsync(
                        manifest,
                        changed,
                        backward
                    );
                JsonElement output = Assert.Single(judged.RootElement[0].GetProperty("roles").EnumerateArray(), role =>
                    role.GetProperty("stored_name").GetString() == "logits"
                );
                Assert.False(output.GetProperty("result").GetProperty("passed").GetBoolean());
            }
            else
            {
                InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
                    CanonicalStoredAnswerTransport.Current.ComparePhase01GraphCaptureAsync(manifest, changed, backward)
                );
                Assert.Contains(
                    defect == "missing-role"
                        ? "mandatory persisted role closure differs"
                        : "exact dtype or shape differs",
                    error.Message,
                    StringComparison.Ordinal
                );
            }
        }
    }
}

internal static class CanonicalGraphQualificationInputs
{
    internal static (OptimizedExecution<BFloat16>, TensorViewBinding, WorkloadConfiguration) PreparedInputs(
        RetainedSelftestCase fixture
    )
    {
        RetainedSelftestArtifact config = fixture.ReadArtifact(
            "configuration",
            ConfigurationRecord.ContractId,
            "application/json"
        );
        ConfigurationCandidate candidate = ConfigurationCodec.Parse(
            config.CopyBytes(),
            checked((int)config.ByteCount),
            config.Identity.Sha256
        );
        ConfigurationRecord selected = ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                candidate.ContractId,
                candidate.ModelConfiguration,
                candidate.WorkloadConfiguration,
                null,
                ExecutionConfigurations.BFloat16Route
            )
        );
        RetainedSelftestArtifact parameters = fixture.ReadTensorPack("initial_parameters");
        RetainedSelftestArtifact logicalInput = fixture.ReadTensorPack("logical_input");
        using Stream parameterSource = parameters.OpenRead();
        OptimizedParameterRegistry registry = OptimizedForwardInputs.Parameters(
            parameterSource,
            parameters.ByteCount,
            parameters.Identity.Sha256,
            selected
        );
        using Stream inputSource = logicalInput.OpenRead();
        TensorViewBinding input = OptimizedForwardInputs.Batch<BFloat16>(
            inputSource,
            logicalInput.ByteCount,
            logicalInput.Identity.Sha256,
            "input",
            selected
        );
        OptimizedExecution<BFloat16> owner = OptimizedExecution.CreateGraph<BFloat16>(
            selected.ModelConfiguration,
            selected.ExecutionConfiguration,
            registry.ToDictionary(
                entry => entry.Name.CanonicalName,
                entry => entry.Tensor.BindDirect<float>("Canonical primary"),
                StringComparer.Ordinal
            )
        );
        return (owner, input, new(selected.WorkloadConfiguration!.BatchSize, null));
    }
}
