using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Complete direct optimizer transactions match the independent reference byte for byte.</summary>
public sealed class MuonReferenceStepTests
{
    /// <summary>
    /// Three steps cover both momentum representations, rectangular matrices, block tails and freezing.
    /// </summary>
    [Theory]
    [InlineData(0, Label = "fp32-tall")]
    [InlineData(1, Label = "fp32-wide")]
    [InlineData(2, Label = "fp32-tail")]
    [InlineData(3, Label = "q8-tall")]
    [InlineData(4, Label = "q8-wide")]
    [InlineData(5, Label = "q8-tail")]
    public void ShouldMatchEveryReferenceBitWhenCompleteStepsAreApplied(int caseIndex)
    {
        // Given: reference-generated inputs, with no educational implementation used for expectations.
        using JsonDocument document = JsonDocument.Parse(
            File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "muon-step-kat.json"))
        );
        Assert.Equal("kamerton.muon-step-kat/v1", document.RootElement.GetProperty("schema").GetString());
        JsonElement fixture = document.RootElement.GetProperty("cases")[caseIndex];
        ParameterShapePlan plan = MuonTestContext.Plan(
            fixture.GetProperty("model_width").GetInt32(),
            fixture.GetProperty("intermediate_width").GetInt32()
        );
        OptimizerVariant variant =
            fixture.GetProperty("variant").GetString() == "muon_hybrid32"
                ? OptimizerVariant.MuonHybrid32
                : OptimizerVariant.MuonHybridBlockwise8Bit;
        OptimizerConfiguration configuration = new(
            variant,
            0.03125,
            0.5,
            0.25,
            0.0009765625,
            0.125,
            new OptimizerVariantPayload(),
            0.5
        );
        ParameterRegistry parameters = InitialParameters(fixture, plan);
        OptimizerState state = OptimizerStateFactory.Create(
            configuration,
            plan,
            new OptimizerParameterSourceAdapter(parameters)
        );
        EducationalOptimizer optimizer = new(configuration, plan);
        foreach (JsonElement step in fixture.GetProperty("steps").EnumerateArray())
        {
            List<GradientRegistryCandidate> gradients = Gradients(fixture, parameters);
            List<string> frozen = [];
            foreach (JsonElement ordinal in step.GetProperty("frozen_cohorts").EnumerateArray())
            {
                frozen.Add(ordinal.GetString()!);
            }
            // When: actual engine dispatch executes a generation-bound parameter/state transaction.
            OptimizerStepCandidate candidate = optimizer.Step(
                new(
                    new OptimizerParameterSourceAdapter(parameters),
                    new OptimizerGradientSourceAdapter(GradientRegistry.Create(parameters, gradients)),
                    state,
                    FreezeSelection.Create(OptimizerCohortLayout.Create(plan), frozen.ToArray())
                ),
                new OptimizerParameterUpdateTransactionAdapter(parameters)
            );
            parameters = Assert.IsType<OptimizerParameterSourceAdapter>(candidate.ParameterSource).Registry;
            state = candidate.OptimizerState;
            // Then: every stored parameter and optimizer-state byte matches, including exact age/count fields.
            foreach (ParameterRegistryEntry parameter in parameters)
            {
                Assert.Equal(
                    step.GetProperty("parameters").GetProperty(parameter.Name.CanonicalName).GetString(),
                    Encode(parameter.Tensor.GetReadOnlyStorage<float>())
                );
            }
            TensorPackRecord[] records = OptimizerStateRecords.CreateRecords(plan, state);
            Assert.Equal(records.Length, step.GetProperty("state_records").GetPropertyCount());
            foreach (TensorPackRecord record in records)
            {
                Assert.Equal(
                    step.GetProperty("state_records").GetProperty(record.Name).GetString(),
                    Convert.ToHexStringLower(record.Payload)
                );
            }
        }
    }

    /// <summary>The reference's initial parameters, decoded into the educational registry in plan order.</summary>
    private static ParameterRegistry InitialParameters(JsonElement fixture, ParameterShapePlan plan)
    {
        ParameterRegistryEntry[] entries = new ParameterRegistryEntry[plan.Count];
        for (int index = 0; index < plan.Count; index++)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            entries[index] = new(
                descriptor.Name,
                TensorView.AdmitContiguous(
                    Decode(fixture.GetProperty("initial_parameters").GetProperty(descriptor.Name.CanonicalName)),
                    descriptor.Shape,
                    ElementDType.Binary32
                )
            );
        }
        return ParameterRegistry.CreateUpdated(entries);
    }

    /// <summary>
    /// The reference's gradients for every current parameter; the reference uses the same ones each step.
    /// </summary>
    private static List<GradientRegistryCandidate> Gradients(JsonElement fixture, ParameterRegistry parameters)
    {
        List<GradientRegistryCandidate> gradients = [];
        foreach (ParameterRegistryEntry parameter in parameters)
        {
            gradients.Add(
                new(
                    parameter.Name,
                    TensorView.AdmitContiguous(
                        Decode(fixture.GetProperty("gradients").GetProperty(parameter.Name.CanonicalName)),
                        parameter.Tensor.Shape,
                        ElementDType.Binary32
                    )
                )
            );
        }
        return gradients;
    }

    private static float[] Decode(JsonElement value)
    {
        byte[] bytes = Convert.FromHexString(value.GetString()!);
        float[] result = new float[bytes.Length / sizeof(float)];
        for (int index = 0; index < result.Length; index++)
        {
            result[index] = BitConverter.Int32BitsToSingle(
                BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(index * sizeof(float)))
            );
        }
        return result;
    }

    private static string Encode(ReadOnlySpan<float> values)
    {
        byte[] bytes = new byte[values.Length * sizeof(float)];
        for (int index = 0; index < values.Length; index++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(
                bytes.AsSpan(index * sizeof(float)),
                BitConverter.SingleToInt32Bits(values[index])
            );
        }
        return Convert.ToHexStringLower(bytes);
    }
}
