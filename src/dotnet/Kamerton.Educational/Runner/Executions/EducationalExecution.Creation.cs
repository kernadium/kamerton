using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Engine.Parameter;

namespace Kamerton.Educational.Runner.Executions;

public sealed partial class EducationalExecution
{
    /// <summary>
    /// Queries this engine's current capability decisions without allocating graph or optimizer state.
    /// </summary>
    /// <param name="executionConfiguration">
    /// An exact existing scalar execution configuration; no profile substitution is performed.
    /// </param>
    /// <remarks>Observed capability facts are not an artifact-backed conformance or release certificate.</remarks>
    public static EducationalCapabilitySnapshot QueryCapabilities(ExecutionConfiguration executionConfiguration)
    {
        return EducationalCapabilities.QueryCapabilities(
            ExecutionConfigurationMapper.FromProtocol(executionConfiguration)
        );
    }

    /// <summary>Gets the existing exact FP32 scalar configuration, not a new execution mode.</summary>
    public static ExecutionConfiguration Float32Route =>
        ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );

    /// <summary>Gets the existing exact BF16 scalar conformance configuration.</summary>
    public static ExecutionConfiguration BFloat16Route =>
        ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Bfloat16Conformance)
        );

    /// <summary>
    /// Creates graph execution from complete FP32 primaries without running parameter initialization.
    /// </summary>
    /// <param name="modelConfiguration">Validated shape and loss; the seed is not consumed.</param>
    /// <param name="executionConfiguration">Exact registered scalar route.</param>
    /// <param name="parameters">
    /// Exact canonical-name FP32 tensors, copied in logical order to independent storage.
    /// </param>
    public static EducationalExecution CreateGraph(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        IReadOnlyDictionary<string, TensorView> parameters
    )
    {
        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(executionConfiguration);
        AdmittedConfiguration configuration = CaptureConfiguration(
            modelConfiguration,
            executionConfiguration,
            null,
            execution
        );
        ParameterRegistry captured = ParameterRegistry.Capture(configuration.ModelConfiguration, parameters);
        return new EducationalExecution(configuration, captured, execution, null, null, null);
    }

    /// <summary>
    /// Adopts a private parameter registry only after its process generation authority has authenticated.
    /// </summary>
    internal static EducationalExecution AdoptGraphParameters(
        ModelConfiguration model,
        ExecutionConfiguration route,
        ParameterRegistry parameters
    )
    {
        ValidatedExecutionConfiguration execution = ExecutionConfigurationMapper.FromProtocol(route);
        AdmittedConfiguration configuration = CaptureConfiguration(model, route, null, execution);
        return new EducationalExecution(configuration, parameters, execution, null, null, null);
    }

    private static AdmittedConfiguration CaptureConfiguration(
        ModelConfiguration modelConfiguration,
        ExecutionConfiguration executionConfiguration,
        OptimizerConfiguration? optimizerConfiguration,
        ValidatedExecutionConfiguration execution
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        NumericDtype computeDtype =
            execution.Profile == EducationalExecutionProfile.Fp32Diagnostic
                ? NumericDtype.Float32
                : NumericDtype.Bfloat16;
        EngineNeutralExecutionConfiguration identity = new(
            engineId: executionConfiguration.EngineId,
            backendId: executionConfiguration.BackendId,
            providerId: executionConfiguration.ProviderId,
            configurationId: executionConfiguration.ConfigurationId,
            targetId: executionConfiguration.TargetId,
            deviceId: executionConfiguration.DeviceId,
            masterDtype: NumericDtype.Float32,
            computeDtype: computeDtype,
            accumulationDtype: NumericDtype.Float32,
            storageDtype: computeDtype,
            materializationPermission: executionConfiguration.MaterializationPermission
        );
        ConfigurationRecord record = new(
            AdmittedConfiguration.ContractId,
            modelConfiguration,
            null,
            optimizerConfiguration,
            identity
        );
        byte[] payload = ConfigurationCodec.Serialize(record);
        return AdmittedConfiguration.Admit(payload, payload.Length, ConfigurationCodec.ComputeSha256(payload));
    }
}
