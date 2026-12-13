using System;
using System.Linq;
using System.Reflection;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Executions;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies the exact public native/host seams and zero-API executable bootstrap leaf.</summary>
public sealed class RunnerAssemblyBoundaryTests
{
    /// <summary>
    /// Verifies that the executable runner assembly consumes only the host entry point and exports no types.
    /// </summary>
    [Fact]
    public void ShouldKeepExecutableAssemblyAtBootstrapBoundaryWhenAssemblyLoads()
    {
        // Given: The loaded executable runner assembly
        Assembly runnerAssembly = Assembly.Load("Kamerton.Educational.Runner");

        // When: Its referenced assemblies are collected in stable order
        string[] referencedAssemblies =
        [
            .. runnerAssembly
                .GetReferencedAssemblies()
                .Select(reference => reference.Name ?? string.Empty)
                .Order(StringComparer.Ordinal),
        ];

        // Then: It references the host, not contracts, and exports no public types
        Assert.Contains("Kamerton.Educational", referencedAssemblies, StringComparer.Ordinal);
        Assert.DoesNotContain("Kamerton.Contracts", referencedAssemblies, StringComparer.Ordinal);
        Assert.Empty(runnerAssembly.GetExportedTypes());
    }

    /// <summary>
    /// Verifies only the native execution values and process host are exported, not implementation registries.
    /// </summary>
    [Fact]
    public void ShouldExportOnlyNativeExecutionAndRunnerHostWhenEducationalAssemblyLoads()
    {
        // Given: The assembly containing the educational runner host
        Assembly educationalAssembly = typeof(EducationalRunnerHost).Assembly;

        // When: Its exported types and declared public host methods are inspected
        Type[] exportedTypes = educationalAssembly.GetExportedTypes();
        string[] referencedAssemblies =
        [
            .. educationalAssembly
                .GetReferencedAssemblies()
                .Select(reference => reference.Name ?? string.Empty)
                .Order(StringComparer.Ordinal),
        ];
        MethodInfo[] hostMethods = typeof(EducationalRunnerHost).GetMethods(
            BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly
        );

        // Then: Native exports are exact, while the separate process host still exposes only Run.
        Assert.Contains("Kamerton.RunnerSupport", referencedAssemblies, StringComparer.Ordinal);
        Type[] expectedTypes =
        [
            typeof(TensorView),
            typeof(DataTypeException),
            typeof(OperatorException),
            typeof(EducationalExecution),
            typeof(EducationalExecutionForwardResult),
            typeof(EducationalExecutionBackwardResult),
            typeof(EducationalExecutionSnapshot),
            typeof(EducationalExecutionStepResult),
            typeof(EducationalExecutionCheckpoint),
            typeof(EducationalRunnerHost),
            typeof(EducationalCapabilitySnapshot),
            typeof(EducationalDTypeCapability),
        ];
        Assert.Equal(
            expectedTypes.OrderBy(type => type.FullName, StringComparer.Ordinal),
            exportedTypes.OrderBy(type => type.FullName, StringComparer.Ordinal)
        );
        MethodInfo run = Assert.Single(hostMethods);
        Assert.Equal(nameof(EducationalRunnerHost.Run), run.Name);
        Assert.Equal(typeof(int), run.ReturnType);
        ParameterInfo parameter = Assert.Single(run.GetParameters());
        Assert.Equal(typeof(string[]), parameter.ParameterType);
    }

    /// <summary>
    /// Exports existing catchable errors without exposing construction or mutable classification authority.
    /// </summary>
    [Fact]
    public void ShouldExposeReadOnlyNativeRefusalsWhenExceptionTypesAreInspected()
    {
        // Given: Existing educational error types and the single shared nonfinite-validation error.
        Type[] errorTypes =
        [
            typeof(OperatorException),
            typeof(DataTypeException),
            typeof(NonFiniteException),
            typeof(OptimizerException),
        ];

        // When: Their public constructors, classification members, and shared-package exports are inspected.
        Type[] sharedExports = typeof(NonFiniteException).Assembly.GetExportedTypes();
        PropertyInfo operatorCode = typeof(OperatorException).GetProperty(nameof(OperatorException.Code))!;
        PropertyInfo nonFiniteCode = typeof(NonFiniteException).GetProperty(nameof(NonFiniteException.Code))!;

        // Then: Only the existing nonfinite error leaves the shared package, and no caller can construct or mutate
        // errors.
        Assert.Equal([typeof(NonFiniteException)], sharedExports);
        Assert.All(errorTypes, errorType => Assert.Empty(errorType.GetConstructors()));
        Assert.Null(operatorCode.SetMethod);
        Assert.Null(nonFiniteCode.SetMethod);
        Assert.Equal(typeof(ArithmeticException), typeof(NonFiniteException).BaseType);
    }

    /// <summary>Only the existing optimizer failure and bounded persisted-input port are exported.</summary>
    [Fact]
    public void ShouldExposeOnlyFailureAndBoundedInputPortWhenOptimizerArtifactExportsAreInspected()
    {
        // Given: The existing shared exception with its original message and inner cause.
        InvalidOperationException cause = new("candidate failure");
        OptimizerException error = new("optimizer refusal", cause);
        Type exceptionType = typeof(OptimizerException);

        // When: The optimizer-artifact namespace's actual exported surface is inspected.
        Type[] exports =
        [
            .. exceptionType.Assembly.GetExportedTypes().Where(type => type.Namespace == exceptionType.Namespace),
        ];

        // Then: Catchability adds no public constructor, state/provider type, or new classification member.
        Assert.Equal(
            [typeof(IOptimizerBoundedByteSource), exceptionType],
            exports.OrderBy(type => type.Name, StringComparer.Ordinal)
        );
        Assert.True(exceptionType.IsSealed);
        Assert.Equal(typeof(Exception), exceptionType.BaseType);
        Assert.Empty(exceptionType.GetConstructors());
        Assert.Null(exceptionType.GetProperty("Code"));
        Assert.Equal("optimizer refusal", error.Message);
        Assert.Same(cause, error.InnerException);
    }
}
