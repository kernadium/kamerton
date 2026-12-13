using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.DataType;

/// <summary>Verifies the binding seam remains internal and single-authority.</summary>
public sealed class WhenDataTypeBindingBoundaryIsInspected
{
    /// <summary>Verifies no binding DTO, result, port, token, or root becomes public API.</summary>
    [Fact]
    public void ShouldKeepEveryBindingSeamTypeInternalWhenEducationalAssemblyLoads()
    {
        // Given: the complete set of binding-seam types
        Type[] seamTypes =
        [
            typeof(DataTypeBindingAuthenticationException),
            typeof(DataTypeCapabilityRefusal),
            typeof(DataTypeBindingResolution<>),
            typeof(IDataTypeBindingPort),
            typeof(DataTypeBindingTokens),
            typeof(ConversionBindingRequest),
            typeof(ResolvedConversionRouteIdentity),
            typeof(ConversionBindingResult),
            typeof(ConversionBinding),
            typeof(TensorMaterializationRequest),
            typeof(MaterializationAuthorizationCapability),
            typeof(DataTypeBindingCompositionRoot),
        ];

        // When: their public visibility is inspected
        Type[] publiclyVisible = Array.FindAll(seamTypes, static seamType => seamType.IsPublic);

        // Then: all twelve seam types remain internal
        Assert.Equal(12, seamTypes.Length);
        Assert.Empty(publiclyVisible);
    }

    /// <summary>Verifies only admission code may mint either opaque operation authority.</summary>
    [Fact]
    public void ShouldKeepOpaqueCapabilityConstructorsPrivateWhenConstructorsAreInspected()
    {
        // Given: nonpublic instance-constructor inspection
        const BindingFlags Constructors = BindingFlags.Instance | BindingFlags.NonPublic;

        // When: the opaque-authority and result constructors are retrieved
        ConstructorInfo conversion = Assert.Single(typeof(ConversionBinding).GetConstructors(Constructors));
        ConstructorInfo materializationAuthorization = Assert.Single(
            typeof(MaterializationAuthorizationCapability).GetConstructors(Constructors)
        );
        ConstructorInfo conversionResult = Assert.Single(typeof(ConversionBindingResult).GetConstructors(Constructors));

        // Then: authority construction is private and result construction is assembly-only
        Assert.True(conversion.IsPrivate);
        Assert.True(materializationAuthorization.IsPrivate);
        Assert.True(conversionResult.IsAssembly);
    }

    /// <summary>Verifies ConversionBinding.AdmitResult owns the sole result construction site.</summary>
    [Fact]
    public void ShouldFindOneConversionResultConstructionWhenProductionSourcesAreScanned()
    {
        // Given: the production tree and conversion-result constructor syntax
        const string Construction = "new ConversionBindingResult(";
        string dotnetRoot = FindDotnetSourceRoot();
        string educationalRoot = Path.Combine(dotnetRoot, "Kamerton.Educational");
        List<string> callSiteFiles = [];
        int callSiteCount = 0;

        // When: every educational C# source is scanned for constructor calls
        foreach (string sourcePath in Directory.EnumerateFiles(educationalRoot, "*.cs", SearchOption.AllDirectories))
        {
            int sourceCount = CountOccurrences(File.ReadAllText(sourcePath), Construction);
            callSiteCount += sourceCount;
            for (int occurrenceIndex = 0; occurrenceIndex < sourceCount; occurrenceIndex++)
            {
                callSiteFiles.Add(Path.GetRelativePath(educationalRoot, sourcePath));
            }
        }

        // Then: exactly one call exists in the conversion-binding source
        Assert.Equal(1, callSiteCount);
        Assert.Equal(Path.Combine("DataType", "ConversionBinding.cs"), Assert.Single(callSiteFiles));
    }

    /// <summary>Verifies only the runner composition root invokes authority admission.</summary>
    /// <param name="admissionCall">The exact admission call syntax.</param>
    [Theory]
    [InlineData("ConversionBindingRequest.FromAuthenticatedTokens(", Label = "conversion-request-derivation")]
    [InlineData("ConversionBinding.AdmitResult(", Label = "conversion-binding-admission")]
    [InlineData(
        "MaterializationAuthorizationCapability.AdmitRunnerGrant(",
        Label = "materialization-authorization-admission"
    )]
    public void ShouldFindOneRunnerCallWhenAuthorityAdmissionIsScanned(string admissionCall)
    {
        // Given: the production tree and one authority-admission call syntax
        string dotnetRoot = FindDotnetSourceRoot();
        string educationalRoot = Path.Combine(dotnetRoot, "Kamerton.Educational");
        List<string> callSiteFiles = [];

        // When: every educational C# source is scanned for the admission call
        foreach (string sourcePath in Directory.EnumerateFiles(educationalRoot, "*.cs", SearchOption.AllDirectories))
        {
            int sourceCount = CountOccurrences(File.ReadAllText(sourcePath), admissionCall);
            for (int occurrenceIndex = 0; occurrenceIndex < sourceCount; occurrenceIndex++)
            {
                callSiteFiles.Add(Path.GetRelativePath(educationalRoot, sourcePath));
            }
        }

        // Then: exactly one call exists in the runner composition root
        Assert.Equal(Path.Combine("Runner", "DataTypeBindingCompositionRoot.cs"), Assert.Single(callSiteFiles));
    }

    /// <summary>Verifies production contains only the materialization-grant entry-point declaration.</summary>
    [Fact]
    public void ShouldFindOnlyGrantEntryPointDeclarationWhenProductionSourcesAreScanned()
    {
        // Given: the production tree and the distinct materialization-grant entry-point syntax
        const string GrantEntryPoint = "FromCapabilitiesWithMaterializationGrantForComposition(";
        string dotnetRoot = FindDotnetSourceRoot();
        string educationalRoot = Path.Combine(dotnetRoot, "Kamerton.Educational");
        List<string> occurrenceFiles = [];

        // When: every educational C# source is scanned for declarations or calls
        foreach (string sourcePath in Directory.EnumerateFiles(educationalRoot, "*.cs", SearchOption.AllDirectories))
        {
            int sourceCount = CountOccurrences(File.ReadAllText(sourcePath), GrantEntryPoint);
            for (int occurrenceIndex = 0; occurrenceIndex < sourceCount; occurrenceIndex++)
            {
                occurrenceFiles.Add(Path.GetRelativePath(educationalRoot, sourcePath));
            }
        }

        // Then: only the composition root's entry-point declaration exists in production
        Assert.Equal(Path.Combine("Runner", "DataTypeBindingCompositionRoot.cs"), Assert.Single(occurrenceFiles));
    }

    private static int CountOccurrences(string source, string value)
    {
        int count = 0;
        int searchOffset = 0;
        while (
            source.IndexOf(value, searchOffset, StringComparison.Ordinal) is int occurrenceOffset
            && occurrenceOffset >= 0
        )
        {
            count++;
            searchOffset = occurrenceOffset + value.Length;
        }

        return count;
    }

    private static string FindDotnetSourceRoot()
    {
        DirectoryInfo? candidate = new(AppContext.BaseDirectory);
        while (candidate is not null)
        {
            string directSolution = Path.Combine(candidate.FullName, "Kamerton.slnx");
            if (File.Exists(directSolution))
            {
                return candidate.FullName;
            }

            string nestedRoot = Path.Combine(candidate.FullName, "src", "dotnet");
            if (File.Exists(Path.Combine(nestedRoot, "Kamerton.slnx")))
            {
                return nestedRoot;
            }

            candidate = candidate.Parent;
        }

        throw new DirectoryNotFoundException("The .NET source root is not an ancestor of the tests.");
    }
}
