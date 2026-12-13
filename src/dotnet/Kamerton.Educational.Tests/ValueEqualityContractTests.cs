using System;
using System.Linq;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Xunit;

namespace Kamerton.Educational.Tests;

/// <summary>Verifies reference-type value equality has one consistent public syntax.</summary>
public sealed class ValueEqualityContractTests
{
    /// <summary>Verifies custom value equality never silently falls back to reference operators.</summary>
    [Fact]
    public void ShouldExposeMatchingOperatorsWhenReferenceTypeImplementsEquatable()
    {
        // Given: Every concrete production reference type that declares value equality.
        Type[] valueTypes =
        [
            .. typeof(TensorShape)
                .Assembly.GetTypes()
                .Where(IsConcreteReferenceValueType)
                .OrderBy(type => type.FullName, StringComparer.Ordinal),
        ];

        // When: Their declared equality and inequality operators are located.
        string[] incompleteTypes =
        [
            .. valueTypes.Where(type => !DeclaresConsistentOperators(type)).Select(type => type.FullName ?? type.Name),
        ];

        // Then: No value-equality type leaves == and != with reference semantics.
        Assert.NotEmpty(valueTypes);
        Assert.Empty(incompleteTypes);
    }

    private static bool IsConcreteReferenceValueType(Type candidate)
    {
        return candidate is { IsClass: true, IsAbstract: false }
            && candidate
                .GetInterfaces()
                .Any(implemented =>
                    implemented.IsGenericType
                    && implemented.GetGenericTypeDefinition() == typeof(IEquatable<>)
                    && implemented.GenericTypeArguments[0] == candidate
                );
    }

    private static bool DeclaresConsistentOperators(Type candidate)
    {
        MethodInfo? equality = DeclaredOperator(candidate, "op_Equality");
        MethodInfo? inequality = DeclaredOperator(candidate, "op_Inequality");
        object?[] nullOperands = [null, null];
        return equality?.ReturnType == typeof(bool)
            && inequality?.ReturnType == typeof(bool)
            && equality.Invoke(null, nullOperands) is true
            && inequality.Invoke(null, nullOperands) is false;
    }

    private static MethodInfo? DeclaredOperator(Type candidate, string operatorName)
    {
        return candidate.GetMethod(
            operatorName,
            BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly,
            binder: null,
            types: [candidate, candidate],
            modifiers: null
        );
    }
}
