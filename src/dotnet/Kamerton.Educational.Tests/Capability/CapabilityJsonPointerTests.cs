using System;
using System.Collections.Generic;
using System.Text.Json;
using Kamerton.Contracts.V1.Capability;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies RFC 6901 JSON Pointer resolution in <see cref="CapabilityJsonPointer" />.</summary>
public sealed class WhenCapabilityJsonPointerResolves
{
    private const string DocumentJson =
        "{\"outer\":{\"inner\":\"leaf\"},\"items\":[{\"name\":\"first\"},{\"name\":\"second\"}],"
        + "\"a/b\":\"slash-key\",\"m~n\":\"tilde-key\",\"~1\":\"tilde-one-key\","
        + "\"/\":\"slash-only-key\",\"nested\":{\"a/b~c\":[\"combined\"]}}";

    /// <summary>An empty RFC 6901 pointer addresses the root JSON document itself.</summary>
    [Fact]
    public void ShouldReturnRootElementWhenPointerIsEmpty()
    {
        // Given: A parsed JSON object document and the empty RFC 6901 root pointer.
        using JsonDocument document = JsonDocument.Parse(DocumentJson);

        // When: The pointer resolver evaluates the empty pointer against the document root.
        JsonElement resolved = CapabilityJsonPointer.Resolve(document.RootElement, string.Empty);

        // Then: The returned element equals the root object without traversing any segments.
        Assert.Equal(JsonValueKind.Object, resolved.ValueKind);
        Assert.True(JsonElement.DeepEquals(document.RootElement, resolved));
        Assert.Equal("leaf", resolved.GetProperty("outer").GetProperty("inner").GetString());
    }

    /// <summary>Resolves nested objects, array indices, and RFC 6901 escape sequences in exact order.</summary>
    [Theory]
    [InlineData("/outer/inner", "leaf", Label = "nested-object-property")]
    [InlineData("/items/0/name", "first", Label = "array-first-element")]
    [InlineData("/items/1/name", "second", Label = "array-second-element")]
    [InlineData("/a~1b", "slash-key", Label = "unescapes-tilde-one-to-slash")]
    [InlineData("/m~0n", "tilde-key", Label = "unescapes-tilde-zero-to-tilde")]
    [InlineData("/~01", "tilde-one-key", Label = "does-not-double-unescape-tilde-zero-one")]
    [InlineData("/nested/a~1b~0c/0", "combined", Label = "nested-escaped-key-and-array")]
    public void ShouldResolveExpectedValueWhenPointerUsesValidSegments(string path, string expected)
    {
        // Given: A parsed JSON document containing nested objects, arrays, and escaped keys.
        using JsonDocument document = JsonDocument.Parse(DocumentJson);

        // When: The pointer resolver evaluates one valid RFC 6901 pointer.
        JsonElement resolved = CapabilityJsonPointer.Resolve(document.RootElement, path);

        // Then: The resolved string matches the literal expected document value.
        Assert.Equal(JsonValueKind.String, resolved.ValueKind);
        Assert.Equal(expected, resolved.GetString());
    }

    /// <summary>Missing keys, out-of-range or malformed array indices, and non-rooted pointers are refused.</summary>
    [Theory]
    [InlineData("/outer/absent", typeof(KeyNotFoundException), Label = "missing-object-key")]
    [InlineData("/items/2", typeof(IndexOutOfRangeException), Label = "array-index-out-of-range")]
    [InlineData("/items/first", typeof(FormatException), Label = "non-numeric-array-index")]
    [InlineData("/items/-1", typeof(FormatException), Label = "negative-array-index")]
    [InlineData("outer/inner", typeof(ArgumentException), Label = "missing-leading-slash")]
    public void ShouldRefuseWhenPointerTargetIsMissingOrMalformed(string path, Type expectedException)
    {
        // Given: A parsed JSON document and an absent or malformed RFC 6901 pointer.
        using JsonDocument document = JsonDocument.Parse(DocumentJson);
        void Resolve()
        {
            _ = CapabilityJsonPointer.Resolve(document.RootElement, path);
        }

        // When: The pointer resolver attempts to traverse the invalid pointer.
        Exception error = Assert.Throws(expectedException, Resolve);

        // Then: Resolution refuses the invalid pointer with the expected failure type.
        Assert.NotEmpty(error.Message);
    }

    /// <summary>A null pointer is refused before traversal.</summary>
    [Fact]
    public void ShouldRefuseWhenPointerIsNull()
    {
        // Given: A parsed JSON document and a null pointer argument.
        using JsonDocument document = JsonDocument.Parse(DocumentJson);
        void Resolve()
        {
            _ = CapabilityJsonPointer.Resolve(document.RootElement, null!);
        }

        // When: The pointer resolver validates the pointer argument.
        ArgumentNullException error = Assert.Throws<ArgumentNullException>(Resolve);

        // Then: The refusal names the pointer parameter.
        Assert.Equal("pointer", error.ParamName);
    }
}
