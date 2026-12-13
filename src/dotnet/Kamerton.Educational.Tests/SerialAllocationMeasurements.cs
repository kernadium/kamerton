using Xunit;

namespace Kamerton.Educational.Tests;

/// <summary>Keep allocation measurements isolated even in unfiltered coverage runs.</summary>
[CollectionDefinition(nameof(SerialAllocationMeasurements), DisableParallelization = true)]
public sealed class SerialAllocationMeasurements;
