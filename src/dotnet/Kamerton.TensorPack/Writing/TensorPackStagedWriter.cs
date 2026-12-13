using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.TensorPack.Reading;

namespace Kamerton.TensorPack.Writing;

/// <summary>Separates verified private staging from create-once publication.</summary>
internal static class TensorPackStagedWriter
{
    internal static TensorPackWriteResult Stage(
        ITensorPackStagedDestination destination,
        IEnumerable<ITensorPackRecordSource> records,
        TensorPackResourceBudget resourceBudget
    )
    {
        TensorPackWriterPlan prepared = TensorPackWriter.Prepare(records, resourceBudget);
        try
        {
            TensorPackWriteResult result;
            using (Stream stagingDestination = destination.OpenStagingDestination())
            {
                result = TensorPackWriter.Write(stagingDestination, prepared);
                stagingDestination.Flush();
            }

            using (Stream stagedSource = destination.OpenStagedSource())
            {
                ValidateStagedSource(stagedSource);
                TensorPackReaderOperations.Validate(
                    stagedSource,
                    result.ByteCount,
                    Convert.FromHexString(result.Sha256),
                    resourceBudget
                );
            }

            return result;
        }
        catch (Exception writeError)
        {
            AbortAfterFailure(destination, writeError);
            throw;
        }
    }

    internal static TensorPackWriteResult Publish(
        ITensorPackStagedDestination destination,
        TensorPackWriteResult result
    )
    {
        try
        {
            destination.PublishCreateOnce(result);
            return result;
        }
        catch (Exception publishError)
        {
            AbortAfterFailure(destination, publishError);
            throw;
        }
    }

    private static void ValidateStagedSource(Stream stagedSource)
    {
        ArgumentNullException.ThrowIfNull(stagedSource);
        if (!stagedSource.CanRead)
        {
            throw new TensorPackConfigurationException("TensorPack staged source must be readable.");
        }
    }

    private static void AbortAfterFailure(ITensorPackStagedDestination destination, Exception operationError)
    {
        try
        {
            destination.AbortStaging();
        }
        catch (Exception abortError)
        {
            throw new IOException(
                "TensorPack staging abort failed after a write, verification, or publication failure.",
                new AggregateException(operationError, abortError)
            );
        }
    }
}
