using System;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Kamerton.RunnerSupport.Session;

/// <summary>
/// Private Linux process-channel adapter; native/library stdout stays redirected for the remaining process lifetime.
/// </summary>
internal sealed partial class OrdinarySessionProcessChannels : IDisposable
{
    // Compile-target: Linux/POSIX standard descriptors and fcntl descriptor flags.
    private const int StandardInput = 0;
    private const int StandardOutput = 1;
    private const int StandardError = 2;
    private const int SetDescriptorFlags = 2;
    private const int CloseOnExec = 1;

    private OrdinarySessionProcessChannels(FileStream input, FileStream output)
    {
        Input = input;
        Output = output;
    }

    internal Stream Input { get; }
    internal Stream Output { get; }

    internal static OrdinarySessionProcessChannels Capture()
    {
        if (!OperatingSystem.IsLinux())
        {
            throw new PlatformNotSupportedException(
                "The ordinary session process-channel adapter is not implemented on this target."
            );
        }
        FileStream input = Duplicate(StandardInput, FileAccess.Read);
        try
        {
            FileStream output = Duplicate(StandardOutput, FileAccess.Write);
            try
            {
                return DuplicateTo(StandardError, StandardOutput) < 0
                    ? throw Error("redirect process stdout")
                    : new OrdinarySessionProcessChannels(input, output);
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }
        catch
        {
            input.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        try
        {
            Output.Dispose();
        }
        finally
        {
            Input.Dispose();
        }
    }

    private static FileStream Duplicate(int descriptor, FileAccess access)
    {
        int duplicated = DuplicateDescriptor(descriptor);
        if (duplicated < 0)
        {
            throw Error("duplicate protocol handle");
        }
        SafeFileHandle handle = new(duplicated, ownsHandle: true);
        try
        {
            if (SetFlags(duplicated, SetDescriptorFlags, CloseOnExec) < 0)
            {
                throw Error("set private protocol handle close-on-exec");
            }
            // A one-byte buffer disables FileStream read-ahead; one frame does not consume the next.
            return new FileStream(handle, access, bufferSize: 1, isAsync: false);
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }

    private static IOException Error(string operation)
    {
        return new IOException("Cannot " + operation + ".", new Win32Exception(Marshal.GetLastPInvokeError()));
    }

    [LibraryImport("libc", EntryPoint = "dup", SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static partial int DuplicateDescriptor(int descriptor);

    [LibraryImport("libc", EntryPoint = "dup2", SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static partial int DuplicateTo(int source, int target);

    [LibraryImport("libc", EntryPoint = "fcntl", SetLastError = true)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.SafeDirectories)]
    private static partial int SetFlags(int descriptor, int operation, int flags);
}
