using Xunit.Runner.InProc.SystemConsole;

namespace Kamerton.TestSupport.Coverage;

internal static class TestProgram
{
    public static int Main(string[] arguments)
    {
        if (arguments.Length == 0 || arguments[0] != "--kamerton-coverage")
        {
            return ConsoleRunner.Run(arguments).GetAwaiter().GetResult();
        }

        // Run the same tests without arming Run's forced-exit timer after they finish.
        // The coverage command waits for the CLR to finish writing all module hits.
        using ConsoleRunner runner = new(arguments[1..]);
        return runner.EntryPoint().GetAwaiter().GetResult();
    }
}
