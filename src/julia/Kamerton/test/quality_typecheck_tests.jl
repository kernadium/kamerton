# Run by the CPU BLAS typecheck gate, which loads JET from the pinned quality
# depot. Negative control for the typed port fallbacks: a fallback resolves only its own
# interface, so JET still reports a call that hands a port operation the wrong request type.
using Test

@testset "Should still report a wrong request type when a port operation has its typed fallback" begin
    # Given: the native training products port operation called through an unknown executor,
    # as report_package analyzes core code, once with NamedTuple sources and once with an Int.
    function own_request(
        executor::Kamerton.AbstractRunnerExecutor,
        request::Kamerton.RunnerRequest,
        configuration::Kamerton.ConfigurationRecord,
        sources::NamedTuple,
    )
        return Kamerton._runner_native_training_products(
            executor,
            request,
            configuration,
            sources,
        )
    end
    function wrong_request(
        executor::Kamerton.AbstractRunnerExecutor,
        request::Kamerton.RunnerRequest,
        configuration::Kamerton.ConfigurationRecord,
        sources::Int,
    )
        return Kamerton._runner_native_training_products(
            executor,
            request,
            configuration,
            sources,
        )
    end
    configuration = (; ignore_missing_comparison = true, ignore_throws = true)
    # When: JET analyzes both calls with report_package's error configuration.
    accepted = JET.get_reports(
        JET.report_call(
            own_request,
            (
                Kamerton.AbstractRunnerExecutor,
                Kamerton.RunnerRequest,
                Kamerton.ConfigurationRecord,
                NamedTuple,
            );
            configuration...,
        ),
    )
    refused = JET.get_reports(
        JET.report_call(
            wrong_request,
            (
                Kamerton.AbstractRunnerExecutor,
                Kamerton.RunnerRequest,
                Kamerton.ConfigurationRecord,
                Int,
            );
            configuration...,
        ),
    )
    # Then: the fallback resolves only its own request type; the wrong one stays reported.
    @test isempty(accepted)
    @test length(refused) == 1
    @test only(refused) isa JET.MethodErrorReport
end
