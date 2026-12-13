using Kamerton

# This file defines the Reactant launcher but does not load its device runtime.
include("reactant.jl")

function cpu_blas_executor()
    Base.include(@__MODULE__, joinpath(@__DIR__, "cpu_blas_import.jl"))
    Base.get_extension(Kamerton, :KamertonEnzymeExt) === nothing &&
        error("the CPU training extension did not load")
    Kamerton._cpu_blas_use_available_cpus!()
    return Kamerton._RunnerForwardExecutor()
end

function julia_session_main(arguments)
    Kamerton._runner_session_arguments(arguments)
    return Kamerton._runner_session_process() do input, output
        frame = Kamerton._runner_session_read_frame(input)
        opened = Kamerton._runner_session_open(frame)
        request = opened.request
        backend = request.requested_execution.backend_id
        if backend == "cpu_blas"
            executor = cpu_blas_executor()
            return Base.invokelatest(
                Kamerton._runner_session_main,
                arguments;
                executor,
                input,
                output,
                opening_bytes = frame,
            )
        end
        return reactant_relay_open_session(arguments, request, frame, input, output)
    end
end

"""Choose one route from the request and keep its runtime for the entire operation."""
function julia_ordinary_main(arguments)
    try
        "--session" in arguments && return julia_session_main(arguments)
        request, path, report = Kamerton._runner_ordinary_invocation(arguments)
        if request.requested_execution.backend_id == "cpu_blas"
            executor = cpu_blas_executor()
            return Base.invokelatest(
                Kamerton._runner_dispatch_invocation,
                request,
                path,
                report;
                executor,
            )
        end
        return reactant_run_child(
            arguments,
            request,
            path,
            report,
            reactant_request_backend,
        )
    catch error
        return Kamerton._runner_entry_error(error, "julia")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(julia_ordinary_main(ARGS))
end
