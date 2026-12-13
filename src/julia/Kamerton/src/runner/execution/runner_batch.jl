struct OrderedBatchItem
    item_id::String
    dispatch_request::RunnerDispatchRequest

    function OrderedBatchItem(item_id, dispatch_request::RunnerDispatchRequest)
        identity = _runner_identifier(
            item_id,
            "ordered-batch item_id";
            pattern = r"^[A-Za-z0-9._:-]{1,128}\z",
            maximum = 128,
        )
        artifact_exists(
            dispatch_request.writer,
            dispatch_request.publication_plan.report_destination,
        ) && throw(
            RunnerError(
                :batch_admission_failed,
                "ordered-batch report destination is already published",
            ),
        )
        return new(identity, dispatch_request)
    end
end

struct OrderedBatchRequest
    contract_id::String
    items::Tuple

    function OrderedBatchRequest(items)
        captured = Tuple(items)
        1 <= length(captured) <= _RUNNER_MAXIMUM_BATCH_ITEM_COUNT || throw(
            RunnerError(
                :batch_admission_failed,
                "ordered batch must contain between 1 and 1024 items",
            ),
        )
        all(item -> item isa OrderedBatchItem, captured) || throw(
            RunnerError(:batch_admission_failed, "ordered batch contains an invalid item"),
        )
        identities = map(item -> item.item_id, captured)
        length(Set(identities)) == length(identities) || throw(
            RunnerError(
                :batch_admission_failed,
                "ordered-batch item identities must be unique",
            ),
        )
        return new(_RUNNER_ORDERED_BATCH_CONTRACT_ID, captured)
    end
end

struct OrderedBatchItemResult
    item_id::String
    disposition::Symbol
    single_request_result::Union{Nothing,RunnerSingleRequestResult}

    function OrderedBatchItemResult(item_id::String, disposition::Symbol, result)
        disposition in (
            :executed_success,
            :executed_failure,
            :not_run_after_failure,
            :cancelled_before_execution,
        ) || throw(RunnerError(:invalid_result, "batch disposition is unknown"))
        executed = disposition in (:executed_success, :executed_failure)
        executed == (result isa RunnerSingleRequestResult) || throw(
            RunnerError(
                :invalid_result,
                "batch disposition disagrees with single-request result presence",
            ),
        )
        if disposition == :executed_success
            result.exit_code == 0 || throw(
                RunnerError(:invalid_result, "executed_success carries a failing result"),
            )
        elseif disposition == :executed_failure
            result.exit_code != 0 || throw(
                RunnerError(
                    :invalid_result,
                    "executed_failure carries a successful result",
                ),
            )
        end
        return new(item_id, disposition, result)
    end
end

struct OrderedBatchResult
    items::Tuple

    function OrderedBatchResult(items)
        captured = Tuple(items)
        all(item -> item isa OrderedBatchItemResult, captured) ||
            throw(RunnerError(:invalid_result, "batch result contains an invalid item"))
        return new(captured)
    end
end

mutable struct OrderedBatchCancellationSource
    _requested::Threads.Atomic{Bool}
end

OrderedBatchCancellationSource() =
    OrderedBatchCancellationSource(Threads.Atomic{Bool}(false))

struct OrderedBatchCancellationReceipt
    was_already_requested::Bool
    is_cancellation_requested::Bool
end

"""Request cooperative cancellation observed only between ordered-batch items."""
function cancel(source::OrderedBatchCancellationSource)
    already_requested = Threads.atomic_xchg!(source._requested, true)
    return OrderedBatchCancellationReceipt(already_requested, source._requested[])
end

function _fill_batch_tail!(results, items::Tuple, start::Int, disposition::Symbol)
    for index = start:length(items)
        results[index] = OrderedBatchItemResult(items[index].item_id, disposition, nothing)
    end
    return nothing
end

"""Run a finite resident batch in strict order and stop at its first failure."""
function run_ordered_batch(
    batch::OrderedBatchRequest,
    cancellation::OrderedBatchCancellationSource,
)
    results = Vector{OrderedBatchItemResult}(undef, length(batch.items))
    for index in eachindex(batch.items)
        if cancellation._requested[]
            _fill_batch_tail!(results, batch.items, index, :cancelled_before_execution)
            break
        end
        item = batch.items[index]
        single = dispatch(item.dispatch_request)
        succeeded = single.exit_code == 0
        results[index] = OrderedBatchItemResult(
            item.item_id,
            succeeded ? :executed_success : :executed_failure,
            single,
        )
        if !succeeded
            _fill_batch_tail!(results, batch.items, index + 1, :not_run_after_failure)
            break
        end
    end
    return OrderedBatchResult(results)
end
