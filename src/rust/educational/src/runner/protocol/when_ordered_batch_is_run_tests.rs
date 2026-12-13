use rstest::rstest;

use crate::kernels::EducationalExecutionProfile;

use super::{
    super::{
        DispatchRoute, DispatchSelection, OrderedBatchError, OrderedBatchItem,
        OrderedBatchItemDisposition, OrderedBatchItemId, OrderedBatchItemOutcome,
        RequestDispatchError, dispatch as execute_dispatch, run_ordered_batch,
    },
    dispatch_test_support::valid_request,
};

fn dispatch(
    request: &kamerton_contracts::v1::EngineRequest,
) -> Result<DispatchSelection, RequestDispatchError> {
    execute_dispatch(request, |selection| selection)
}

#[rstest]
#[case::letters_digits_and_separators("Az09._:-")]
#[case::one_character("a")]
fn should_retain_exact_value_when_batch_item_id_is_canonical(#[case] value: &str) {
    // Given: one identity containing only admitted ASCII characters.

    // When: the strong batch-item identity admits the value.
    let observed = OrderedBatchItemId::new(value);

    // Then: it retains the exact value without normalization.
    assert_eq!(observed.as_ref().map(OrderedBatchItemId::as_str), Ok(value));
}

#[test]
fn should_accept_batch_item_id_when_length_is_maximum() {
    // Given: one canonical ASCII identity at the exact 128-byte boundary.
    let value = "a".repeat(128);

    // When: the strong batch-item identity admits the value.
    let observed = OrderedBatchItemId::new(value.clone());

    // Then: it owns all 128 bytes exactly.
    assert_eq!(
        observed.as_ref().map(OrderedBatchItemId::as_str),
        Ok(value.as_str())
    );
}

#[rstest]
#[case::empty("")]
#[case::space("item one")]
#[case::slash("item/one")]
#[case::non_ascii("item-é")]
fn should_refuse_batch_item_id_when_value_is_noncanonical(#[case] value: &str) {
    // Given: one empty or noncanonical batch-item identity.

    // When: the strong identity validates its closed ASCII grammar.
    let observed = OrderedBatchItemId::new(value);

    // Then: no identity value escapes admission.
    assert_eq!(observed, Err(OrderedBatchError::NoncanonicalItemId));
}

#[test]
fn should_refuse_batch_item_id_when_length_exceeds_maximum() {
    // Given: one otherwise canonical identity beyond the 128-byte boundary.
    let value = "a".repeat(129);

    // When: the strong identity validates its finite length.
    let observed = OrderedBatchItemId::new(value);

    // Then: the oversized identity is refused.
    assert_eq!(observed, Err(OrderedBatchError::NoncanonicalItemId));
}

#[test]
fn should_match_standalone_dispatch_when_one_batch_item_succeeds() -> Result<(), OrderedBatchError>
{
    // Given: equivalent ordinary forward requests for standalone and batch dispatch.
    let request = valid_request("forward", EducationalExecutionProfile::Binary32Diagnostic);
    let expected = dispatch(&request);
    let items = vec![item("forward", request)?];

    // When: the resident batch runs its sole item through the hardwired dispatcher.
    let observed = run_ordered_batch(&items)?;

    // Then: identity, disposition, and typed result exactly match standalone dispatch.
    assert_eq!(observed.items()[0].item_id().as_str(), "forward");
    assert_eq!(
        observed.items()[0].disposition(),
        OrderedBatchItemDisposition::ExecutedSuccess
    );
    assert_eq!(
        observed.items()[0].outcome().dispatch_result(),
        Some(expected)
    );
    Ok(())
}

#[test]
fn should_preserve_item_order_when_all_dispatches_succeed() -> Result<(), OrderedBatchError> {
    // Given: three admitted ordinary requests with distinct routes and stable identities.
    let items = vec![
        item(
            "first",
            valid_request("forward", EducationalExecutionProfile::Binary32Diagnostic),
        )?,
        item(
            "second",
            valid_request("backward", EducationalExecutionProfile::BFloat16Conformance),
        )?,
        item(
            "third",
            valid_request("inspect", EducationalExecutionProfile::Binary32Diagnostic),
        )?,
    ];

    // When: ordered batch dispatch runs every admitted item.
    let observed = run_ordered_batch(&items)?;

    // Then: every row retains its input position and exact selected route.
    assert_eq!(item_ids(&observed), ["first", "second", "third"]);
    assert_eq!(
        routes(&observed),
        [
            Some(DispatchRoute::Forward),
            Some(DispatchRoute::Backward),
            Some(DispatchRoute::Inspect),
        ]
    );
    Ok(())
}

#[test]
fn should_mark_later_items_not_run_when_dispatch_is_refused() -> Result<(), OrderedBatchError> {
    // Given: one valid request, one unsupported ordinary verb, and one later valid request.
    let failing_request = valid_request("batch", EducationalExecutionProfile::Binary32Diagnostic);
    let expected_failure = dispatch(&failing_request);
    let items = vec![
        item(
            "first",
            valid_request("forward", EducationalExecutionProfile::Binary32Diagnostic),
        )?,
        item("failing", failing_request)?,
        item(
            "later",
            valid_request("inspect", EducationalExecutionProfile::Binary32Diagnostic),
        )?,
    ];

    // When: ordered execution reaches the first typed dispatch refusal.
    let observed = run_ordered_batch(&items)?;

    // Then: the refusal is exact and every later identity is retained without dispatch.
    assert_eq!(item_ids(&observed), ["first", "failing", "later"]);
    assert_eq!(
        observed.items()[1].outcome().dispatch_result(),
        Some(expected_failure)
    );
    assert_eq!(
        observed.items()[1].disposition(),
        OrderedBatchItemDisposition::ExecutedFailure
    );
    assert_eq!(
        observed.items()[2].outcome(),
        OrderedBatchItemOutcome::NotRunAfterFailure
    );
    assert_eq!(observed.items()[2].outcome().dispatch_result(), None);
    Ok(())
}

#[test]
fn should_refuse_entire_batch_when_item_ids_are_duplicated() -> Result<(), OrderedBatchError> {
    // Given: two valid ordinary requests that claim the same stable item identity.
    let items = vec![
        item(
            "duplicate",
            valid_request("forward", EducationalExecutionProfile::Binary32Diagnostic),
        )?,
        item(
            "duplicate",
            valid_request("batch", EducationalExecutionProfile::Binary32Diagnostic),
        )?,
    ];

    // When: batch-level admission validates every identity before ordinary dispatch.
    let observed = run_ordered_batch(&items);

    // Then: the whole batch is refused instead of exposing a partial first result.
    assert_eq!(observed, Err(OrderedBatchError::DuplicateItemId));
    Ok(())
}

#[test]
fn should_refuse_batch_when_it_is_empty() {
    // Given: an empty ordinary-request list.
    let items = Vec::new();

    // When: the batch operation enforces its finite nonvacuous denominator.
    let observed = run_ordered_batch(&items);

    // Then: vacuous success is impossible.
    assert_eq!(observed, Err(OrderedBatchError::EmptyBatch));
}

#[test]
fn should_refuse_batch_when_item_limit_is_exceeded() -> Result<(), OrderedBatchError> {
    // Given: 1,025 valid uniquely identified ordinary requests.
    let items = (0..1025)
        .map(|index| {
            item(
                &format!("item-{index}"),
                valid_request("forward", EducationalExecutionProfile::Binary32Diagnostic),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    // When: batch-level admission checks the implementation's finite resource bound.
    let observed = run_ordered_batch(&items);

    // Then: no item is dispatched from the oversized batch.
    assert_eq!(observed, Err(OrderedBatchError::ItemLimitExceeded));
    Ok(())
}

fn item(
    item_id: &str,
    request: kamerton_contracts::v1::EngineRequest,
) -> Result<OrderedBatchItem, OrderedBatchError> {
    OrderedBatchItemId::new(item_id).map(|identity| OrderedBatchItem::new(identity, request))
}

fn item_ids(result: &super::super::OrderedBatchResult) -> Vec<&str> {
    result
        .items()
        .iter()
        .map(|item| item.item_id().as_str())
        .collect()
}

fn routes(result: &super::super::OrderedBatchResult) -> Vec<Option<DispatchRoute>> {
    result
        .items()
        .iter()
        .map(|item| {
            item.outcome()
                .dispatch_result()
                .and_then(Result::ok)
                .map(|selection| selection.route())
        })
        .collect()
}
