fn classify(value: i32) -> &'static str {
    if value > 0 {
        "positive"
    } else {
        "nonpositive"
    }
}

#[test]
fn should_classify_positive_value_when_value_is_greater_than_zero() {
    // Given:
    let value = 7;

    // When:
    let classification = classify(value);

    // Then:
    assert_eq!(classification, "positive");
}
