//! Pure projection controls; no execution support is fabricated by this helper.

use super::*;
use crate::operation_error::OperationFailureClass;

#[rstest::rstest]
#[case::valid(b"{}", true)]
#[case::array(b"[]", false)]
#[case::duplicate(br#"{"resident_forward_sequence":[]}"#, false)]
#[case::invalid_json(b"x", false)]
fn should_attach_only_to_an_unclaimed_object_when_optional_evidence_is_projected(
    #[case] evidence: &[u8],
    #[case] valid: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: an exact explicit empty denominator and one candidate engine-produced evidence object.
    let observed = TrainingStateResidencyInventory::new(&[], vec![])?;
    // When: the shared helper attaches metadata without altering engine-owned observations.
    let result = attach(evidence, &observed);
    // Then: malformed internal evidence cannot be mistaken for caller I/O or silently replaced.
    if valid {
        assert_eq!(result?, br#"{"resident_forward_sequence":[]}"#);
    } else {
        assert!(matches!(
            result,
            Err(OperationFailure {
                class: OperationFailureClass::Failed,
                ..
            })
        ));
    }
    Ok(())
}
