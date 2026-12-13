//! Backend-free ordinary train role grammar and contiguous pair representation.

use super::{ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID};
use std::collections::HashSet;

/// Protocol-owned JSON work-control role for cyclic ordinary session training.
pub const TRAIN_SEQUENCE_CONTROL_ROLE: &str = "train_sequence_control";
/// Closed schema identifier carried inside `train_sequence_control`.
pub const TRAIN_SEQUENCE_CONTROL_SCHEMA: &str = "kamerton.train-sequence-control/v1";
/// Conservative cyclic pair ceiling: (4096 retained files - 6 shared inputs) / 2.
pub const MAXIMUM_CYCLIC_TRAIN_PAIRS: usize = (4096 - 6) / 2;
/// Positive-prefix session allowance ceiling (`2^31 - 1`), never an allocation or loop size.
pub const MAXIMUM_SESSION_WORK: usize = 2_147_483_647;

const TENSORPACK_CONTRACT_ID: &str = "kamerton:tensorpack:1.0";
const TENSORPACK_MEDIA_TYPE: &str = "application/vnd.kamerton.tensorpack.v1";

/// Validates the closed contract and media type of `train_sequence_control`.
///
/// # Errors
/// Refuses any contract or media type other than engine-protocol JSON.
pub fn require_train_sequence_control_format(
    artifact: &ArtifactReference,
) -> Result<(), &'static str> {
    if artifact.contract_id() != ENGINE_PROTOCOL_CONTRACT_ID
        || artifact.media_type() != "application/json"
    {
        return Err("train sequence control contract/media differs");
    }
    Ok(())
}

/// Decodes bounded, TensorPack-typed, distinct `(input, target)` pairs for cyclic training.
///
/// # Errors
/// Refuses invalid/gapped/incomplete pairs, `K > 2045`, non-TensorPack step entries, or any
/// repeated `(input, target)` pair identity.
pub fn decode_cyclic_train_input_pairs(
    inputs: &[ArtifactReference],
) -> Result<Vec<TrainInputPair<'_>>, &'static str> {
    let pairs = decode_train_input_pairs(inputs)?;
    if pairs.len() > MAXIMUM_CYCLIC_TRAIN_PAIRS {
        return Err("cyclic train pair count exceeds 2045 bound");
    }
    let mut seen = HashSet::with_capacity(pairs.len());
    for pair in &pairs {
        for artifact in [pair.input, pair.target] {
            if artifact.contract_id() != TENSORPACK_CONTRACT_ID
                || artifact.media_type() != TENSORPACK_MEDIA_TYPE
            {
                return Err("train step input must be TensorPack");
            }
        }
        let identity = (
            pair.input.byte_count(),
            pair.input.sha256(),
            pair.target.byte_count(),
            pair.target.sha256(),
        );
        if !seen.insert(identity) {
            return Err("cyclic train request repeats an (input, target) pair identity");
        }
    }
    Ok(pairs)
}

/// One complete step in numeric ordinal order. State roles and engine admission stay local.
#[derive(Clone, Debug)]
pub struct TrainInputPair<'request> {
    /// The exact eight-digit ordinal, without the role prefix or suffix.
    pub ordinal: String,
    /// Original input reference, retaining its actual step-prefixed role name.
    pub input: &'request ArtifactReference,
    /// Original target reference, retaining its actual step-prefixed role name.
    pub target: &'request ArtifactReference,
}

/// Recognizes only `step_XXXXXXXX_input` or `step_XXXXXXXX_target`, with eight ASCII digits.
#[must_use]
pub fn train_step_role(role: &str) -> Option<(&str, bool)> {
    let (ordinal, kind) = role.strip_prefix("step_")?.split_at_checked(8)?;
    if !ordinal.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    match kind {
        "_input" => Some((ordinal, true)),
        "_target" => Some((ordinal, false)),
        _ => None,
    }
}

/// Decodes nonempty ordered pairs from already parsed references without selecting other roles.
///
/// # Errors
/// Refuses malformed step-prefixed roles, gaps, duplicates, or incomplete pairs. Non-step roles
/// are left untouched for the engine's closed admission; payload representation is also local.
pub fn decode_train_input_pairs(
    inputs: &[ArtifactReference],
) -> Result<Vec<TrainInputPair<'_>>, &'static str> {
    let mut steps = Vec::new();
    for input in inputs
        .iter()
        .filter(|input| input.name().starts_with("step_"))
    {
        let (ordinal, is_input) = train_step_role(input.name()).ok_or("invalid train step role")?;
        steps.push((ordinal, is_input, input));
    }
    steps.sort_by(|left, right| (left.0, !left.1).cmp(&(right.0, !right.1)));
    if steps.is_empty() {
        return Err("train requires at least one step");
    }
    steps
        .chunks(2)
        .enumerate()
        .map(|(index, chunk)| match chunk {
            [(ordinal, true, input), (other, false, target)]
                if ordinal == other && *ordinal == format!("{index:08}") =>
            {
                Ok(TrainInputPair {
                    ordinal: (*ordinal).into(),
                    input,
                    target,
                })
            }
            _ => Err("train steps require one input and target per contiguous ordinal"),
        })
        .collect()
}

#[cfg(test)]
mod when_train_input_pairs_are_decoded_tests {
    use super::*;

    fn reference(role: &str) -> ArtifactReference {
        ArtifactReference::new(
            role.into(),
            "caller-owned".into(),
            "caller-owned".into(),
            "fixture".into(),
            "0".into(),
            "a".repeat(64).into(),
        )
    }

    #[test]
    fn should_order_complete_pairs_and_preserve_original_content_roles() -> Result<(), &'static str>
    {
        // Given: reversed wire order, two complete pairs, and an engine-owned shared role.
        let inputs = [
            "step_00000001_target",
            "parameters",
            "step_00000000_input",
            "step_00000001_input",
            "step_00000000_target",
        ]
        .map(reference);
        // When: the decoder reads and orders the complete paired references.
        let pairs = decode_train_input_pairs(&inputs)?;
        // Then: only ordering changes; references are not synthesized or relocated.
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].ordinal, "00000000");
        assert_eq!(pairs[1].ordinal, "00000001");
        assert!(std::ptr::eq(pairs[0].input, &inputs[2]));
        assert!(std::ptr::eq(pairs[1].target, &inputs[0]));
        Ok(())
    }

    #[test]
    fn should_refuse_empty_duplicate_gapped_and_malformed_pairs() {
        // Given: empty, duplicated, gapped and malformed step-role sequences.
        // When: pair and role decoders consume each independently malformed input.
        // Then: no malformed or incomplete role list becomes a partial sequence.
        for roles in [
            vec![],
            vec!["parameters"],
            vec!["step_00000000_input"],
            vec!["step_00000001_input", "step_00000001_target"],
            vec![
                "step_00000000_input",
                "step_00000000_input",
                "step_00000000_target",
            ],
            vec![
                "step_00000000_input",
                "step_00000000_target",
                "step_00000002_input",
                "step_00000002_target",
            ],
            vec!["step_0000000_input", "step_00000000_target"],
            vec!["step_00000000_input", "step_00000000_other"],
        ] {
            assert!(
                decode_train_input_pairs(&roles.into_iter().map(reference).collect::<Vec<_>>())
                    .is_err()
            );
        }
        for role in [
            "step_000000000_input",
            "step_0000000a_target",
            "step_00000000_input_more",
            "step_００００_input",
            "input",
        ] {
            assert!(train_step_role(role).is_none(), "{role}");
        }
    }
}
