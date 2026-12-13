//! Adjacent malformed-container and well-formed-authority refusal controls.

use super::{Json, consume, member, snapshot, string};
use std::error::Error;

#[rstest::rstest]
#[case::record_extent("record_extent")]
#[case::records_digest("records_digest")]
#[case::extra_header("extra_header")]
#[case::bad_digest("bad_digest")]
#[case::producer_shape("producer_shape")]
#[case::configuration("configuration")]
#[case::tuple("tuple")]
#[case::producer_family("producer_family")]
#[case::producer_roots("producer_roots")]
#[case::execution("execution")]
#[case::extra_snapshot("extra_snapshot")]
fn should_rederive_every_record_and_keep_format_failures_distinct_from_identity_conflicts(
    #[case] case: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a lawful report with authenticated snapshot bytes.
    // When: mutate one snapshot claim and consume its authenticated report.
    let observed = consume("backward", 0.5, |report, _| mutate(report, case))?;
    let expected = if [
        "record_extent",
        "records_digest",
        "extra_header",
        "bad_digest",
        "producer_shape",
    ]
    .contains(&case)
    {
        4
    } else {
        2
    };
    // Then: malformed representation/payload claims are 4; value contradictions are 2.
    assert_eq!(
        observed.err().map(|error| error.0),
        Some(expected),
        "{case}"
    );
    Ok(())
}

fn mutate(report: &mut Json, case: &str) -> Result<(), Box<dyn Error>> {
    match case {
        "record_extent" => {
            let Json::Array(records) = member(
                member(snapshot(report)?, "payload_inventory_identity")?,
                "records",
            )?
            else {
                return Err("records absent".into());
            };
            *member(&mut records[0], "payload_byte_count")? = string("999");
        }
        "records_digest" => {
            *member(
                member(snapshot(report)?, "payload_inventory_identity")?,
                "records_sha256",
            )? = string("f".repeat(64))
        }
        "extra_header" => {
            let Json::Object(fields) = snapshot(report)? else {
                return Err("snapshot absent".into());
            };
            let mut changed = fields.to_vec();
            changed.push(("extra".into(), Json::Null));
            *fields = changed.into();
        }
        "bad_digest" => *member(snapshot(report)?, "parameter_fingerprint_sha256")? = string("bad"),
        "producer_shape" => *member(snapshot(report)?, "producer_identity")? = Json::Null,
        _ => mutate_identity(report, case)?,
    }
    Ok(())
}

fn mutate_identity(report: &mut Json, case: &str) -> Result<(), Box<dyn Error>> {
    match case {
        "configuration" => {
            *member(snapshot(report)?, "configuration_sha256")? = string("f".repeat(64))
        }
        "tuple" => {
            *member(
                member(snapshot(report)?, "snapshot_identity")?,
                "producer_verb",
            )? = string("forward")
        }
        "producer_family" => {
            *member(
                member(
                    member(snapshot(report)?, "producer_identity")?,
                    "implementation",
                )?,
                "family_id",
            )? = string("rust_cubecl")
        }
        "producer_roots" => {
            *member(
                member(member(snapshot(report)?, "producer_identity")?, "source")?,
                "roots",
            )? = Json::Array(vec![string("src/rust/Cargo.lock")].into())
        }
        "execution" => {
            *member(member(report, "resolved_execution")?, "device_id")? = string("hip_device_1")
        }
        "extra_snapshot" => {
            let Json::Array(records) = member(member(report, "provenance")?, "snapshots")? else {
                return Err("snapshots absent".into());
            };
            *records = vec![records[0].clone(), records[0].clone()].into();
        }
        _ => return Err("unknown fixture case".into()),
    }
    Ok(())
}

#[rstest::rstest]
#[case::parameters("parameters")]
#[case::input("input")]
#[case::target("target")]
fn should_refuse_foreign_consumed_sources_and_missing_train_update_evidence(
    #[case] role: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: each original content role has an independently authenticated identity.
    // When: replace only that consumed identity and join the producer report.
    let result = consume("backward", 0.5, |report, _| {
        let Json::Array(inputs) = member(report, "inputs")? else {
            return Err("inputs absent".into());
        };
        let input = inputs
            .iter_mut()
            .find(|input| {
                kamerton_contracts::v1::snapshot_json::field(input, "name") == Some(string(role))
            })
            .ok_or("input absent")?;
        *member(input, "sha256")? = string("f".repeat(64));
        Ok(())
    })?;
    // Then: the foreign identity refuses as an authority mismatch.
    assert_eq!(result.err().map(|error| error.0), Some(2), "{role}");
    let result = consume("train-step", 0.5, |report, _| {
        *member(member(report, "provenance")?, "update_evidence")? = Json::Null;
        Ok(())
    })?;
    assert_eq!(result.err().map(|error| error.0), Some(4));
    Ok(())
}

#[test]
fn should_refuse_fully_authenticated_malformed_gradient_container_as_four()
-> Result<(), Box<dyn Error>> {
    // Given: producer and consumer both bind the same malformed payload, not an outer hash failure.
    // When: authenticate the malformed replacement and invoke the payload decoder.
    let result = consume("backward", 0.5, |report, bytes| {
        *bytes = b"broken-container".to_vec();
        let replacement = super::super::reference("gradient_snapshot", bytes);
        let Json::Array(outputs) = member(report, "outputs")? else {
            return Err("outputs absent".into());
        };
        *member(&mut outputs[0], "sha256")? = string(replacement.sha256());
        *member(&mut outputs[0], "byte_count")? = string(replacement.byte_count());
        *member(
            member(snapshot(report)?, "payload_inventory_identity")?,
            "artifact",
        )? = kamerton_contracts::v1::snapshot_json::content(&replacement);
        Ok(())
    })?;
    // Then: the payload decoder reports format failure, not native execution failure.
    assert_eq!(result.err().map(|error| error.0), Some(4));
    Ok(())
}
