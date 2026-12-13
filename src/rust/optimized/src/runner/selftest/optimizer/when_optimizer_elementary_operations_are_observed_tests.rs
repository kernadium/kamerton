//! Finite own-route binary32 observations; never a fitted or admitted elementary envelope.

use super::elementary_reference_store::{ElementaryQuestion, ElementaryReferenceStore};
use super::when_retained_optimizer_is_qualified_tests::{interpreter, references, selected};
use super::*;
use kamerton_contracts::v1::canonicalize_protocol_json;
use kamerton_cryptography::sha256_hex;
use kamerton_host_optimizer::elementary_observation::{OptimizerElementaryObservation, capture};
use kamerton_host_runner::selftest::fixtures::array;
use std::{collections::BTreeMap, error::Error, fs::OpenOptions, io::Write};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const OPERATIONS: [&str; 4] = [
    "corrected_first.divide",
    "corrected_second.divide",
    "root_second.sqrt",
    "adaptive_direction.divide",
];

fn rows(observations: Vec<OptimizerElementaryObservation>) -> Vec<ProtocolJsonValue> {
    let mut occurrences = BTreeMap::new();
    for observation in observations {
        for (operation, bits) in observation.operation_bits.into_iter().enumerate() {
            *occurrences
                .entry((observation.parameter_name.clone(), operation, bits))
                .or_insert(0_u64) += 1;
        }
    }
    occurrences
        .into_iter()
        .map(|((parameter, operation, bits), count)| {
            let operands = if operation == 2 {
                &bits[..1]
            } else {
                &bits[..2]
            };
            ProtocolJsonValue::Array(
                vec![
                    ProtocolJsonValue::String(parameter.into()),
                    ProtocolJsonValue::String(OPERATIONS[operation].into()),
                    ProtocolJsonValue::Array(
                        operands
                            .iter()
                            .map(|bits| ProtocolJsonValue::String(format!("{bits:08x}").into()))
                            .collect(),
                    ),
                    ProtocolJsonValue::String(format!("{:08x}", bits[2]).into()),
                    ProtocolJsonValue::Number(count.to_string().into()),
                ]
                .into(),
            )
        })
        .collect()
}

fn retain(name: &str, bytes: &[u8]) -> Result<()> {
    let directory =
        qualification_setup::retention_directory("KAMERTON_RUST_OPTIMIZED_ELEMENTARY_CAPTURE_DIR")?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join(name))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn require_unchanged_members(
    mode: &str,
    variant: usize,
    phase: u64,
    members: &[Vec<u8>; 4],
) -> Result<()> {
    let root = qualification_setup::retained_optimizer_root()?;
    let directory = root.join(format!("{mode}-variant{variant}-apply{phase:02}-run1"));
    for (name, actual) in ["parameters", "descriptor", "state", "ledger"]
        .iter()
        .zip(members)
    {
        assert_eq!(*actual, std::fs::read(directory.join(name))?);
    }
    Ok(())
}

/// One apply's retained observation, waiting for the strict witness's verdict.
struct ObservedApply<'route> {
    reference: ProtocolJsonValue,
    mode: &'route str,
    variant: usize,
    phase: u64,
    domain: &'static str,
    name: String,
    payload: Vec<u8>,
    operation_count: usize,
}

/// Captures and retains every route, variant and apply's observation, in declaration order.
fn observe_every_apply<'route>(
    routes: &'route [ExecutionConfiguration],
    inventory: &FixtureInventory,
) -> Result<Vec<ObservedApply<'route>>> {
    let mut applies = Vec::new();
    for execution in routes {
        let mode = execution.compute_dtype();
        let declaration = selected(inventory, execution)?;
        for (variant, reference) in references(inventory, &declaration)?.iter().enumerate() {
            let manifest = json(inventory.reference_bytes(reference)?)?;
            let configuration =
                super::super::sources::configuration(inventory, &manifest, execution)?;
            for phase in 1..=4 {
                let (members, observations) =
                    capture(|| apply(inventory, &manifest, &configuration, phase))?;
                let members = members?;
                assert!(!observations.is_empty());
                let operation_count = observations.len() * OPERATIONS.len();
                require_unchanged_members(mode, variant, phase, &members)?;
                let payload = canonicalize_protocol_json(&ProtocolJsonValue::Array(
                    rows(observations).into(),
                ))?;
                let domain = if phase == 4 { "holdout" } else { "development" };
                let name = format!("{mode}-variant{variant}-apply{phase:02}-{domain}.json");
                retain(&name, &payload)?;
                applies.push(ObservedApply {
                    reference: reference.clone(),
                    mode,
                    variant,
                    phase,
                    domain,
                    name,
                    payload,
                    operation_count,
                });
            }
        }
    }
    Ok(applies)
}

#[test]
fn should_match_actual_optimizer_operations_on_the_declared_development_and_holdout_cases()
-> Result<()> {
    interpreter()?;
    qualification_setup::retained_optimizer_root()?;
    qualification_setup::fresh_retention("KAMERTON_RUST_OPTIMIZED_ELEMENTARY_CAPTURE_DIR")?;
    let store = ElementaryReferenceStore::for_this_run()?;
    // Given: authenticated independent AdamW32/Hybrid starts in both exact rust_optimized modes.
    // Domain fixed before observation: applies1–3 development; apply4 held out, not full-domain proof.
    let routes = crate::engine::offered_executions()?.map(|route| route.to_protocol_execution());
    let inventory = FixtureInventory::load("rust_optimized", &routes)?;
    // When: the actual rust_optimized private apply exposes already-evaluated binary32 bits.
    let applies = observe_every_apply(&routes, &inventory)?;
    // The strict witness judges each exact observation once per run, all applies side by side;
    // another build of the same run reads that verdict only for byte-identical observations.
    let questions: Vec<_> = applies
        .iter()
        .map(|observed| ElementaryQuestion {
            manifest_reference: &observed.reference,
            numeric_mode: observed.mode,
            apply_number: observed.phase,
            observations: &observed.payload,
        })
        .collect();
    let verdicts = store.verdicts(&questions, &interpreter()?);
    let mut observed = 0;
    for (apply, result) in applies.iter().zip(verdicts) {
        let result = result?;
        // Then: this finite observation agrees bit-for-bit with the independent strict witness.
        assert_eq!(
            text(field(&result, "observation_sha256")?)?,
            sha256_hex(&apply.payload)
        );
        assert_eq!(
            field(&result, "total_operations")?,
            &ProtocolJsonValue::Number(apply.operation_count.to_string().into())
        );
        assert_eq!(
            field(&result, "exact_reference_matches")?,
            field(&result, "total_operations")?
        );
        assert!(array(field(&result, "mismatches")?)?.is_empty());
        assert_eq!(
            text(field(&result, "scope")?)?,
            "finite_observation_only/not_route_admission"
        );
        let verdict = canonicalize_protocol_json(&result)?;
        retain(&format!("{}.reference.json", apply.name), &verdict)?;
        eprintln!(
            "RUST_OPTIMIZED_OWN_ELEMENTARY {} {} {} {}",
            apply.mode,
            apply.variant,
            apply.domain,
            String::from_utf8(verdict)?
        );
        observed += 1;
    }
    assert_eq!(observed, 16);
    Ok(())
}

#[test]
fn should_detect_one_corrupted_actual_elementary_result_without_changing_its_operands() -> Result<()>
{
    interpreter()?;
    // Given: one actual observed BF16 AdamW32 apply under authenticated source custody.
    let routes = crate::engine::offered_executions()?.map(|route| route.to_protocol_execution());
    let inventory = FixtureInventory::load("rust_optimized", &routes)?;
    let declaration = selected(&inventory, &routes[0])?;
    let reference = &references(&inventory, &declaration)?[0];
    let manifest = json(inventory.reference_bytes(reference)?)?;
    let configuration = super::super::sources::configuration(&inventory, &manifest, &routes[0])?;
    let (members, mut observations) = capture(|| apply(&inventory, &manifest, &configuration, 1))?;
    members?;
    // When: one retained result bit is corrupted, leaving its actual input bits untouched.
    observations
        .first_mut()
        .ok_or("actual observations absent")?
        .operation_bits[0][2] ^= 1;
    let payload = canonicalize_protocol_json(&ProtocolJsonValue::Array(rows(observations).into()))?;
    // The run's kept verdicts are consulted first, as in the positive test. Only the judge's own
    // verdict on these exact planted bytes can match, never the unchanged observation's pass.
    let result = ElementaryReferenceStore::for_this_run()?.verdict(
        &ElementaryQuestion {
            manifest_reference: reference,
            numeric_mode: "bf16",
            apply_number: 1,
            observations: &payload,
        },
        &interpreter()?,
    )?;
    // Then: the existing strict-math reference distinguishes the planted observation fault.
    assert_ne!(
        field(&result, "exact_reference_matches")?,
        field(&result, "total_operations")?
    );
    assert!(!array(field(&result, "mismatches")?)?.is_empty());
    Ok(())
}
