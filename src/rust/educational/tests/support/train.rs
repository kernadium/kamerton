//! Ordinary train fixtures reuse executable initialization and canonical source TensorPacks.

use crate::fixture::{Fixture, binary32_pack, pack};
use kamerton_contracts::v1::ElementDataType;
use std::{error::Error, fs, process::Output};

pub(crate) fn new(
    bf16: bool,
    hybrid: bool,
    ce: bool,
    count: usize,
) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture = crate::training_fixture::new(bf16, hybrid, ce)?;
    let input = fixture.inputs.remove("input").ok_or("input")?;
    let target = fixture.inputs.remove("target").ok_or("target")?;
    for ordinal in 0..count {
        let (input, target) = if ordinal == 0 {
            (input.clone(), target.clone())
        } else {
            pair(ordinal, ce)?
        };
        fixture
            .inputs
            .insert(format!("step_{ordinal:08}_input"), input);
        fixture
            .inputs
            .insert(format!("step_{ordinal:08}_target"), target);
    }
    fixture.outputs.retain(|role| role.starts_with("next_"));
    Ok(fixture)
}

fn pair(ordinal: usize, ce: bool) -> Result<(Vec<u8>, Vec<u8>), Box<dyn Error>> {
    let input = binary32_pack("input", &[2, 2], &[ordinal as f32 + 0.25, -0.5, 0.75, 1.5])?;
    let target = if ce {
        let index = (ordinal % 2) as u32;
        pack(
            "target",
            ElementDataType::Unsigned32,
            &[2],
            [index, 1 - index]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )?
    } else {
        binary32_pack("target", &[2, 2], &[-0.25, 0.5, ordinal as f32, 0.25])?
    };
    Ok((input, target))
}

pub(crate) fn freeze_all(fixture: &mut Fixture) {
    // Derived: the shared fixture has 2*2 + 2*(2+3) + 2 = 16 complete cohorts.
    let ordinals = (0..16)
        .map(|value| format!("\"{value}\""))
        .collect::<Vec<_>>()
        .join(",");
    fixture.inputs.insert(
        "freeze_selection".into(),
        format!("{{\"frozen_cohort_ordinals\":[{ordinals}]}}").into_bytes(),
    );
}

pub(crate) fn write(fixture: &Fixture, reverse: bool) -> Result<(), Box<dyn Error>> {
    fixture.write()?;
    fs::write(
        fixture.root.join("request.json"),
        fixture
            .request_in_order(reverse)
            .replace("\"verb\":\"forward\"", "\"verb\":\"train\""),
    )?;
    Ok(())
}

pub(crate) fn run(fixture: &Fixture, reverse: bool) -> Result<Output, Box<dyn Error>> {
    write(fixture, reverse)?;
    crate::training_fixture::run_written_verb(fixture, "train", false)
}
