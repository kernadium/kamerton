//! Test-only byte boundary to the unchanged canonical codec, never an engine numerical dependency.

use super::canonical_comparison::transport::canonical_reference_command;
use kamerton_dtypes::{BLOCKWISE_Q8_BLOCK_SIZE, BlockwiseQ8MomentKind};
use std::io::Write;
use std::process::Stdio;

const ENCODE: &str = r#"
import sys
import numpy as np
from kamerton_canonical.optimizer.state_persistence.codec import encode_first_moment, encode_second_moment
values = np.frombuffer(sys.stdin.buffer.read(), dtype='<f4').copy()
encode = encode_first_moment if sys.argv[1] == 'first' else encode_second_moment
result = encode(values)
sys.stdout.buffer.write(result.moment_code.tobytes())
sys.stdout.buffer.write(result.moment_scale.astype('<f4').tobytes())
"#;

pub(crate) fn encode(
    kind: BlockwiseQ8MomentKind,
    values: &[f32],
) -> Result<(Vec<u8>, Vec<f32>), Box<dyn std::error::Error>> {
    if values.is_empty() {
        return Err("canonical q8 expectation must be nonempty".into());
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let python = root.join(".venv/bin/python");
    if !python.is_file() {
        return Err(
            "locked repository .venv/bin/python is absent; run the existing bootstrap".into(),
        );
    }
    if let Some(supplied) = std::env::var_os("KAMERTON_CANONICAL_PYTHON")
        && std::path::PathBuf::from(supplied).canonicalize()? != python.canonicalize()?
    {
        return Err(
            "KAMERTON_CANONICAL_PYTHON differs from the locked repository interpreter".into(),
        );
    }
    let source =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../canonical-reference/src");
    let mut child = canonical_reference_command(&python, &source)
        .arg("-c")
        .arg(ENCODE)
        .arg(match kind {
            BlockwiseQ8MomentKind::First => "first",
            BlockwiseQ8MomentKind::Second => "second",
        })
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().ok_or("canonical stdin is absent")?;
    for value in values {
        input.write_all(&value.to_bits().to_le_bytes())?;
    }
    drop(input);
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(format!(
            "canonical codec refused: {}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let scale_count = values.len().div_ceil(BLOCKWISE_Q8_BLOCK_SIZE);
    if output.stdout.len() != values.len() + scale_count * size_of::<f32>() {
        return Err("canonical codec returned an incomplete extent".into());
    }
    let (codes, scales) = output.stdout.split_at(values.len());
    Ok((
        codes.to_vec(),
        scales
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_bits(u32::from_le_bytes(*word)))
            .collect(),
    ))
}

#[rstest::rstest]
#[case::first(BlockwiseQ8MomentKind::First)]
#[case::second(BlockwiseQ8MomentKind::Second)]
fn should_observe_retained_signed_codec_vectors_across_canonical_process_boundary(
    #[case] kind: BlockwiseQ8MomentKind,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: the retained signed q8 codebook discriminator values.
    let values = [
        -1.0, -0.5, -0.1, -0.01, -0.0001, -0.0, 0.0, 0.0001, 0.01, 0.1, 0.5, 1.0,
    ];
    // When: request their encoding across the independent canonical process boundary.
    let (codes, scales) = encode(BlockwiseQ8MomentKind::First, &values)?;
    // Then: the retained exact codes/scales agree, with zero and empty-input controls intact.
    assert_eq!(
        codes,
        [0, 35, 64, 96, 120, 127, 127, 134, 158, 190, 219, 255]
    );
    assert_eq!(
        scales
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [1.0_f32.to_bits()]
    );
    let (codes, scales) = encode(kind, &[-0.0, 0.0])?;
    assert_eq!(codes, [kind.zero_code(); 2]);
    assert_eq!(scales[0].to_bits(), 0);
    assert!(encode(BlockwiseQ8MomentKind::First, &[]).is_err());
    Ok(())
}
