use kamerton_cryptography::sha256_hex;

use super::*;

const IDENTITY: &str = "0101010101010101010101010101010101010101010101010101010101010101";

#[test]
fn should_encode_and_decode_exact_empty_root() -> Result<(), Box<dyn std::error::Error>> {
    // Given: the independent fixed initialization-event identity and no generation entries.
    let ledger = NeuronResetGenerationLedger::root(IDENTITY)?;
    // When: the closed root ledger is encoded to canonical bytes.
    let bytes = encode_neuron_reset_generation_ledger(&ledger)?;
    // Then: exact byte length/digest and decoding retain the independently specified root.
    assert_eq!(bytes.len(), 198);
    assert_eq!(
        sha256_hex(&bytes),
        "3f85cbdb387dbc3f847d1384e2332f9573a90ceda70a29d51b17581a8c47a576"
    );
    assert_eq!(decode_neuron_reset_generation_ledger(&bytes)?, ledger);
    Ok(())
}

#[test]
fn should_preserve_canonical_multi_entry_bytes() -> Result<(), Box<dyn std::error::Error>> {
    // Given: two ordered entries in different block/intermediate coordinates.
    let ledger = NeuronResetGenerationLedger::new(
        IDENTITY,
        vec![
            NeuronResetGenerationEntry::new(0, 2, 1)?,
            NeuronResetGenerationEntry::new(1, 0, 1)?,
        ],
    )?;
    // When: the complete ordered ledger is encoded.
    let bytes = encode_neuron_reset_generation_ledger(&ledger)?;
    // Then: its independent literal digest and round-trip ledger agree exactly.
    assert_eq!(
        sha256_hex(&bytes),
        "f4947a36c076d59ff42131e5a4da3eac507a290ccf8f78ffa0dc54f8ccdf12b4"
    );
    assert_eq!(decode_neuron_reset_generation_ledger(&bytes)?, ledger);
    Ok(())
}

#[test]
fn should_refuse_noncanonical_identity_order_and_wire() -> Result<(), Box<dyn std::error::Error>> {
    // Given: an invalid identity, repeated coordinate and a noncanonical trailing newline.
    // When: construction or byte decoding sees each invalid representation.
    let invalid_identity = NeuronResetGenerationLedger::root("not-a-digest");
    let repeated = NeuronResetGenerationEntry::new(0, 1, 1)?;
    let invalid_order = NeuronResetGenerationLedger::new(IDENTITY, vec![repeated, repeated]);
    let mut bytes =
        encode_neuron_reset_generation_ledger(&NeuronResetGenerationLedger::root(IDENTITY)?)?;
    bytes.push(b'\n');
    // Then: none of the three malformed representations becomes a valid ledger.
    assert_eq!(
        invalid_identity,
        Err(NeuronResetGenerationLedgerError::InvalidLedger)
    );
    assert_eq!(
        invalid_order,
        Err(NeuronResetGenerationLedgerError::InvalidLedger)
    );
    assert_eq!(
        decode_neuron_reset_generation_ledger(&bytes),
        Err(NeuronResetGenerationLedgerError::InvalidLedger)
    );
    Ok(())
}
