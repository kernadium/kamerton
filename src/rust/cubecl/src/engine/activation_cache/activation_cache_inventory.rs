//! rust_cubecl's activation-cache inventory (PROTOCOL-001 `tensor_content.activation_cache`: the
//! complete native backward inventory defined by the producer implementation).
//!
//! One record per tensor a forward authority retains for backward, in one fixed order, each in the
//! storage it was retained in: the graph's declared storage for every store, binary32 for the RMS
//! statistics, the SiLU scratch and a biased head's pre-bias projection. Where rust_cubecl retains the same
//! quantity as the canonical inventory the record takes the canonical name. Eight UTF-8 metadata
//! records bind the cache to its schema, snapshot type, protocol, configuration, numeric mode,
//! parameter generation, batch and the forward invocation identities backward consumes in reverse.

use kamerton_configuration::{ModelConfiguration, WorkloadConfiguration};

use super::CubeClGraphForwardError;

/// rust_cubecl's cache schema identity.
pub(crate) const SCHEMA: &str = "kamerton:rust_cubecl:activation-cache:1";
/// The PROTOCOL-001 snapshot type the cache is published under.
pub(crate) const SNAPSHOT_TYPE: &str = "activation_cache_v1";
/// The metadata record names, in UTF-8 order.
pub(crate) const METADATA: [&str; 8] = [
    "metadata.batch_identity",
    "metadata.cache_schema",
    "metadata.configuration_sha256",
    "metadata.invocation_identities",
    "metadata.numeric_mode",
    "metadata.parameter_generation_id",
    "metadata.protocol_contract_id",
    "metadata.snapshot_type",
];

/// Where one retained tensor lives: the graph's declared storage, or binary32 in every mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Storage {
    Graph,
    Binary32,
}

/// One expected tensor record: its name, storage and logical dimensions.
pub(crate) struct Slot {
    pub(crate) name: String,
    pub(crate) storage: Storage,
    pub(crate) dimensions: Vec<u64>,
}

/// The complete ordered tensor inventory of one forward over `model` and `workload`; `weight`
/// returns the dimensions of one canonical weight parameter.
pub(crate) fn slots(
    model: &ModelConfiguration,
    workload: WorkloadConfiguration,
    weight: impl Fn(&str) -> Option<Vec<u64>>,
) -> Result<Vec<Slot>, CubeClGraphForwardError> {
    let extent = |value: i32| {
        u64::try_from(value).map_err(|_| CubeClGraphForwardError::RetainedStateMismatch)
    };
    let (batch, width) = (extent(workload.batch_size())?, extent(model.model_width())?);
    let hidden = extent(model.intermediate_width())?;
    let compute_weight = |name: &str| {
        weight(&format!("{name}.weight"))
            .ok_or(CubeClGraphForwardError::RetainedStateMismatch)
            .map(|dimensions| {
                slot(
                    &format!("{name}.compute_weight"),
                    Storage::Graph,
                    dimensions,
                )
            })
    };
    let mut slots = vec![
        slot(
            "input_tensor",
            Storage::Graph,
            vec![batch, extent(model.input_width())?],
        ),
        compute_weight("input_projection")?,
        slot("input_projection", Storage::Graph, vec![batch, width]),
    ];
    for block in 0..extent(model.block_count())? {
        let name = |suffix: &str| format!("blocks.{block:08}.{suffix}");
        slots.extend(normalization(
            &name("normalization"),
            &name("normalized"),
            (batch, width),
        ));
        for (projection, extent) in [("up_projection", hidden), ("gate_projection", hidden)] {
            slots.push(compute_weight(&name(projection))?);
            slots.push(slot(&name(projection), Storage::Graph, vec![batch, extent]));
        }
        slots.push(slot(
            &name("silu_gate"),
            Storage::Binary32,
            vec![batch, hidden],
        ));
        slots.push(slot(
            &name("gated_activation"),
            Storage::Graph,
            vec![batch, hidden],
        ));
        slots.push(compute_weight(&name("down_projection"))?);
        slots.push(slot(
            &name("down_projection"),
            Storage::Graph,
            vec![batch, width],
        ));
        slots.push(slot(
            &name("next_residual_stream"),
            Storage::Graph,
            vec![batch, width],
        ));
    }
    slots.extend(normalization(
        "final_normalization",
        "final_normalized",
        (batch, width),
    ));
    slots.push(compute_weight("output_projection")?);
    let output = vec![batch, extent(model.output_width())?];
    if model.output_bias() {
        slots.push(slot("output_projection", Storage::Binary32, output.clone()));
    }
    slots.push(slot("output", Storage::Graph, output));
    Ok(slots)
}

/// The invocation identities one forward records, in execution order.
pub(crate) fn invocation_identities(model: &ModelConfiguration) -> Vec<String> {
    let blocks = u64::try_from(model.block_count()).unwrap_or(0);
    let mut identities = (0..blocks)
        .flat_map(|block| {
            ["normalization", "silu", "swiglu"].map(|name| format!("blocks.{block:08}.{name}"))
        })
        .collect::<Vec<_>>();
    identities.push("final_normalization".to_owned());
    if model.output_bias() {
        identities.push("output_projection".to_owned());
    }
    identities
}

fn normalization(prefix: &str, normalized: &str, (batch, width): (u64, u64)) -> [Slot; 4] {
    [
        slot(&format!("{prefix}.scale"), Storage::Graph, vec![width]),
        slot(
            &format!("{prefix}.mean_square"),
            Storage::Binary32,
            vec![batch],
        ),
        slot(
            &format!("{prefix}.inverse_root_mean_square"),
            Storage::Binary32,
            vec![batch],
        ),
        slot(normalized, Storage::Graph, vec![batch, width]),
    ]
}

fn slot(name: &str, storage: Storage, dimensions: Vec<u64>) -> Slot {
    Slot {
        name: name.to_owned(),
        storage,
        dimensions,
    }
}
