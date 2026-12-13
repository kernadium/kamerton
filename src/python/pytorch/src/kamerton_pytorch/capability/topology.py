"""Read the selected Torch device's nine topology slots; totals do not prove cache layout."""

from collections.abc import Mapping

import torch

# CPU capability keys and ROCm device-property names are different even for the same quantity.
_PROPERTIES = (
    ("compute_unit_count", "num_physical_cores", "multi_processor_count"),
    ("wave_width", "warp_size", "warp_size"),
    ("shared_memory_size", "shared_memory_per_block", "shared_memory_per_block"),
    ("cache_hierarchy.l1.capacity", "l1d_cache_size", "L1_cache_size"),
    ("cache_hierarchy.l1.line_size", "l1d_cache_line_size", "L1_cache_line_size"),
    ("cache_hierarchy.l2.capacity", "l2_cache_size", "L2_cache_size"),
    ("cache_hierarchy.l2.line_size", "l2_cache_line_size", "L2_cache_line_size"),
    ("cache_hierarchy.llc.capacity", "llc_cache_size", "LLC_cache_size"),
    ("cache_hierarchy.llc.line_size", "llc_cache_line_size", "LLC_cache_line_size"),
)


def topology_queries(device: torch.device) -> list[dict[str, object]]:
    values: Mapping[str, object]
    if device.type == "cpu":
        api = "torch.cpu.get_capabilities"
        values = torch.cpu.get_capabilities()
    elif device.type == "cuda" and device.index is not None and torch.version.hip:
        api = "torch.cuda.get_device_properties"
        properties = torch.cuda.get_device_properties(device)
        values = {name: getattr(properties, name, None) for _, _, name in _PROPERTIES}
    else:
        raise ValueError("topology requires the selected CPU or an explicit ROCm device")

    rows: list[dict[str, object]] = []
    for fact, cpu_property, gpu_property in _PROPERTIES:
        name = cpu_property if device.type == "cpu" else gpu_property
        value = values.get(name)
        row: dict[str, object] = {"fact_id": fact, "runtime_api": api, "runtime_property": name}
        if value is not None:
            if type(value) is not int or not 0 < value < (1 << 64):
                raise ValueError(f"{api} returned an invalid topology quantity for {name}")
            row["observed_quantity"] = str(value)
        if value is None or fact.endswith(".capacity"):
            row.update(query_result="not_exposed", reason_code="runtime_query_not_exposed")
        else:
            row.update(query_result="reported", value=str(value))
        rows.append(row)
    return rows
