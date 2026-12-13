import json
from dataclasses import replace

import pytest
import rfc8785
import torch

from kamerton_pytorch.capability.capture import declared_target
from kamerton_pytorch.capability.observations import observe_device
from kamerton_pytorch.capability.topology import topology_queries
from kamerton_pytorch.package_build import source_checkout


def test_should_not_borrow_the_gpu_identity_or_choose_between_conflicting_sources() -> None:
    # Given: a CPU really executed, but only a GPU identity is authorized.
    observed = observe_device(torch.device("cpu"))
    policy = json.loads((source_checkout() / "spec/decisions/PROTOCOL-001.json").read_bytes())
    identity = policy["normative_value"]["capabilities"]["target_identity"]
    identity["scheme_values"] = ["torch_gcn_arch_name"]
    # When / Then: a real CPU arithmetic result cannot justify the GPU rule either by name or value.
    with pytest.raises(ValueError, match="no unique protocol target"):
        declared_target(observed, rfc8785.dumps(policy))
    source = "torch.backends.cpu.get_cpu_capability() in the executing PyTorch process"
    identity.update(
        scheme_sources=[{"scheme": "other_engine", "source": source}],
        scheme_values=["other_engine"],
    )
    with pytest.raises(ValueError, match="no unique protocol target"):
        declared_target(observed, rfc8785.dumps(policy))
    row = {"scheme": "torch_cpu_capability", "source": source}
    identity.update(scheme_values=[row["scheme"]], scheme_sources=[row, row])
    with pytest.raises(ValueError, match="no unique protocol target"):
        declared_target(observed, rfc8785.dumps(policy))
    identity["scheme_sources"] = [row]
    raw_value = "  unnormalized-dispatch-token  "
    assert declared_target(replace(observed, target_value=raw_value), rfc8785.dumps(policy)) == {
        "scheme": row["scheme"],
        "value": raw_value,
    }
    with pytest.raises(ValueError, match="does not belong"):
        declared_target(replace(observed, device="cuda:0"), rfc8785.dumps(policy))


def test_should_record_cache_quantity_without_inventing_its_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a CPU query supplies a cache size but no sharing or instance information.
    monkeypatch.setattr(
        torch.cpu, "get_capabilities", lambda: {"num_physical_cores": 6, "l2_cache_size": 1024}
    )
    # When: facts are projected through the same adapter used by ordinary discovery.
    rows = {row["fact_id"]: row for row in topology_queries(torch.device("cpu"))}
    # Then: report only the proven quantity; do not misrepresent missing information as zero.
    assert rows["compute_unit_count"]["value"] == "6"
    cache = rows["cache_hierarchy.l2.capacity"]
    assert cache["observed_quantity"] == "1024" and cache["query_result"] == "not_exposed"
    assert "value" not in cache and "observed_quantity" not in rows["wave_width"]
    monkeypatch.setattr(torch.cpu, "get_capabilities", lambda: {"num_physical_cores": True})
    with pytest.raises(ValueError, match="invalid topology quantity"):
        topology_queries(torch.device("cpu"))
