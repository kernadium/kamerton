from pathlib import Path

from kamerton_pytorch.command import _physical_core_count


def test_should_count_distinct_cores_when_affinity_includes_siblings(tmp_path: Path) -> None:
    # Given: two SMT siblings, a second socket with the same core ID, and an excluded CPU.
    for cpu, (package, core) in enumerate(((0, 7), (0, 7), (1, 7), (1, 8))):
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text(str(package), encoding="ascii")
        (topology / "core_id").write_text(str(core), encoding="ascii")
    # When: the process can run only on the first three logical CPUs.
    selected = _physical_core_count({0, 1, 2}, tmp_path)
    # Then: the two sockets contribute one physical core each.
    expected_physical_cores = 2
    assert selected == expected_physical_cores
