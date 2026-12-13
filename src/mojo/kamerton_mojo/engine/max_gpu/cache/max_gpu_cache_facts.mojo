"""Raw executed HIP/HSA cache metadata, not completed protocol fact slots."""


@fieldwise_init
struct MaxGpuCacheRecord(Copyable, Movable):
    var name: List[UInt8]
    var level: UInt32
    # Preserve the raw API value. The declared and installed implementations'
    # size units require independent binding before using it as a capacity.
    var size_api_value: UInt32
    var level_status: UInt32
    var size_status: UInt32
    var name_length_status: UInt32
    var name_status: Optional[UInt32]

    def copy(self) -> Self:
        return Self(
            self.name.copy(),
            self.level,
            self.size_api_value,
            self.level_status,
            self.size_status,
            self.name_length_status,
            self.name_status,
        )


@fieldwise_init
struct MaxGpuCacheQueryFacts(Movable):
    var native_ordinal: Optional[Int64]
    var pci: Optional[String]
    var pci_domain: Optional[UInt32]
    var pci_bdf: Optional[UInt32]
    var hip_library_path: Optional[String]
    var hsa_library_path: Optional[String]
    var agent_cacheline: Optional[UInt32]
    var agent_cacheline_status: Optional[UInt32]
    var records: List[MaxGpuCacheRecord]
    var failure_stage: Optional[String]
    var failure_status: Optional[UInt32]

    def copy(self) -> Self:
        return Self(
            self.native_ordinal,
            self.pci,
            self.pci_domain,
            self.pci_bdf,
            self.hip_library_path,
            self.hsa_library_path,
            self.agent_cacheline,
            self.agent_cacheline_status,
            self.records.copy(),
            self.failure_stage,
            self.failure_status,
        )

    def observed(self) -> Bool:
        return Bool(self.native_ordinal) and not self.failure_stage

    def _owner_values_valid(self) -> Bool:
        if self.native_ordinal and self.native_ordinal.value() < 0:
            return False
        if self.pci and self.pci.value().byte_length() == 0:
            return False
        if self.pci_bdf and self.pci_bdf.value() > 65535:
            return False
        if (
            self.hip_library_path
            and not self.hip_library_path.value().startswith("/")
        ):
            return False
        if (
            self.hsa_library_path
            and not self.hsa_library_path.value().startswith("/")
        ):
            return False
        return True

    def _agent_line_valid(self) -> Bool:
        if self.agent_cacheline:
            return (
                Bool(self.agent_cacheline_status)
                and self.agent_cacheline_status.value() == 0
            )
        return (
            not self.agent_cacheline_status
            or self.agent_cacheline_status.value() != 0
        )

    def valid(self) -> Bool:
        var count = (
            Int(Bool(self.native_ordinal))
            + Int(Bool(self.pci))
            + Int(Bool(self.pci_domain))
            + Int(Bool(self.pci_bdf))
            + Int(Bool(self.hip_library_path))
            + Int(Bool(self.hsa_library_path))
        )
        if self.failure_status and not self.failure_stage:
            return False
        if self.failure_stage and self.failure_stage.value().byte_length() == 0:
            return False
        if not self.failure_stage:
            if count == 0:
                return (
                    len(self.records) == 0
                    and not self.agent_cacheline
                    and not self.agent_cacheline_status
                )
            if count != 6 or not self.agent_cacheline_status:
                return False
        return self._owner_values_valid() and self._agent_line_valid()


def unavailable_max_cache_query() -> MaxGpuCacheQueryFacts:
    return MaxGpuCacheQueryFacts(
        Optional[Int64](),
        Optional[String](),
        Optional[UInt32](),
        Optional[UInt32](),
        Optional[String](),
        Optional[String](),
        Optional[UInt32](),
        Optional[UInt32](),
        List[MaxGpuCacheRecord](),
        Optional[String](),
        Optional[UInt32](),
    )
