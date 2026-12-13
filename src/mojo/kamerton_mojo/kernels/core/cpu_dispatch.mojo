"""Multi-core CPU unpacking and physical-core parallelize dispatch."""

from max.algorithm import parallelize
from std.collections import List
from std.math import isfinite
from std.memory import Pointer, bitcast
from std.sys import CompilationTarget, inlined_assembly, num_physical_cores

from kamerton_mojo.kernels.errors import KernelError

# Modular AsyncRT worker threads enable x86 MXCSR FTZ (bit 15) and DAZ (bit 6).
# Clear both bits for each worker call so IEEE-754 gradual underflow matches
# the main thread, then restore the runtime pool's MXCSR before returning.
comptime _X86_MXCSR_FTZ_DAZ_MASK = UInt32(0x8040)


@always_inline
def _read_x86_mxcsr() -> UInt32:
    var mxcsr = UInt32(0)
    var ptr = Pointer(to=mxcsr)
    inlined_assembly[
        "stmxcsr ($0)",
        NoneType,
        constraints="r,~{memory}",
        has_side_effect=True,
    ](ptr)
    return mxcsr


@always_inline
def _write_x86_mxcsr(value: UInt32):
    var saved = value
    var ptr = Pointer(to=saved)
    inlined_assembly[
        "ldmxcsr ($0)",
        NoneType,
        constraints="r,~{memory}",
        has_side_effect=True,
    ](ptr)


@always_inline
def _clear_x86_ftz_daz() -> UInt32:
    var saved = _read_x86_mxcsr()
    var ieee = saved & ~_X86_MXCSR_FTZ_DAZ_MASK
    if ieee != saved:
        _write_x86_mxcsr(ieee)
    return saved


@always_inline
def _restore_x86_mxcsr(saved: UInt32):
    if (saved & _X86_MXCSR_FTZ_DAZ_MASK) != UInt32(0):
        _write_x86_mxcsr(saved)


@no_inline
def _run_item_ieee[FuncType: def(Int) -> None](worker: FuncType, item: Int):
    worker(item)


@no_inline
def _run_range_ieee[
    RangeFunc: def(Int, Int, Int) -> None
](range_worker: RangeFunc, task: Int, start: Int, end: Int):
    range_worker(task, start, end)


def cpu_physical_workers(work_items: Int) -> Int:
    """Return physical-core worker count bounded by available work items."""

    if work_items <= 0:
        return 0
    if work_items == 1:
        return 1
    return min(work_items, max(1, num_physical_cores()))


@always_inline
def partition_cpu_range(
    task: Int, tasks: Int, element_count: Int
) -> Tuple[Int, Int]:
    """Return balanced [start, end) slice for task in [0, tasks)."""

    var base = element_count // tasks
    var remainder = element_count % tasks
    var start = task * base + min(task, remainder)
    var end = start + base + (1 if task < remainder else 0)
    return (start, end)


def dispatch_cpu_work[
    FuncType: def(Int) -> None
](worker: FuncType, work_items: Int):
    """Run worker(0..work_items-1) with one body across all physical cores."""

    if work_items <= 0:
        return
    var workers = cpu_physical_workers(work_items)
    if workers == 1:
        for item in range(work_items):
            worker(item)
        return

    def ieee_worker(item: Int) {imm worker}:
        comptime if CompilationTarget.is_x86():
            var saved = _clear_x86_ftz_daz()
            _run_item_ieee(worker, item)
            _restore_x86_mxcsr(saved)
        else:
            worker(item)

    parallelize(ieee_worker, work_items, workers)


def dispatch_cpu_ranges[
    RangeFunc: def(Int, Int, Int) -> None
](range_worker: RangeFunc, element_count: Int) -> Int:
    """Partition [0, element_count) across physical cores; return task count."""

    var tasks = cpu_physical_workers(element_count)
    if tasks == 0:
        return 0

    def task_worker(
        task: Int,
    ) {imm range_worker, imm tasks, imm element_count}:
        var bounds = partition_cpu_range(task, tasks, element_count)
        comptime if CompilationTarget.is_x86():
            var saved = _clear_x86_ftz_daz()
            _run_range_ieee(range_worker, task, bounds[0], bounds[1])
            _restore_x86_mxcsr(saved)
        else:
            range_worker(task, bounds[0], bounds[1])

    if tasks == 1:
        task_worker(0)
    else:
        parallelize(task_worker, tasks, tasks)
    return tasks


def _unpack_range[
    dtype: DType
](
    src_ptr: Pointer[Scalar[dtype], ImmutAnyOrigin],
    dst_ptr: Pointer[UInt64, MutAnyOrigin],
    start: Int,
    end: Int,
) -> UInt8:
    var failed = UInt8(0)
    for index in range(start, end):
        var value = src_ptr.unsafe_offset(index)[]
        comptime if dtype == DType.bfloat16:
            var bits = bitcast[DType.uint16](value)
            if (bits & UInt16(0x7F80)) == UInt16(0x7F80):
                failed = UInt8(1)
            dst_ptr.unsafe_offset(index)[] = UInt64(bits)
        else:
            if not isfinite(Float32(value)):
                failed = UInt8(1)
            dst_ptr.unsafe_offset(index)[] = UInt64(
                bitcast[DType.uint32](value)
            )
    return failed


def unpack_cpu_buffer[
    dtype: DType
](values: List[Scalar[dtype]]) raises KernelError -> List[UInt64]:
    """Validate finiteness and unpack typed storage back to TensorView words."""

    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    var count = len(values)
    var storage = List[UInt64](length=count, fill=UInt64(0))
    if count == 0:
        return storage^
    var tasks = cpu_physical_workers(count)
    var task_errors = List[UInt8](length=tasks, fill=UInt8(0))
    var src_ptr = values.unsafe_ptr().unsafe_origin_cast[ImmutAnyOrigin]()
    var dst_ptr = storage.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var err_ptr = task_errors.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def worker(
        task: Int, start: Int, end: Int
    ) {imm src_ptr, imm dst_ptr, imm err_ptr}:
        err_ptr.unsafe_offset(task)[] = _unpack_range[dtype](
            src_ptr, dst_ptr, start, end
        )

    _ = dispatch_cpu_ranges(worker, count)
    require_no_error_flags(task_errors)
    return storage^


def require_no_error_flags(flags: List[UInt8]) raises KernelError:
    """Raise KernelError.non_finite if any parallel work item flagged failure."""

    for index in range(len(flags)):
        if flags[index] != 0:
            raise KernelError.non_finite
