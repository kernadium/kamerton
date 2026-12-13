"""Explicit synthetic unit columns: no historical or current-PID authentication."""


def _schema_only_authentication_record() -> String:
    return (
        '{"backing_sha256":"'
        + String("0") * 64
        + '","executable_segment_count":"1","file_device":["11","37"],'
        + '"filesystem_type":"2435016766","load_segment_count":"2","load_segments":['
        + '{"byte_count":"8","classification":"immutable_file_bytes","elf_flags":"5","file_offset":"0"},'
        + '{"byte_count":"8","classification":"originally_writable_data","elf_flags":"6","file_offset":"8"}'
        + '],"mapped_device":["13","36"],"path":"/fixture/backing",'
        + '"snapshot_guard":"inode_extent_mtime_ctime_before_after"}'
    )


def _schema_only_current_link(record: String) -> String:
    return (
        '{"application_sha256":null,"consumed_image":null,"failure_stage":null,'
        + '"loaded_files":[{"byte_count":"16","path":"/fixture/backing","sha256":"'
        + String("0") * 64
        + '"}],"mapped_file_authentication":['
        + record
        + '],"query_id":"max_current_image_mapped_immutable_and_backing_files_v1","virtual_system_images":[]}'
    )


def _synthetic_receipt() -> String:
    return (
        '{"code_objects":[{"byte_count":"4","objdump_output":"Disassembly of section .text:\\n s_endpgm",'
        + '"object_sha256":"'
        + String("2") * 64
        + '"}],"host_link":{"needed_libraries":["unit-lib"],"undefined_symbols":["unit-symbol"]},'
        + '"loaded_files":[{"byte_count":"16","path":"/fixture/backing","sha256":"'
        + String("0") * 64
        + '"}],"scope":"max_owned_routes_emitted_and_closed_link_non_use_v1",'
        + '"virtual_system_images":[{"byte_count":"8","loader_name":"unit-vdso",'
        + '"readable_load_segment_sha256":"'
        + String("3") * 64
        + '"}]}'
    )


def _synthetic_full_current() -> String:
    var image = (
        '{"consumed_gpu_objects":[{"byte_count":"4","offset":"0","sha256":"'
        + String("2") * 64
        + '"}],"needed_libraries":["unit-lib"],"undefined_symbols":["unit-symbol"]}'
    )
    var virtual = (
        '[{"byte_count":"8","loader_name":"unit-vdso","readable_load_segment_sha256":"'
        + String("3") * 64
        + '"}]'
    )
    return (
        _schema_only_current_link(_schema_only_authentication_record())
        .replace('"consumed_image":null', '"consumed_image":' + image)
        .replace(
            '"virtual_system_images":[]', '"virtual_system_images":' + virtual
        )
    )
