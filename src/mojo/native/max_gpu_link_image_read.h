/* Private Linux current-mapping content binding, under dl_iterate_phdr
 * ownership. No device or numerical calls, capability decisions, or public
 * record fields. */
#ifndef KAMERTON_MAX_GPU_LINK_IMAGE_READ_H
#define KAMERTON_MAX_GPU_LINK_IMAGE_READ_H

#include "max_gpu_link_transport.h"
#include <errno.h>
#include <link.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

/* derived: same fixed64KiB streaming partition as the existing file hasher.
 * Two heap buffers bound transient transport memory independently of extent;
 * changing the partition changes syscall/allocation costs, never accepted
 * bytes. */
enum { max_link_read_partition = 65536 };

static int compare_mapped_partition(int fd, uint8_t *workspace,
                                    struct iovec remote, uint64_t offset) {
  size_t count = remote.iov_len;
  uint8_t *file_bytes = workspace;
  uint8_t *mapped_bytes = workspace + max_link_read_partition;
  ssize_t captured = 0;
  do {
    captured = pread(fd, file_bytes, count, (off_t)offset);
  } while (captured < 0 && errno == EINTR);
  struct iovec local = {.iov_base = mapped_bytes, .iov_len = count};
  /* ENOSYS, denial, concurrent unmap and short reads fail closed, without an
   * unchecked pointer dereference. Loader ownership pins ordinary images. */
  ssize_t copied = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  return captured == (ssize_t)count && copied == (ssize_t)count &&
         memcmp(file_bytes, mapped_bytes, count) == 0;
}

static int compare_mapped_file_bytes(int fd, uintptr_t address, uint64_t offset,
                                     uint64_t size) {
  if (fd < 0 || offset > INT64_MAX || size > INT64_MAX - offset ||
      size > UINTPTR_MAX - address) {
    return 0;
  }
  uint8_t *workspace = malloc((size_t)2 * max_link_read_partition);
  if (!workspace) {
    return 0;
  }
  int matched = 1;
  for (uint64_t consumed = 0; consumed < size;) {
    size_t count = size - consumed > max_link_read_partition
                       ? max_link_read_partition
                       : (size_t)(size - consumed);
    struct iovec remote = {.iov_base = NULL, .iov_len = count};
    uintptr_t partition_address = address + consumed;
    /* Selected Linux native-address ABI: transfer loader address bits into
     * the syscall descriptor, never dereference them in userspace. Width
     * mismatch refuses compilation rather than narrowing another platform. */
    _Static_assert(
        sizeof(remote.iov_base) == sizeof(partition_address),
        "MAX link self-read requires native pointer-width addresses");
    memcpy((void *)&remote.iov_base, &partition_address,
           sizeof(partition_address));
    if (!compare_mapped_partition(fd, workspace, remote, offset + consumed)) {
      matched = 0;
      break;
    }
    consumed += count;
  }
  free(workspace);
  return matched;
}

static int dynamic_file_has_no_text_relocation(int fd,
                                               const ElfW(Phdr) * header) {
  /* contract: bounded ELF64 dynamic metadata; no flag can label executable
   * bytes as an allowed relocated-data exclusion. A larger table is refused. */
  if (header->p_filesz % sizeof(ElfW(Dyn)) ||
      header->p_filesz / sizeof(ElfW(Dyn)) > 4096 ||
      header->p_offset > INT64_MAX - header->p_filesz) {
    return 0;
  }
  for (uint64_t offset = 0; offset < header->p_filesz;
       offset += sizeof(ElfW(Dyn))) {
    ElfW(Dyn) entry;
    if (pread(fd, &entry, sizeof(entry), (off_t)(header->p_offset + offset)) !=
        sizeof(entry)) {
      return 0;
    }
    if (entry.d_tag == DT_TEXTREL ||
        (entry.d_tag == DT_FLAGS && (entry.d_un.d_val & DF_TEXTREL))) {
      return 0;
    }
    if (entry.d_tag == DT_NULL) {
      return 1;
    }
  }
  return 0;
}

static int load_segment_span_valid(const struct dl_phdr_info *information,
                                   const ElfW(Phdr) * header,
                                   const MaxLinkImage *image) {
  if (!(header->p_flags & PF_R) ||
      ((header->p_flags & PF_X) && (header->p_flags & PF_W)) ||
      header->p_filesz > header->p_memsz ||
      header->p_offset > (uint64_t)image->size ||
      header->p_filesz > (uint64_t)image->size - header->p_offset ||
      header->p_vaddr > UINTPTR_MAX - information->dlpi_addr) {
    return 0;
  }
  return 1;
}

static int authenticate_load_segment(const struct dl_phdr_info *information,
                                     const ElfW(Phdr) * header,
                                     MaxLinkImage *image) {
  if (image->segment_count >= max_link_segments ||
      !load_segment_span_valid(information, header, image)) {
    return 0;
  }
  MaxLinkSegment *segment = &image->segments[image->segment_count];
  segment->offset = header->p_offset;
  segment->size = header->p_filesz;
  segment->flags = header->p_flags;
  /* Exclusion derives only from original writable LOAD flags, not current
   * RELRO permissions or a caller label. Executable LOADs are never excluded.
   * Non-file-backed executable tails are unsupported, not silently ignored. */
  if (!(header->p_flags & PF_W) &&
      (!header->p_filesz ||
       ((header->p_flags & PF_X) && header->p_memsz != header->p_filesz) ||
       !compare_mapped_file_bytes(image->descriptor,
                                  information->dlpi_addr + header->p_vaddr,
                                  header->p_offset, header->p_filesz))) {
    return 0;
  }
  ++image->segment_count;
  return 1;
}

static int authenticate_image_headers(const struct dl_phdr_info *information,
                                      const MaxLinkImage *image) {
  ElfW(Ehdr) header;
  if (pread(image->descriptor, &header, sizeof(header), 0) != sizeof(header)) {
    return 0;
  }
  if (memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
      header.e_ident[EI_CLASS] != ELFCLASS64 ||
      header.e_ident[EI_DATA] != ELFDATA2LSB ||
      header.e_phnum != information->dlpi_phnum ||
      header.e_phentsize != sizeof(ElfW(Phdr))) {
    return 0;
  }
  /* Bind the entire loader-owned program-header table, including every PF_X
   * flag/extent, before any writable-data exclusion can be considered. */
  return compare_mapped_file_bytes(
      image->descriptor, (uintptr_t)information->dlpi_phdr, header.e_phoff,
      (uint64_t)header.e_phnum * sizeof(ElfW(Phdr)));
}

static int authenticate_image_segments(const struct dl_phdr_info *information,
                                       MaxLinkImage *image) {
  if (!information->dlpi_phnum || information->dlpi_phnum > max_link_segments) {
    return 0;
  }
  if (!authenticate_image_headers(information, image)) {
    return 0;
  }
  uint32_t executable_count = 0;
  for (ElfW(Half) index = 0; index < information->dlpi_phnum; ++index) {
    const ElfW(Phdr) *header = &information->dlpi_phdr[index];
    if (header->p_type == PT_DYNAMIC &&
        !dynamic_file_has_no_text_relocation(image->descriptor, header)) {
      return 0;
    }
    if (header->p_type != PT_LOAD) {
      continue;
    }
    if (!authenticate_load_segment(information, header, image)) {
      return 0;
    }
    executable_count += !!(header->p_flags & PF_X);
  }
  image->executable_count = executable_count;
  return executable_count > 0;
}

#endif
