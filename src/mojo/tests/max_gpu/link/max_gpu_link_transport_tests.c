/* Actual host-PID file binding only. No HIP/HSA/MAX/device API is called. */
#include "../../../native/max_gpu_link_image_read.h"
#include "../../../native/max_gpu_link_transport.h"
#include <assert.h>
#ifdef NDEBUG
#error "MAX link transport controls require active assertions"
#endif
#include <fcntl.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

/* Present decision: malformed or overflowing maps numbers cannot qualify a
 * current-PID file identity. This remains a host parser, not a device probe. */
static void check_bounded_maps_numbers(void) {
  char valid[] = "1000-2000 r-xp 00000000 08:02 42 /path with spaces\n";
  MapIdentity identity = {0};
  assert(max_link_transport_parse_map_identity(valid, &identity));
  assert(identity.addresses[0] == 4096 && identity.addresses[1] == 8192);
  assert(identity.devices[0] == 8 && identity.devices[1] == 2);
  assert(identity.inode == 42);
  char oversized[] = "1000-2000 r-xp 0 08:02 18446744073709551616 /file\n";
  char negative[] = "1000-2000 r-xp 0 08:02 -1 /file\n";
  char missing[] = "1000-2000 r-xp 0 08:02\n";
  char reversed[] = "2000-1000 r-xp 0 08:02 42 /file\n";
  char device_overflow[] = "1000-2000 r-xp 0 100000000:02 42 /file\n";
  char partial[] = "1000-2000 r-xp 0 08:02 42garbage /file\n";
  assert(!max_link_transport_parse_map_identity(oversized, &identity));
  assert(!max_link_transport_parse_map_identity(negative, &identity));
  assert(!max_link_transport_parse_map_identity(missing, &identity));
  assert(!max_link_transport_parse_map_identity(reversed, &identity));
  assert(!max_link_transport_parse_map_identity(device_overflow, &identity));
  assert(!max_link_transport_parse_map_identity(partial, &identity));
}

static void check_virtual_image(int32_t fd, void *handle, uint32_t index) {
  assert(fd == -1); /* Never fabricate a file identity for a virtual image. */
  uint8_t virtual_bytes[128 * 1024];
  int64_t size = kamerton_mojo_max_link_virtual_bytes(
      handle, index, virtual_bytes, sizeof(virtual_bytes));
  assert(size > 0 && size == kamerton_mojo_max_link_word(3, handle, index));
  assert(memcmp(virtual_bytes, "\177ELF", 4) == 0);
}

static void check_regular_image(int32_t fd, void *handle, uint32_t index) {
  assert(fd >= 0);
  struct stat identity;
  assert(fstat(fd, &identity) == 0);
  assert(identity.st_size == kamerton_mojo_max_link_word(3, handle, index));
  assert(kamerton_mojo_max_link_fd_matches(handle, index, fd) == 1);
  uint8_t first = 0;
  uint8_t second = 0;
  int independent = kamerton_mojo_max_link_open(handle, index);
  assert(independent >= 0 && read(fd, &first, 1) == 1);
  assert(read(independent, &second, 1) == 1 && first == second);
  assert(lseek(fd, 0, SEEK_CUR) == 1 && lseek(independent, 0, SEEK_CUR) == 1);
  assert(lseek(fd, 0, SEEK_END) == identity.st_size);
  assert(lseek(independent, 0, SEEK_CUR) == 1);
  close(independent);
  MaxLinkCapture *current = handle;
  ++current->images[index].size;
  assert(kamerton_mojo_max_link_fd_matches(handle, index, fd) == 0);
  --current->images[index].size;
  close(fd);
}

static void check_image(void *handle, uint32_t index) {
  uint8_t path[PATH_MAX];
  assert(kamerton_mojo_max_link_bytes(handle, 0, index, path, sizeof(path)) >
         0);
  int32_t fd = kamerton_mojo_max_link_open(handle, index);
  if (kamerton_mojo_max_link_word(2, handle, index)) {
    check_virtual_image(fd, handle, index);
  } else {
    check_regular_image(fd, handle, index);
  }
}

static void check_inode_refusal(void *handle) {
  MaxLinkCapture *captured = handle;
  for (uint32_t index = 0; index < captured->count; ++index) {
    if (captured->images[index].virtual_system_image) {
      continue;
    }
    ++captured->images[index].inode;
    assert(kamerton_mojo_max_link_open(handle, index) == -1);
    break;
  }
}

static int byte_fixture(const uint8_t *bytes, size_t size) {
  int fd = memfd_create("mojo-link-content-control", MFD_CLOEXEC);
  assert(fd >= 0 && write(fd, bytes, size) == (ssize_t)size);
  return fd;
}

static void check_exact_content_and_bounded_read_refusals(void) {
  /* Given: owned CPU bytes and a private regular-file descriptor.
   * When: exact, mismatched, truncated or unavailable bytes are compared.
   * Then: only all exact bytes pass; a bad address is not dereferenced. */
  uint8_t mapped[] = {127, 69, 76, 70};
  int fd = byte_fixture(mapped, sizeof(mapped));
  assert(compare_mapped_file_bytes(fd, (uintptr_t)mapped, 0, sizeof(mapped)));
  mapped[1] ^= 1U;
  assert(!compare_mapped_file_bytes(fd, (uintptr_t)mapped, 0, sizeof(mapped)));
  mapped[1] ^= 1U;
  assert(
      !compare_mapped_file_bytes(fd, (uintptr_t)mapped, 0, sizeof(mapped) + 1));
  assert(!compare_mapped_file_bytes(fd, 0, 0, sizeof(mapped)));
  assert(!compare_mapped_file_bytes(-1, (uintptr_t)mapped, 0, sizeof(mapped)));
  assert(!compare_mapped_file_bytes(fd, UINTPTR_MAX, 0, sizeof(mapped)));
  close(fd);
}

static void check_same_inode_namespace_content_confusion(void) {
  /* Given: an injected repeated-inode observation in different device/subvolume
   * namespaces, as Btrfs permits; fixture, not a subvolume measurement.
   * When: the backing file differs at an actual PF_X comparison extent.
   * Then: inode corroboration cannot bypass mapped-content comparison. */
  uint8_t actual_code[] = {127, 69, 76, 70};
  uint8_t wrong_code[] = {127, 69, 76, 71};
  int fd = byte_fixture(wrong_code, sizeof(wrong_code));
  MaxLinkImage image = {
      .descriptor = fd,
      .size = sizeof(wrong_code),
      .inode = 42,
      .device = 37,
      .mapped_devices = {0, 36},
  };
  MapIdentity mapping = {.inode = 42, .devices = {0, 36}};
  assert(mapping.inode == image.inode);
  struct dl_phdr_info information = {.dlpi_addr = (uintptr_t)actual_code};
  ElfW(Phdr) header = {
      .p_type = PT_LOAD,
      .p_flags = PF_R | PF_X,
      .p_filesz = sizeof(actual_code),
      .p_memsz = sizeof(actual_code),
  };
  assert(!authenticate_load_segment(&information, &header, &image));
  close(fd);
}

static void check_missing_executable_and_writable_code_refusals(void) {
  /* Given: empty census, W+X and non-file executable-tail fixtures.
   * When: owning segment admission sees them.
   * Then: PF_X cannot disappear into an exclusion or empty denominator. */
  uint8_t code[] = {127, 69, 76, 70};
  int fd = byte_fixture(code, sizeof(code));
  MaxLinkImage image = {.descriptor = fd, .size = sizeof(code)};
  struct dl_phdr_info information = {.dlpi_addr = (uintptr_t)code};
  assert(!authenticate_image_segments(&information, &image));
  ElfW(Phdr) header = {
      .p_type = PT_LOAD,
      .p_flags = PF_R | PF_W | PF_X,
      .p_filesz = sizeof(code),
      .p_memsz = sizeof(code),
  };
  assert(!authenticate_load_segment(&information, &header, &image));
  header.p_flags = PF_R | PF_X;
  ++header.p_memsz;
  assert(!authenticate_load_segment(&information, &header, &image));
  --header.p_memsz;
  assert(authenticate_load_segment(&information, &header, &image));
  assert(image.segment_count == 1 && image.segments[0].flags == (PF_R | PF_X));
  close(fd);
}

static void check_text_relocation_refusals(void) {
  /* Given: direct/flagged text relocations and unterminated dynamic tables.
   * When: the file-backed metadata reader observes them.
   * Then: a relocation label cannot excuse executable bytes. */
  ElfW(Dyn) entry = {.d_tag = DT_TEXTREL};
  int fd = byte_fixture((const uint8_t *)&entry, sizeof(entry));
  ElfW(Phdr) dynamic = {.p_filesz = sizeof(entry)};
  assert(!dynamic_file_has_no_text_relocation(fd, &dynamic));
  entry.d_tag = DT_FLAGS;
  entry.d_un.d_val = DF_TEXTREL;
  assert(pwrite(fd, &entry, sizeof(entry), 0) == sizeof(entry));
  assert(!dynamic_file_has_no_text_relocation(fd, &dynamic));
  entry.d_un.d_val = 0;
  assert(pwrite(fd, &entry, sizeof(entry), 0) == sizeof(entry));
  assert(!dynamic_file_has_no_text_relocation(fd, &dynamic));
  entry.d_tag = DT_NULL;
  assert(pwrite(fd, &entry, sizeof(entry), 0) == sizeof(entry));
  assert(dynamic_file_has_no_text_relocation(fd, &dynamic));
  close(fd);
}

static void check_path_and_snapshot_guard_refusals(void *handle) {
  /* Given: genuinely captured loaded file; no production file is mutated.
   * When: its fixture path or stored ctime is missing/changed.
   * Then: hashing cannot continue under the old authentication. */
  MaxLinkCapture *capture = handle;
  for (uint32_t index = 0; index < capture->count; ++index) {
    MaxLinkImage *image = &capture->images[index];
    if (image->virtual_system_image) {
      continue;
    }
    char path[PATH_MAX];
    strcpy(path, image->path);
    strcpy(image->path, "/nonexistent/mojo-link-capture-fixture");
    assert(kamerton_mojo_max_link_open(handle, index) == -1);
    strcpy(image->path, path);
    ++image->changed.tv_nsec;
    assert(kamerton_mojo_max_link_open(handle, index) == -1);
    --image->changed.tv_nsec;
    int fd = kamerton_mojo_max_link_open(handle, index);
    assert(fd >= 0);
    close(fd);
    break;
  }
}

static void check_intervening_same_extent_file_write(void) {
  /* Given: an owned file with an authentic before snapshot and pinned FD.
   * When: its contents change without replacing the inode or changing extent.
   * Then: the after guard refuses it; unchanged inode/size are insufficient. */
  uint8_t bytes[] = {127, 69, 76, 70};
  int fd = byte_fixture(bytes, sizeof(bytes));
  struct stat before;
  struct stat after;
  assert(fstat(fd, &before) == 0);
  MaxLinkCapture capture = {.count = 1};
  MaxLinkImage *image = &capture.images[0];
  image->descriptor = fd;
  image->device = before.st_dev;
  image->inode = before.st_ino;
  image->size = before.st_size;
  image->modified = before.st_mtim;
  image->changed = before.st_ctim;
  assert(snprintf(image->path, sizeof(image->path), "/proc/self/fd/%d", fd) >
         0);
  assert(kamerton_mojo_max_link_fd_matches(&capture, 0, fd) == 1);
  usleep(1000);
  bytes[3] ^= 1U;
  assert(pwrite(fd, bytes, sizeof(bytes), 0) == sizeof(bytes));
  assert(fstat(fd, &after) == 0);
  assert(before.st_ino == after.st_ino && before.st_size == after.st_size);
  assert(before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
         before.st_ctim.tv_nsec != after.st_ctim.tv_nsec);
  assert(kamerton_mojo_max_link_fd_matches(&capture, 0, fd) == 0);
  close(fd);
}

typedef struct {
  ElfW(Ehdr) header;
  ElfW(Phdr) load;
  uint8_t code[4];
} SyntheticElf;

static SyntheticElf synthetic_elf(void) {
  SyntheticElf value = {0};
  memcpy(value.header.e_ident, ELFMAG, SELFMAG);
  value.header.e_ident[EI_CLASS] = ELFCLASS64;
  value.header.e_ident[EI_DATA] = ELFDATA2LSB;
  value.header.e_phnum = 1;
  value.header.e_phentsize = sizeof(value.load);
  value.header.e_phoff = offsetof(SyntheticElf, load);
  value.load.p_type = PT_LOAD;
  value.load.p_flags = PF_R | PF_X;
  value.load.p_offset = offsetof(SyntheticElf, code);
  value.load.p_vaddr = value.load.p_offset;
  value.load.p_filesz = value.load.p_memsz = sizeof(value.code);
  value.code[0] = 127;
  return value;
}

static void check_headers_and_nonempty_missing_executable(void) {
  SyntheticElf mapped = synthetic_elf();
  SyntheticElf backing = mapped;
  int fd = byte_fixture((uint8_t *)&backing, sizeof(backing));
  MaxLinkImage image = {.descriptor = fd, .size = sizeof(backing)};
  struct dl_phdr_info information = {
      .dlpi_addr = (uintptr_t)&mapped,
      .dlpi_phdr = &mapped.load,
      .dlpi_phnum = 1,
  };
  assert(authenticate_image_segments(&information, &image));
  for (unsigned mutation = 0; mutation < 6; ++mutation) {
    backing = mapped;
    switch (mutation) {
    case 0:
      backing.header.e_ident[EI_MAG0] = 0;
      break;
    case 1:
      backing.header.e_ident[EI_CLASS] = ELFCLASS32;
      break;
    case 2:
      backing.header.e_ident[EI_DATA] = ELFDATA2MSB;
      break;
    case 3:
      ++backing.header.e_phnum;
      break;
    case 4:
      --backing.header.e_phentsize;
      break;
    default:
      backing.load.p_flags = PF_R;
      break;
    }
    assert(pwrite(fd, &backing, sizeof(backing), 0) == sizeof(backing));
    assert(!authenticate_image_headers(&information, &image));
  }
  mapped.load.p_flags = PF_R;
  backing = mapped;
  assert(pwrite(fd, &backing, sizeof(backing), 0) == sizeof(backing));
  image.segment_count = image.executable_count = 0;
  assert(authenticate_image_headers(&information, &image));
  assert(!authenticate_image_segments(&information, &image));
  assert(image.segment_count == 1 && image.executable_count == 0);
  close(fd);
}

static void check_snapshot_inode_and_asymmetric_selectors(void) {
  uint8_t bytes[] = {127, 69, 76, 70};
  int fd = byte_fixture(bytes, sizeof(bytes));
  struct stat identity;
  assert(!fstat(fd, &identity));
  MaxLinkCapture *capture = calloc(1, sizeof(*capture));
  assert(capture);
  capture->count = 1;
  MaxLinkImage *image = &capture->images[0];
  image->descriptor = fd;
  assert(snprintf(image->path, sizeof(image->path), "/proc/self/fd/%d", fd) >
         0);
  MapIdentity observed = {.inode = identity.st_ino, .devices = {13, 36}};
  assert(max_link_transport_snapshot_file(image, &observed));
  ++observed.inode;
  assert(!max_link_transport_snapshot_file(image, &observed));
  image->device =
      makedev(11, 37); /* synthetic transport columns, not hardware */
  assert(kamerton_mojo_max_link_word(max_link_file_major, capture, 0) == 11);
  assert(kamerton_mojo_max_link_word(max_link_file_minor, capture, 0) == 37);
  assert(kamerton_mojo_max_link_word(max_link_mapped_major, capture, 0) == 13);
  assert(kamerton_mojo_max_link_word(max_link_mapped_minor, capture, 0) == 36);
  close(fd);
  free(capture);
}

static void *capture_on_small_stack(void *unused) {
  (void)unused;
  MaxLinkCapture *capture = kamerton_mojo_max_link_capture();
  assert(capture && !capture->failure && capture->count);
  kamerton_mojo_max_link_release(capture);
  return NULL;
}

static void check_small_stack_and_nonregular_path(void) {
  pthread_attr_t attributes;
  pthread_t thread = 0;
  assert(!pthread_attr_init(&attributes));
  /* derived: 32KiB thread stack verifies bounded stack usage; not a GPU bound.
   */
  assert(!pthread_attr_setstacksize(&attributes, 32768));
  assert(!pthread_create(&thread, &attributes, capture_on_small_stack, NULL));
  assert(!pthread_join(thread, NULL));
  assert(!pthread_attr_destroy(&attributes));
  const char *scratch = getenv("TMPDIR");
  char path[512];
  int written =
      snprintf(path, sizeof(path), "%s/mojo-link-fifo-control-XXXXXX",
               (scratch && scratch[0] != '\0') ? scratch : "build/mojo");
  assert(written > 0 && (size_t)written < sizeof(path));
  int fd = mkstemp(path);
  assert(fd >= 0);
  close(fd);
  assert(!unlink(path) && !mkfifo(path, 0600));
  assert(max_link_transport_open_regular_path(path) == -1);
  assert(!unlink(path));
}

int main(void) {
  check_bounded_maps_numbers();
  check_exact_content_and_bounded_read_refusals();
  check_same_inode_namespace_content_confusion();
  check_missing_executable_and_writable_code_refusals();
  check_text_relocation_refusals();
  check_intervening_same_extent_file_write();
  check_headers_and_nonempty_missing_executable();
  check_snapshot_inode_and_asymmetric_selectors();
  check_small_stack_and_nonregular_path();
  void *handle = kamerton_mojo_max_link_capture();
  assert(handle);
  assert(kamerton_mojo_max_link_word(1, handle, 0) == 0);
  int64_t count = kamerton_mojo_max_link_word(0, handle, 0);
  assert(count > 0 && count <= max_link_images);
  for (uint32_t index = 0; index < (uint32_t)count; ++index) {
    check_image(handle, index);
  }
  check_path_and_snapshot_guard_refusals(handle);
  check_inode_refusal(handle);
  assert(kamerton_mojo_max_link_open(handle, (uint32_t)count) == -1);
  kamerton_mojo_max_link_release(handle);
  puts("PASS actual host-PID loaded file/inode/fd binding; "
       "mismatch/virtual/refusal controls");
}
