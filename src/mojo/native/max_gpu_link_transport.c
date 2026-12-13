/* MAX compiled-route evidence transport only; no numerical/device API calls.
 * Bind actual current-PID loaded file identities, not filenames as
 * capabilities. Mojo owns emitted-code/link qualification and all predicate
 * decisions. */
#include "max_gpu_link_transport.h"
#include "max_gpu_link_image_read.h"
#include "max_gpu_transport_bytes.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#include <unistd.h>

typedef ElfW(Phdr) MaxLinkProgramHeader;

static int parse_map_number(const char *text, const MapNumberSpec *spec,
                            uint64_t *value) {
  if (!text || !isxdigit((unsigned char)text[0])) {
    return 0;
  }
  char *end = NULL;
  errno = 0;
  uintmax_t parsed = strtoumax(text, &end, spec->base);
  if (errno || end == text || *end || parsed > spec->limit) {
    return 0;
  }
  *value = (uint64_t)parsed;
  return 1;
}

static int parse_map_pair(char *text, char separator, const MapNumberSpec *spec,
                          uint64_t values[2]) {
  if (!text) {
    return 0;
  }
  char *division = strchr(text, separator);
  if (!division) {
    return 0;
  }
  *division = '\0';
  return parse_map_number(text, spec, &values[0]) &&
         parse_map_number(division + 1, spec, &values[1]);
}

int max_link_transport_parse_map_identity(char *line, MapIdentity *identity) {
  char *state = NULL;
  char *fields[5] = {0};
  for (size_t index = 0; index < 5; ++index) {
    fields[index] = strtok_r(index == 0 ? line : NULL, " \t\n", &state);
    if (!fields[index]) {
      return 0;
    }
  }
  const MapNumberSpec address = {16, UINTPTR_MAX};
  const MapNumberSpec device = {16, UINT_MAX};
  const MapNumberSpec inode = {10, UINT64_MAX};
  uint64_t offset = 0;
  if (strlen(fields[1]) != 4 ||
      !parse_map_pair(fields[0], '-', &address, identity->addresses) ||
      !parse_map_number(fields[2], &address, &offset) ||
      !parse_map_pair(fields[3], ':', &device, identity->devices) ||
      !parse_map_number(fields[4], &inode, &identity->inode)) {
    return 0;
  }
  return identity->addresses[0] < identity->addresses[1];
}

static int find_mapped_file(uintptr_t address, MapIdentity *observed) {
  FILE *maps = fopen("/proc/self/maps", "re");
  if (!maps) {
    return 0;
  }
  char *line = NULL;
  size_t capacity = 0;
  int match = 0;
  while (getline(&line, &capacity, maps) >= 0) {
    MapIdentity mapping = {0};
    if (!max_link_transport_parse_map_identity(line, &mapping)) {
      continue;
    }
    if (address < mapping.addresses[0] || address >= mapping.addresses[1]) {
      continue;
    }
    *observed = mapping;
    match = 1;
    break;
  }
  free(line);
  if (fclose(maps)) {
    return 0;
  }
  return match;
}

static const MaxLinkProgramHeader *
virtual_readable_load(const struct dl_phdr_info *information,
                      MaxLinkCapture *capture) {
  const ElfW(Phdr) *load = NULL;
  for (ElfW(Half) index = 0; index < information->dlpi_phnum; ++index) {
    const ElfW(Phdr) *header = &information->dlpi_phdr[index];
    if (header->p_type != PT_LOAD) {
      continue;
    }
    if (load || !(header->p_flags & (ElfW(Word))PF_R) || !header->p_memsz ||
        header->p_memsz > 128UL * 1024UL) {
      capture->failure = "max_virtual_link_load_extent_unavailable";
      return NULL;
    }
    load = header;
  }
  if (!load) {
    capture->failure = "max_virtual_link_load_unavailable";
  }
  return load;
}

static int capture_virtual_image(const struct dl_phdr_info *information,
                                 MaxLinkCapture *capture) {
  /* Retain actual readable bytes, never use the loader name as code identity.
   */
  const ElfW(Phdr) *load = virtual_readable_load(information, capture);
  if (!load) {
    return 1;
  }
  MaxLinkImage *image = &capture->images[capture->count];
  Dl_info identity = {0};
  if (!dladdr(information->dlpi_phdr, &identity) || !identity.dli_fbase ||
      (uintptr_t)identity.dli_fbase != information->dlpi_addr) {
    capture->failure = "max_virtual_link_base_unavailable";
    return 1;
  }
  image->virtual_bytes = malloc((size_t)load->p_memsz);
  if (!image->virtual_bytes) {
    capture->failure = "max_virtual_link_capture_allocation_failed";
    return 1;
  }
  const uint8_t *base = identity.dli_fbase;
  memcpy(image->virtual_bytes, base + load->p_vaddr, (size_t)load->p_memsz);
  image->size = (off_t)load->p_memsz;
  image->virtual_system_image = 1;
  image->descriptor = -1;
  strcpy(image->path, information->dlpi_name);
  ++capture->count;
  return 0;
}

int max_link_transport_open_regular_path(const char *path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  struct stat identity;
  if (fd >= 0 && (fstat(fd, &identity) || !S_ISREG(identity.st_mode))) {
    close(fd);
    return -1;
  }
  return fd;
}

static int open_kernel_mapped_file(MaxLinkImage *image,
                                   const MapIdentity *observed) {
  char kernel_path[PATH_MAX];
  int count = snprintf(kernel_path, sizeof(kernel_path),
                       "/proc/self/map_files/%" PRIx64 "-%" PRIx64,
                       observed->addresses[0], observed->addresses[1]);
  ssize_t length = readlink(kernel_path, image->path, sizeof(image->path));
  if (count < 0 || (size_t)count >= sizeof(kernel_path) || length <= 0 ||
      (size_t)length >= sizeof(image->path)) {
    return -1;
  }
  image->path[length] = '\0';
  /* O_NONBLOCK prevents a substituted FIFO from hanging before fstat rejects
   * it. O_NOFOLLOW guards only the final component, not every ancestor. */
  return max_link_transport_open_regular_path(image->path);
}

static int file_identity_matches(const MaxLinkImage *image,
                                 const struct stat *current) {
  return S_ISREG(current->st_mode) && current->st_dev == image->device &&
         current->st_ino == image->inode && current->st_size == image->size &&
         current->st_mtim.tv_sec == image->modified.tv_sec &&
         current->st_mtim.tv_nsec == image->modified.tv_nsec &&
         current->st_ctim.tv_sec == image->changed.tv_sec &&
         current->st_ctim.tv_nsec == image->changed.tv_nsec;
}

static int current_link_file_matches(const MaxLinkImage *image, int fd) {
  struct stat descriptor;
  struct stat path;
  return fd >= 0 && !fstat(fd, &descriptor) && !stat(image->path, &path) &&
         file_identity_matches(image, &descriptor) &&
         file_identity_matches(image, &path);
}

int max_link_transport_snapshot_file(MaxLinkImage *image,
                                     const MapIdentity *observed) {
  struct stat identity;
  struct statfs filesystem;
  if (fstat(image->descriptor, &identity) || !S_ISREG(identity.st_mode) ||
      identity.st_size < 0 || fstatfs(image->descriptor, &filesystem)) {
    return 0;
  }
  image->device = identity.st_dev;
  image->inode = identity.st_ino;
  image->size = identity.st_size;
  image->modified = identity.st_mtim;
  image->changed = identity.st_ctim;
  image->filesystem_type = (uint32_t)filesystem.f_type;
  image->mapped_devices[0] = observed->devices[0];
  image->mapped_devices[1] = observed->devices[1];
  return observed->inode == (uint64_t)identity.st_ino &&
         current_link_file_matches(image, image->descriptor);
}

static int capture_regular_image(const struct dl_phdr_info *information,
                                 MaxLinkCapture *capture) {
  MaxLinkImage *image = &capture->images[capture->count];
  uintptr_t mapped = 0;
  for (ElfW(Half) index = 0; index < information->dlpi_phnum; ++index) {
    const ElfW(Phdr) *header = &information->dlpi_phdr[index];
    if (header->p_type == PT_LOAD) {
      mapped = information->dlpi_addr + header->p_vaddr;
      break;
    }
  }
  MapIdentity observed = {0};
  if (!mapped || !find_mapped_file(mapped, &observed)) {
    capture->failure = "max_loaded_link_mapping_unavailable";
    return 1;
  }
  image->descriptor = open_kernel_mapped_file(image, &observed);
  if (image->descriptor < 0) {
    capture->failure = "max_loaded_link_kernel_path_or_fd_unavailable";
    return 1;
  }
  if (!max_link_transport_snapshot_file(image, &observed) ||
      !authenticate_image_segments(information, image) ||
      !current_link_file_matches(image, image->descriptor)) {
    close(image->descriptor);
    capture->failure = "max_loaded_link_file_or_immutable_segment_changed";
    return 1;
  }
  ++capture->count;
  return 0;
}

static int capture_loaded_image(struct dl_phdr_info *information, size_t size,
                                void *opaque) {
  (void)size;
  MaxLinkCapture *capture = opaque;
  /* Running application uses the existing /proc/self/exe port. */
  if (!information->dlpi_name || !information->dlpi_name[0]) {
    return 0;
  }
  if (capture->count == max_link_images) {
    capture->failure = "max_loaded_link_image_bound";
    return 1;
  }
  if (!strcmp(information->dlpi_name, "linux-vdso.so.1")) {
    return capture_virtual_image(information, capture);
  }
  return capture_regular_image(information, capture);
}

extern void *kamerton_mojo_max_link_capture(void) {
  MaxLinkCapture *capture = calloc(1, sizeof(*capture));
  if (!capture) {
    return 0;
  }
  if (dl_iterate_phdr(capture_loaded_image, capture) && !capture->failure) {
    capture->failure = "max_loaded_link_enumeration_failed";
  }
  return capture;
}

static int64_t image_authentication_word(const MaxLinkImage *image,
                                         uint32_t field) {
  /* contract: seven private observed metadata columns follow the original four
   * selectors. Segment columns start at32, three words per bounded PT_LOAD.
   * These are C transport selectors, not public IDs or hardware parameters. */
  const uint64_t facts[] = {
      [max_link_load_count] = image->segment_count,
      [max_link_filesystem] = image->filesystem_type,
      [max_link_file_major] = major(image->device),
      [max_link_file_minor] = minor(image->device),
      [max_link_mapped_major] = image->mapped_devices[0],
      [max_link_mapped_minor] = image->mapped_devices[1],
      [max_link_executable_count] = image->executable_count,
  };
  if (field >= max_link_load_count && field <= max_link_executable_count) {
    return (int64_t)facts[field];
  }
  if (field < max_link_segment_base ||
      (field - max_link_segment_base) / max_link_segment_stride >=
          image->segment_count) {
    return -1;
  }
  const MaxLinkSegment *segment =
      &image->segments[(field - max_link_segment_base) /
                       max_link_segment_stride];
  const uint64_t words[] = {segment->offset, segment->size, segment->flags};
  return (
      int64_t)words[(field - max_link_segment_base) % max_link_segment_stride];
}

extern int64_t kamerton_mojo_max_link_word(uint32_t field, void *handle,
                                           uint32_t index) {
  const MaxLinkCapture *capture = handle;
  if (!capture) {
    return -1;
  }
  if (field == 0) {
    return capture->count;
  }
  if (field == 1) {
    return capture->failure != NULL;
  }
  if (index >= capture->count) {
    return -1;
  }
  if (field == 2) {
    return capture->images[index].virtual_system_image;
  }
  if (field == 3) {
    return capture->images[index].size;
  }
  return image_authentication_word(&capture->images[index], field);
}

extern int64_t kamerton_mojo_max_link_bytes(void *handle, uint32_t field,
                                            uint32_t index, uint8_t *bytes,
                                            uint64_t capacity) {
  const MaxLinkCapture *capture = handle;
  if (!capture) {
    return -1;
  }
  const char *value = NULL;
  if (field == 0 && index < capture->count) {
    value = capture->images[index].path;
  } else if (field == 1) {
    value = capture->failure ? capture->failure : "";
  } else {
    return -1;
  }
  return copy_transport_c_string(value, bytes, capacity);
}

extern int32_t kamerton_mojo_max_link_open(void *handle, uint32_t index) {
  const MaxLinkCapture *capture = handle;
  if (!capture || capture->failure || index >= capture->count) {
    return -1;
  }
  const MaxLinkImage *image = &capture->images[index];
  if (image->virtual_system_image) {
    return -1;
  }
  if (!current_link_file_matches(image, image->descriptor)) {
    return -1;
  }
  /* Linux proc-fd reopen preserves the pinned backing file but creates an
   * independent open-file description at offset zero. dup would share offset
   * state and make a second complete snapshot incorrectly begin at EOF. */
  char held_path[64];
  int length = snprintf(held_path, sizeof(held_path), "/proc/self/fd/%d",
                        image->descriptor);
  if (length < 0 || (size_t)length >= sizeof(held_path)) {
    return -1;
  }
  int fd = open(held_path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) {
    return -1;
  }
  if (!current_link_file_matches(image, fd)) {
    close(fd);
    return -1;
  }
  return fd;
}

extern int32_t kamerton_mojo_max_link_fd_matches(void *handle, uint32_t index,
                                                 int32_t fd) {
  const MaxLinkCapture *capture = handle;
  if (!capture || capture->failure || index >= capture->count || fd < 0) {
    return 0;
  }
  const MaxLinkImage *image = &capture->images[index];
  return !image->virtual_system_image && current_link_file_matches(image, fd);
}

extern int64_t kamerton_mojo_max_link_virtual_bytes(void *handle,
                                                    uint32_t index,
                                                    uint8_t *bytes,
                                                    uint64_t capacity) {
  const MaxLinkCapture *capture = handle;
  if (!capture || capture->failure || index >= capture->count) {
    return -1;
  }
  const MaxLinkImage *image = &capture->images[index];
  if (!image->virtual_system_image || !image->virtual_bytes ||
      image->size < 0 || (uint64_t)image->size > capacity) {
    return -1;
  }
  memcpy(bytes, image->virtual_bytes, (size_t)image->size);
  return image->size;
}

extern void kamerton_mojo_max_link_release(void *handle) {
  MaxLinkCapture *capture = handle;
  if (!capture) {
    return;
  }
  for (uint32_t index = 0; index < capture->count; ++index) {
    free(capture->images[index].virtual_bytes);
    if (capture->images[index].descriptor >= 0) {
      close(capture->images[index].descriptor);
    }
  }
  free(capture);
}
