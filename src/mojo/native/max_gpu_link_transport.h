/* Runner-owned loaded-image link census declarations. */
#ifndef KAMERTON_MAX_GPU_LINK_TRANSPORT_H
#define KAMERTON_MAX_GPU_LINK_TRANSPORT_H

#include <limits.h>
#include <stdint.h>
#include <sys/types.h>
#include <time.h>

/* contract: bounded loader census/ELF metadata admission, not hardware facts.
 * Increasing these bounds expands capture resource admission, not code meaning.
 */
enum { max_link_images = 64, max_link_segments = 64 };
/* contract: private word transport columns; mirror the named Mojo selectors.
 * Changing these values changes the internal transport ABI, not GPU facts. */
enum {
  max_link_load_count = 4,
  max_link_filesystem = 5,
  max_link_file_major = 6,
  max_link_file_minor = 7,
  max_link_mapped_major = 8,
  max_link_mapped_minor = 9,
  max_link_executable_count = 10,
  max_link_segment_base = 32,
  max_link_segment_stride = 3,
};
typedef struct {
  uint64_t offset;
  uint64_t size;
  uint32_t flags;
} MaxLinkSegment;
typedef struct {
  char path[PATH_MAX];
  dev_t device;
  ino_t inode;
  off_t size;
  int virtual_system_image;
  uint8_t *virtual_bytes;
  int descriptor;
  struct timespec modified;
  struct timespec changed;
  uint64_t filesystem_type;
  uint64_t mapped_devices[2];
  uint32_t segment_count;
  uint32_t executable_count;
  MaxLinkSegment segments[max_link_segments];
} MaxLinkImage;
typedef struct {
  uint32_t count;
  const char *failure;
  MaxLinkImage images[max_link_images];
} MaxLinkCapture;

typedef struct {
  int base;
  uint64_t limit;
} MapNumberSpec;

typedef struct {
  uint64_t addresses[2];
  uint64_t devices[2];
  uint64_t inode;
} MapIdentity;

/* Private parser seam used by the production loaded-PID transport and controls.
 */
int max_link_transport_parse_map_identity(char *line, MapIdentity *identity)
    __attribute__((visibility("hidden")));
int max_link_transport_snapshot_file(MaxLinkImage *image,
                                     const MapIdentity *observed)
    __attribute__((visibility("hidden")));
int max_link_transport_open_regular_path(const char *path)
    __attribute__((visibility("hidden")));

void *kamerton_mojo_max_link_capture(void);
int64_t kamerton_mojo_max_link_word(uint32_t field, void *handle,
                                    uint32_t index);
int64_t kamerton_mojo_max_link_bytes(void *handle, uint32_t field,
                                     uint32_t index, uint8_t *bytes,
                                     uint64_t capacity);
int32_t kamerton_mojo_max_link_open(void *handle, uint32_t index);
int32_t kamerton_mojo_max_link_fd_matches(void *handle, uint32_t index,
                                          int32_t fd);
int64_t kamerton_mojo_max_link_virtual_bytes(void *handle, uint32_t index,
                                             uint8_t *bytes, uint64_t capacity);
void kamerton_mojo_max_link_release(void *handle);

#endif
