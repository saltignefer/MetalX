#ifndef VM_GPU_CLOCK_H
#define VM_GPU_CLOCK_H

#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define DC_CAP 262144

typedef struct {
  uint64_t type, token, wall, mono, a, b, c, d;
} DCEvent;

typedef struct {
  _Atomic uint64_t used;
  uint64_t cap;
  DCEvent events[DC_CAP];
} DCFile;

_Static_assert(sizeof(DCEvent) == 64, "clock event layout");
_Static_assert(offsetof(DCFile, events) == 16, "clock file header layout");

static DCFile *dc_file;
static _Atomic uint64_t dc_serial;
static _Atomic uint64_t dc_present_index;

static inline bool vm_gpu_clock_on(void) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    const char *path = getenv("VICTORY_GPU_CLOCK_FILE");
    if (!path || !*path) return;
    int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, sizeof(DCFile)) == 0) {
      void *mapping = mmap(NULL, sizeof(DCFile), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (mapping != MAP_FAILED) {
        DCFile *file = mapping;
        file->cap = DC_CAP;
        dc_file = file;
      }
    }
    close(fd);
  });
  return dc_file != NULL;
}

static inline uint64_t dc_ns(double seconds) {
  return seconds > 0.0 && seconds < (double)UINT64_MAX / 1e9 ? (uint64_t)(seconds * 1e9) : 0;
}

static void dc_event(uint64_t type, uint64_t token, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  uint64_t i = atomic_fetch_add_explicit(&dc_file->used, 1, memory_order_relaxed);
  if (i >= dc_file->cap) return;
  dc_file->events[i] = (DCEvent){type, token, clock_gettime_nsec_np(CLOCK_REALTIME),
                                dc_ns(CACurrentMediaTime()), a, b, c, d};
}

static inline void vm_gpu_clock_commit(id<MTLCommandBuffer> cb) {
  if (!vm_gpu_clock_on() || !cb) return;
  uint64_t serial = atomic_fetch_add_explicit(&dc_serial, 1, memory_order_relaxed) + 1;
  dc_event(1, serial, (uintptr_t)cb, (uintptr_t)cb.commandQueue, 0, 0);
  [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
    dc_event(2, serial, dc_ns(done.GPUStartTime), dc_ns(done.GPUEndTime), done.status, (uintptr_t)done);
  }];
}

static inline void vm_gpu_clock_present(id<MTLCommandBuffer> cb, id<MTLDrawable> drawable) {
  if (!vm_gpu_clock_on() || !cb || !drawable) return;
  NSString *label = cb.label;
  uint64_t frame = [label hasPrefix:@"vmdisplay "] ? strtoull(label.UTF8String + 10, NULL, 10) :
    (UINT64_C(1) << 62) | (atomic_fetch_add_explicit(&dc_present_index, 1, memory_order_relaxed) + 1);
  dc_event(6, frame, (uintptr_t)cb, (uintptr_t)drawable, 0, 0);
  [drawable addPresentedHandler:^(id<MTLDrawable> shown) {
    dc_event(3, frame, dc_ns(shown.presentedTime), shown.drawableID, (uintptr_t)shown, 0);
  }];
}

#endif
