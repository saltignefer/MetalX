/* victorymetal: PE side of the opt-in frame profile (frame_profile.h). */
#include "wineunixlib.h"
#include "frame_profile.h"

static uint64_t unix_calls;
static uint64_t unix_calls_by_code[VM_UNIX_CALL_CODES];
static int installing;
static int enabled;
static NTSTATUS(WINAPI *forward)(unixlib_handle_t, unsigned int, void *);

/* Installed over __wine_unix_call_dispatcher once profiling is on, so every
 * thunk in this DLL is counted without touching the thunks themselves. */
static NTSTATUS WINAPI
counting_dispatcher(unixlib_handle_t handle, unsigned int code, void *args) {
  __atomic_fetch_add(&unix_calls, 1, __ATOMIC_RELAXED);
  if (code < VM_UNIX_CALL_CODES)
    __atomic_fetch_add(&unix_calls_by_code[code], 1, __ATOMIC_RELAXED);
  return forward(handle, code, args);
}

int32_t
VM_FrameProfileEnable(void) {
  int32_t accepted = 0;
  /* The first call also replaces the lazy unix_call_init dispatcher, which
   * must happen before ours goes in or it would overwrite it. */
  if (WINE_UNIX_CALL(VM_UNIX_FRAME_PROFILE_ENABLE, &accepted) || !accepted)
    return 0;
  int expected = 0;
  if (__atomic_compare_exchange_n(&installing, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    forward = __wine_unix_call_dispatcher;
    __atomic_store_n(&__wine_unix_call_dispatcher, counting_dispatcher, __ATOMIC_RELEASE);
    __atomic_store_n(&enabled, 1, __ATOMIC_RELEASE);
  }
  return 1;
}

int32_t
VM_TakeGpuTimingStats(struct vm_frame_profile_stats *out) {
  if (!__atomic_load_n(&enabled, __ATOMIC_ACQUIRE))
    return 0;
  uint64_t calls = __atomic_exchange_n(&unix_calls, 0, __ATOMIC_RELAXED);
  /* Not through the counting dispatcher: the take is not title work. */
  if (forward(__wine_unixlib_handle, VM_UNIX_FRAME_PROFILE_TAKE, out))
    return 0;
  out->unix_calls = calls;
  return 1;
}

uint32_t
VM_TakeUnixCallHistogram(uint64_t *counts, uint32_t capacity) {
  if (!__atomic_load_n(&enabled, __ATOMIC_ACQUIRE))
    return 0;
  uint32_t codes = capacity < VM_UNIX_CALL_CODES ? capacity : VM_UNIX_CALL_CODES;
  for (uint32_t code = 0; code < codes; code++)
    counts[code] = __atomic_exchange_n(&unix_calls_by_code[code], 0, __ATOMIC_RELAXED);
  return codes;
}
