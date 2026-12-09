#include "../src/unix/frame_profile_top.h"
#include <assert.h>
#include <string.h>

int main(void) {
  struct vm_top_cb top[VM_TOP_CBS] = {0};
  uint64_t ms = 1000000ull;
  vm_top_cb_note(top, 9 * ms, 2 * ms, "enc=9 xlat=0 events=2 head=c:abc");
  vm_top_cb_note(top, 7 * ms, ms, NULL);
  vm_top_cb_note(top, 10 * ms, 3 * ms, "largest");
  vm_top_cb_note(top, 6 * ms, 0, "sixth");
  vm_top_cb_note(top, 8 * ms, 0, "eight");
  vm_top_cb_note(top, 12 * ms, 0, "new largest");
  vm_top_cb_note(top, 1 * ms, 0, "too small");
  const uint64_t expected[] = {12, 10, 9, 8, 7};
  for (size_t i = 0; i < VM_TOP_CBS; ++i)
    assert(top[i].exec_ns == expected[i] * ms);
  assert(top[2].queue_ns == 2 * ms);
  assert(strcmp(top[4].label, "<unlabeled>") == 0);
  FILE *f = tmpfile();
  assert(f);
  vm_top_cb_print(f, top);
  rewind(f);
  char line[512];
  assert(fgets(line, sizeof(line), f));
  assert(strcmp(line, "[vm-topcb] gpu_ms=12.000 queue_ms=0.000 new largest\n") == 0);
  assert(fgets(line, sizeof(line), f));
  assert(fgets(line, sizeof(line), f));
  assert(strcmp(line, "[vm-topcb] gpu_ms=9.000 queue_ms=2.000 enc=9 xlat=0 events=2 head=c:abc\n") == 0);
  assert(fgets(line, sizeof(line), f));
  assert(fgets(line, sizeof(line), f));
  assert(!fgets(line, sizeof(line), f));
  fclose(f);
  memset(top, 0, sizeof(top));
  vm_top_cb_note(top, 4 * ms, 0, "below threshold");
  f = tmpfile();
  assert(f);
  vm_top_cb_print(f, top);
  assert(ftell(f) == 0);
  fclose(f);
}
