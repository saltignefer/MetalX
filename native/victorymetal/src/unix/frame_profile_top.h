#ifndef VM_FRAME_PROFILE_TOP_H
#define VM_FRAME_PROFILE_TOP_H

#include <stdint.h>
#include <stdio.h>

#define VM_TOP_CBS 5

struct vm_top_cb {
  uint64_t exec_ns, queue_ns;
  char label[224];
};

static inline void
vm_top_cb_note(struct vm_top_cb top[VM_TOP_CBS], uint64_t exec_ns, uint64_t queue_ns, const char *label) {
  for (size_t i = 0; i < VM_TOP_CBS; ++i) {
    if (exec_ns <= top[i].exec_ns)
      continue;
    for (size_t j = VM_TOP_CBS - 1; j > i; --j)
      top[j] = top[j - 1];
    top[i].exec_ns = exec_ns;
    top[i].queue_ns = queue_ns;
    snprintf(top[i].label, sizeof(top[i].label), "%s", label ? label : "<unlabeled>");
    return;
  }
}

static inline void
vm_top_cb_print(FILE *out, const struct vm_top_cb top[VM_TOP_CBS]) {
  for (size_t i = 0; i < VM_TOP_CBS; ++i) {
    if (top[i].exec_ns >= 5000000ull)
      fprintf(out, "[vm-topcb] gpu_ms=%.3f queue_ms=%.3f %s\n",
              top[i].exec_ns / 1e6, top[i].queue_ns / 1e6, top[i].label);
  }
}

#endif
