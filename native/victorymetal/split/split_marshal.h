/* split bridge: marshalling of unixlib params into one relocatable message
 * (split_proto.h struct sb_msg). The proxy writes (sbw_*), the daemon
 * relocates (sb_msg_relocate) and runs the same unix function on its copy. */
#pragma once
#include "split_proto.h"
#include <stdbool.h>

/* Proxy-side shadow of a pointer fix: where the bytes came from, so a sync
 * reply can be copied back and the client's own pointers restored. */
struct sb_shadow {
  void *client_blob;
  void *client_field; /* NULL: the field is not in client memory */
  uint64_t orig;
};

struct sb_hshadow {
  void *client_field;
  uint64_t orig;
};

typedef struct sb_w {
  uint8_t *buf;
  uint32_t len, cap;
  struct sb_fix *fix;
  struct sb_shadow *sh;
  uint32_t nfix, capfix;
  struct sb_hfix *hfix;
  struct sb_hshadow *hsh;
  uint32_t nhfix, caphfix;
  void *client_params;
  uint32_t params_off, params_len;
  uint32_t client_in_chain; /* P1-2 violations seen by sbw_chain/sbw_pass_info */
  uint32_t client_in_params;
  int oom;
  int finished;
  int copied; /* sync reply copied back: OUT handles reached the client */
  uint64_t reply_aux[4]; /* sync reply: the header aux[] the daemon answered (0 when no reply) */
} sb_w;

void sbw_reset(sb_w *w, uint32_t op, void *params, uint32_t params_len);
void sbw_free(sb_w *w);
static inline uint32_t
sbw_pf(const sb_w *w, size_t off) {
  return w->params_off + (uint32_t)off;
}
static inline struct sb_msg *
sbw_msg(sb_w *w) {
  return (struct sb_msg *)w->buf;
}
/* Copies len bytes as a new 16-aligned blob (NULL src: zero-filled);
 * returns its offset. */
uint32_t sbw_blob(sb_w *w, const void *src, uint32_t len);
/* The pointer field at field_off (in the message) points to a copy of
 * client_ptr[0..len) (SB_OUT: a zeroed blob; the client bytes are not
 * read, only written back). client_field: the field's address in client memory
 * (for restoring it after a copy-back), or NULL. NULL client_ptr: no fix. */
uint32_t sbw_ptr(sb_w *w, uint32_t field_off, const void *client_ptr, uint32_t len, uint32_t dir, void *client_field);
/* NUL-terminated string (bytes + NUL). */
uint32_t sbw_cstr(sb_w *w, uint32_t field_off, const char *s, void *client_field);
void sbw_handle(sb_w *w, uint32_t field_off, uint32_t kind, void *client_field);

enum sb_chain_kind { SB_CHAIN_KIND_BLIT = 0, SB_CHAIN_KIND_COMPUTE = 1, SB_CHAIN_KIND_RENDER = 2 };
/* Deep-copies a wmtcmd chain (P2-4); the field at head_field_off points at
 * the first node. Counts client handles in node handle fields (P1-2).
 * Returns the node count, or -1 on an unknown command type. */
int sbw_chain(sb_w *w, int kind, uint32_t head_field_off, const void *head);
/* WMTRenderPassInfo: deep copy + client-handle check of its textures. */
uint32_t sbw_pass_info(sb_w *w, uint32_t field_off, const void *info);
/* Appends fix/hfix arrays and fills the header. */
struct sb_msg *sbw_finish(sb_w *w);
/* Sync reply: copies params and OUT blobs back to client memory and
 * restores the client's pointer and client-handle fields. */
void sbw_copyback(sb_w *w, const struct sb_msg *reply);

/* Daemon side: bounds-checks and rewrites every pointer field to point into
 * the message itself. 0 on success. */
int sb_msg_relocate(struct sb_msg *m, uint32_t avail);
static inline void *
sb_msg_params(struct sb_msg *m) {
  return (uint8_t *)m + m->params;
}
static inline struct sb_hfix *
sb_msg_hfix(struct sb_msg *m) {
  return (struct sb_hfix *)((uint8_t *)m + m->hfix_off);
}

/* Self-test hooks. */
int sb_chain_type_count(int kind);
int sb_chain_type_known(int kind, uint16_t type, uint32_t *size);
