/* split bridge: message writer (proxy), relocation (daemon), chain deep copy.
 * Compiled into victorymetal.so (x86_64), victorymetal-daemon (arm64) and the
 * self-test. */
#include "split_marshal.h"
#include "winemetal.h"
#include <stdlib.h>
#include <string.h>

static int
sbw_grow(sb_w *w, uint32_t need) {
  if (w->oom)
    return 0;
  if (need <= w->cap)
    return 1;
  uint32_t cap = w->cap ? w->cap : 4096;
  while (cap < need)
    cap *= 2;
  uint8_t *b = realloc(w->buf, cap);
  if (!b) {
    w->oom = 1;
    return 0;
  }
  w->buf = b;
  w->cap = cap;
  return 1;
}

void
sbw_reset(sb_w *w, uint32_t op, void *params, uint32_t params_len) {
  w->len = sizeof(struct sb_msg);
  w->nfix = w->nhfix = 0;
  w->client_in_chain = w->client_in_params = 0;
  w->oom = 0;
  w->finished = 0;
  w->copied = 0;
  sbw_grow(w, 1024);
  if (w->oom)
    return;
  memset(w->buf, 0, sizeof(struct sb_msg));
  sbw_msg(w)->op = op;
  w->client_params = params;
  w->params_len = params_len;
  w->params_off = sbw_blob(w, params, params_len);
}

void
sbw_free(sb_w *w) {
  free(w->buf);
  free(w->fix);
  free(w->sh);
  free(w->hfix);
  free(w->hsh);
  memset(w, 0, sizeof *w);
}

uint32_t
sbw_blob(sb_w *w, const void *src, uint32_t len) {
  uint32_t off = (uint32_t)sb_align16(w->len);
  if (!sbw_grow(w, off + len + 16))
    return 0;
  memset(w->buf + w->len, 0, off - w->len);
  if (len && src)
    memcpy(w->buf + off, src, len);
  else if (len)
    memset(w->buf + off, 0, len);
  w->len = off + len;
  return off;
}

static int
sbw_fix_push(sb_w *w, uint32_t field_off, uint32_t blob_off, uint32_t len, uint32_t dir, void *client_blob,
             void *client_field, uint64_t orig) {
  if (w->nfix == w->capfix) {
    uint32_t cap = w->capfix ? w->capfix * 2 : 32;
    struct sb_fix *f = realloc(w->fix, cap * sizeof *f);
    struct sb_shadow *s = realloc(w->sh, cap * sizeof *s);
    if (f)
      w->fix = f;
    if (s)
      w->sh = s;
    if (!f || !s) {
      w->oom = 1;
      return 0;
    }
    w->capfix = cap;
  }
  w->fix[w->nfix] = (struct sb_fix){field_off, blob_off, len, dir};
  w->sh[w->nfix] = (struct sb_shadow){client_blob, client_field, orig};
  w->nfix++;
  return 1;
}

uint32_t
sbw_ptr(sb_w *w, uint32_t field_off, const void *client_ptr, uint32_t len, uint32_t dir, void *client_field) {
  if (!client_ptr || w->oom)
    return 0;
  uint32_t off = sbw_blob(w, dir == SB_OUT ? NULL : client_ptr, len);
  if (w->oom)
    return 0;
  sbw_fix_push(w, field_off, off, len, dir, (void *)client_ptr, client_field, (uint64_t)(uintptr_t)client_ptr);
  return off;
}

uint32_t
sbw_cstr(sb_w *w, uint32_t field_off, const char *s, void *client_field) {
  if (!s)
    return 0;
  return sbw_ptr(w, field_off, s, (uint32_t)strlen(s) + 1, SB_IN, client_field);
}

void
sbw_handle(sb_w *w, uint32_t field_off, uint32_t kind, void *client_field) {
  if (w->oom)
    return;
  if (w->nhfix == w->caphfix) {
    uint32_t cap = w->caphfix ? w->caphfix * 2 : 16;
    struct sb_hfix *f = realloc(w->hfix, cap * sizeof *f);
    struct sb_hshadow *s = realloc(w->hsh, cap * sizeof *s);
    if (f)
      w->hfix = f;
    if (s)
      w->hsh = s;
    if (!f || !s) {
      w->oom = 1;
      return;
    }
    w->caphfix = cap;
  }
  uint64_t v;
  memcpy(&v, w->buf + field_off, 8);
  if (kind == SB_H_IN && SB_IS_CLIENT(v))
    w->client_in_params++;
  w->hfix[w->nhfix] = (struct sb_hfix){field_off, kind};
  w->hsh[w->nhfix] = (struct sb_hshadow){client_field, v};
  w->nhfix++;
}

/* ------------------------------------------------------------ chains */

struct sb_chain_ctx {
  sb_w *w;
};

static inline void
sb_chain_handle(struct sb_chain_ctx *c, uint64_t v) {
  /* P1-2: a client handle (bit 63) or a proxy token (bit 62) inside a chain
   * would be dereferenced as a daemon pointer. Fences come from the daemon
   * pool, so this must never fire. */
  if (v & (SB_CLIENT_BIT | SB_LOCAL_BIT))
    c->w->client_in_chain++;
}

static inline void
sb_chain_ptr(struct sb_chain_ctx *c, const void *p, uint64_t len, uint32_t field_off) {
  if (p && len)
    sbw_ptr(c->w, field_off, p, (uint32_t)len, SB_IN, NULL);
}

#define SB_ID(...) __VA_ARGS__
#define H(f) sb_chain_handle(c, (uint64_t)n->f);
#define P(f, lenexpr) sb_chain_ptr(c, n->f.ptr, (uint64_t)(lenexpr), off + (uint32_t)((const char *)&n->f - (const char *)n));
#define SB_WALK_FN(name, val, S, HS, PS)                                                                               \
  static void sb_walk_##name(struct sb_chain_ctx *c, const void *node, uint32_t off) {                                 \
    const struct S *n = node;                                                                                          \
    (void)n;                                                                                                           \
    (void)c;                                                                                                           \
    (void)off;                                                                                                         \
    SB_ID HS SB_ID PS                                                                                                  \
  }
#include "split_chain_gen.h"
SB_CHAIN_BLIT(SB_WALK_FN)
SB_CHAIN_COMPUTE(SB_WALK_FN)
SB_CHAIN_RENDER(SB_WALK_FN)
#undef P

struct sb_chain_type {
  uint16_t val;
  uint16_t size;
  void (*walk)(struct sb_chain_ctx *, const void *, uint32_t);
};
#define SB_TYPE_ROW(name, val, S, HS, PS) {val, sizeof(struct S), sb_walk_##name},
static const struct sb_chain_type sb_types_blit[] = {SB_CHAIN_BLIT(SB_TYPE_ROW)};
static const struct sb_chain_type sb_types_compute[] = {SB_CHAIN_COMPUTE(SB_TYPE_ROW)};
static const struct sb_chain_type sb_types_render[] = {SB_CHAIN_RENDER(SB_TYPE_ROW)};
static const struct {
  const struct sb_chain_type *t;
  unsigned n;
} sb_types[3] = {
    {sb_types_blit, sizeof sb_types_blit / sizeof sb_types_blit[0]},
    {sb_types_compute, sizeof sb_types_compute / sizeof sb_types_compute[0]},
    {sb_types_render, sizeof sb_types_render / sizeof sb_types_render[0]},
};

static const struct sb_chain_type *
sb_type(int kind, uint16_t type) {
  if (kind < 0 || kind > 2)
    return NULL;
  /* enum values are dense from 0 (checked by the self-test) */
  if (type < sb_types[kind].n && sb_types[kind].t[type].val == type)
    return &sb_types[kind].t[type];
  return NULL;
}

int
sb_chain_type_count(int kind) {
  return (int)sb_types[kind].n;
}

int
sb_chain_type_known(int kind, uint16_t type, uint32_t *size) {
  const struct sb_chain_type *t = sb_type(kind, type);
  if (t && size)
    *size = t->size;
  return t != NULL;
}

int
sbw_chain(sb_w *w, int kind, uint32_t head_field_off, const void *head) {
  struct sb_chain_ctx c = {w};
  uint32_t prev = head_field_off;
  int count = 0;
  for (const struct wmtcmd_base *n = head; n; n = n->next.ptr) {
    const struct sb_chain_type *t = sb_type(kind, n->type);
    if (!t)
      return -1;
    uint32_t off = sbw_blob(w, n, t->size);
    if (w->oom)
      return -1;
    sbw_fix_push(w, prev, off, t->size, SB_IN, (void *)n, NULL, 0);
    t->walk(&c, n, off); /* the client node: w->buf may move while walking */
    prev = off + (uint32_t)offsetof(struct wmtcmd_base, next);
    count++;
  }
  return count;
}

uint32_t
sbw_pass_info(sb_w *w, uint32_t field_off, const void *info) {
  if (!info)
    return 0;
  uint32_t off = sbw_ptr(w, field_off, info, sizeof(struct WMTRenderPassInfo), SB_IN, NULL);
  const struct WMTRenderPassInfo *n = info;
  struct sb_chain_ctx cc = {w}, *c = &cc;
  for (int i = 0; i < 8; i++) {
    H(colors[i].texture);
    H(colors[i].resolve_texture);
  }
  H(depth.texture);
  H(stencil.texture);
  H(visibility_buffer);
  return off;
}
#undef H

struct sb_msg *
sbw_finish(sb_w *w) {
  if (w->finished)
    return w->oom ? NULL : sbw_msg(w);
  w->finished = 1;
  uint32_t fo = (uint32_t)sb_align16(w->len);
  uint32_t ho = fo + w->nfix * (uint32_t)sizeof(struct sb_fix);
  uint32_t end = (uint32_t)sb_align16(ho + w->nhfix * (uint32_t)sizeof(struct sb_hfix));
  if (!sbw_grow(w, end))
    return NULL;
  memset(w->buf + w->len, 0, end - w->len);
  if (w->nfix)
    memcpy(w->buf + fo, w->fix, w->nfix * sizeof(struct sb_fix));
  if (w->nhfix)
    memcpy(w->buf + ho, w->hfix, w->nhfix * sizeof(struct sb_hfix));
  struct sb_msg *m = sbw_msg(w);
  m->bytes = end;
  m->params = w->params_off;
  m->params_len = w->params_len;
  m->nfix = w->nfix;
  m->fix_off = fo;
  m->nhfix = w->nhfix;
  m->hfix_off = ho;
  w->len = end;
  return m;
}

/* The client address of the 8-byte message field at off: in params, or in
 * a blob copied back (SB_OUT/SB_INOUT); NULL in an input-only blob (P2-7:
 * nothing there is restored, so a handle or pointer field inside one, e.g.
 * the geometry blobs of sel 166, costs no scan). outs[0..nouts) are the
 * copied-back fixes, found once per copy-back; outs NULL: every fix
 * 0..nouts is looked at (no memory for the list). */
static uint8_t *
sbw_client_addr(sb_w *w, uint32_t off, const uint32_t *outs, uint32_t nouts) {
  if (off >= w->params_off && off + 8 <= w->params_off + w->params_len)
    return (uint8_t *)w->client_params + (off - w->params_off);
  for (uint32_t k = 0; k < nouts; k++) {
    uint32_t i = outs ? outs[k] : k;
    const struct sb_fix *f = &w->fix[i];
    if ((f->dir & SB_OUT) && off >= f->blob_off && off + 8 <= f->blob_off + f->blob_len)
      return (uint8_t *)w->sh[i].client_blob + (off - f->blob_off);
  }
  return NULL;
}

/* At most this many copied-back blobs are searched from a stack list; a
 * message with more (none today) falls back to a heap one. */
#define SB_COPYBACK_OUTS 16u

void
sbw_copyback(sb_w *w, const struct sb_msg *reply) {
  const uint8_t *r = (const uint8_t *)reply;
  uint32_t outs_local[SB_COPYBACK_OUTS], *outs = outs_local, nouts = 0;
  for (uint32_t i = 0; i < w->nfix; i++)
    if ((w->fix[i].dir & SB_OUT) && w->fix[i].blob_len)
      nouts++;
  if (nouts > SB_COPYBACK_OUTS && !(outs = malloc(nouts * sizeof *outs)))
    outs = NULL;
  nouts = 0;
  if (w->params_len)
    memcpy(w->client_params, r + w->params_off, w->params_len);
  for (uint32_t i = 0; i < w->nfix; i++)
    if ((w->fix[i].dir & SB_OUT) && w->fix[i].blob_len) {
      memcpy(w->sh[i].client_blob, r + w->fix[i].blob_off, w->fix[i].blob_len);
      if (outs)
        outs[nouts++] = i;
    }
  if (!outs)
    nouts = w->nfix; /* no memory for the list: the full search, as before */
  /* the copies above carry daemon pointers in pointer fields: put the
   * client's back. Only fields in params or in a copied-back blob can be
   * in client memory: a fix or handle in an input-only blob is skipped
   * without a search (P2-7). */
  for (uint32_t i = 0; i < w->nfix; i++) {
    uint8_t *dst = sbw_client_addr(w, w->fix[i].field_off, outs, nouts);
    if (dst)
      memcpy(dst, &w->sh[i].orig, 8);
  }
  for (uint32_t i = 0; i < w->nhfix; i++) {
    if (w->hfix[i].kind != SB_H_IN)
      continue;
    uint8_t *dst = sbw_client_addr(w, w->hfix[i].field_off, outs, nouts);
    if (dst)
      memcpy(dst, &w->hsh[i].orig, 8);
  }
  if (outs && outs != outs_local)
    free(outs);
  w->copied = 1;
}

int
sb_msg_relocate(struct sb_msg *m, uint32_t avail) {
  if (m->bytes > avail || m->bytes < sizeof *m)
    return -1;
  uint64_t fend = (uint64_t)m->fix_off + (uint64_t)m->nfix * sizeof(struct sb_fix);
  uint64_t hend = (uint64_t)m->hfix_off + (uint64_t)m->nhfix * sizeof(struct sb_hfix);
  if (fend > m->bytes || hend > m->bytes || (uint64_t)m->params + m->params_len > m->bytes)
    return -2;
  uint8_t *b = (uint8_t *)m;
  const struct sb_fix *fix = (const void *)(b + m->fix_off);
  for (uint32_t i = 0; i < m->nfix; i++) {
    if ((uint64_t)fix[i].field_off + 8 > m->bytes || (uint64_t)fix[i].blob_off + fix[i].blob_len > m->bytes)
      return -3;
    uint64_t p = (uint64_t)(uintptr_t)(b + fix[i].blob_off);
    memcpy(b + fix[i].field_off, &p, 8);
  }
  const struct sb_hfix *h = (const void *)(b + m->hfix_off);
  for (uint32_t i = 0; i < m->nhfix; i++)
    if ((uint64_t)h[i].field_off + 8 > m->bytes)
      return -4;
  return 0;
}
