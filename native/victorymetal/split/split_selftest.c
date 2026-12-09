/* split bridge host self-test (no GPU, no daemon): run on x86_64 (Rosetta)
 * and arm64. Checks the selector table rows, the chain tables against
 * winemetal.h (every handle field is checked for client handles: r-opus
 * P1-2), and that a marshalled message relocates and copies back exactly.
 * The selector -> PE export -> production caller check is
 * split_inventory.py --check (selftest.sh runs both). */
#include "split_classes.h"
#include "split_marshal.h"
#include "winemetal.h"
#include "winemetal_thunks.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, ...)                                                                                                  \
  do {                                                                                                                 \
    if (!(c)) {                                                                                                        \
      fails++;                                                                                                         \
      printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                      \
      printf(__VA_ARGS__);                                                                                             \
      printf("\n");                                                                                                    \
    }                                                                                                                  \
  } while (0)

/* (c) table rows */
enum { ASYNC_RING, SYNC_BYPASS, SYNC_FENCED, SHM_NOCOPY, WINDOW_PRESENT, PROXY_LOCAL, UNSUPPORTED };
enum { NONE, PLUS1, AUTORELEASED, BORROWED, MIXED };
enum { IMPL, REFUSE, NOTIMPL };
struct row {
  int sel, cls, own, st;
  const char *name;
};
#define ROW(sel, name, cls, own, st) {sel, cls, own, st, #name},
static const struct row rows[] = {SB_SELECTORS(ROW)};

static void
test_rows(void) {
  int n = (int)(sizeof rows / sizeof rows[0]), impl = 0, seen[256] = {0};
  for (int i = 0; i < n; i++) {
    const struct row *r = &rows[i];
    CHECK(r->sel >= 0 && r->sel < SB_UNIX_COUNT, "sel %d out of range", r->sel);
    CHECK(!seen[r->sel]++, "sel %d twice", r->sel);
    CHECK(r->own >= NONE && r->own <= MIXED, "sel %d ownership", r->sel);
    /* an implemented class that hands objects out must say how they are owned */
    impl += r->st == IMPL;
    if (r->st == NOTIMPL)
      CHECK(r->cls == UNSUPPORTED, "sel %d %s NOTIMPL but class %d", r->sel, r->name, r->cls);
  }
  CHECK(n == 175, "rows %d (unix table has 175 entries)", n);
  CHECK(rows[n - 1].sel == SB_UNIX_COUNT - 1, "last row %d, SB_UNIX_COUNT %d", rows[n - 1].sel, SB_UNIX_COUNT);
  /* the four the review called out by name */
  int need_own[][2] = {{4, PLUS1}, {7, AUTORELEASED}, {2, BORROWED}, {66, BORROWED}, {67, AUTORELEASED}, {11, MIXED},
                       {35, PLUS1}, {178, PLUS1}, {179, PLUS1}};
  for (unsigned k = 0; k < sizeof need_own / sizeof need_own[0]; k++)
    for (int i = 0; i < n; i++)
      if (rows[i].sel == need_own[k][0])
        CHECK(rows[i].own == need_own[k][1] && rows[i].st == IMPL, "sel %d ownership/status", rows[i].sel);
  printf("rows: %d selectors, %d IMPL\n", n, impl);
}

/* (b) chains: every handle field of every command type is checked */
struct type_case {
  int kind;
  const char *name;
  uint16_t val;
  uint32_t size;
  int nh;
  uint32_t hoff[64];
  int np;
  uint32_t poff[4];
};

#define SB_ID(...) __VA_ARGS__
#define H(f) tc->hoff[tc->nh++] = (uint32_t)((const char *)&n->f - (const char *)n);
#define P(f, len) tc->poff[tc->np++] = (uint32_t)((const char *)&n->f - (const char *)n);
#define CASE_FN(nm, val_, S, HS, PS)                                                                                 \
  static void case_##nm(struct type_case *tc, int kind) {                                                            \
    static struct S z;                                                                                                 \
    const struct S *n = &z;                                                                                            \
    tc->kind = kind;                                                                                                   \
    tc->name = #nm;                                                                                                    \
    tc->val = val_;                                                                                                    \
    tc->size = sizeof(struct S);                                                                                       \
    tc->nh = tc->np = 0;                                                                                               \
    SB_ID HS SB_ID PS(void) n;                                                                                         \
  }
#include "split_chain_gen.h"
SB_CHAIN_BLIT(CASE_FN)
SB_CHAIN_COMPUTE(CASE_FN)
SB_CHAIN_RENDER(CASE_FN)
#undef H
#undef P
#define CALL_BLIT(name, v, S, HS, PS) case_##name(&cases[nc++], SB_CHAIN_KIND_BLIT);
#define CALL_COMPUTE(name, v, S, HS, PS) case_##name(&cases[nc++], SB_CHAIN_KIND_COMPUTE);
#define CALL_RENDER(name, v, S, HS, PS) case_##name(&cases[nc++], SB_CHAIN_KIND_RENDER);

static void
test_chains(void) {
  static struct type_case cases[128];
  int nc = 0, handles = 0, ptrs = 0;
  SB_CHAIN_BLIT(CALL_BLIT)
  SB_CHAIN_COMPUTE(CALL_COMPUTE)
  SB_CHAIN_RENDER(CALL_RENDER)
  for (int k = 0; k < 3; k++)
    for (int v = 0; v < sb_chain_type_count(k); v++)
      CHECK(sb_chain_type_known(k, (uint16_t)v, NULL), "kind %d type %d: enum values not dense", k, v);
  sb_w w = {0};
  uint8_t payload[64];
  memset(payload, 0x5a, sizeof payload);
  for (int i = 0; i < nc; i++) {
    struct type_case *tc = &cases[i];
    uint8_t *a = calloc(1, tc->size), *b = calloc(1, 64);
    struct wmtcmd_base *na = (void *)a, *nb = (void *)b;
    na->type = tc->val;
    na->next.ptr = nb; /* two nodes: the second a nop */
    nb->type = 0;
    for (int p = 0; p < tc->np; p++)
      memcpy(a + tc->poff[p], &(void *){payload}, 8);
    /* the length fields of setbytes/viewports/scissors stay 0 or small */
    uint64_t head = (uint64_t)(uintptr_t)a;
    sbw_reset(&w, 37, &head, 8);
    int cnt = sbw_chain(&w, tc->kind, sbw_pf(&w, 0), a);
    CHECK(cnt == 2, "%s: chain count %d", tc->name, cnt);
    CHECK(w.client_in_chain == 0, "%s: false client handle", tc->name);
    for (int h = 0; h < tc->nh; h++) {
      uint64_t bad = SB_CLIENT_BIT | 7;
      memcpy(a + tc->hoff[h], &bad, 8);
      sbw_reset(&w, 37, &head, 8);
      sbw_chain(&w, tc->kind, sbw_pf(&w, 0), a);
      CHECK(w.client_in_chain == 1, "%s handle %d: bit63 not caught", tc->name, h);
      uint64_t tok = SB_LOCAL_BIT | 3;
      memcpy(a + tc->hoff[h], &tok, 8);
      sbw_reset(&w, 37, &head, 8);
      sbw_chain(&w, tc->kind, sbw_pf(&w, 0), a);
      CHECK(w.client_in_chain == 1, "%s handle %d: proxy token not caught", tc->name, h);
      memset(a + tc->hoff[h], 0, 8);
      handles++;
    }
    ptrs += tc->np;
    free(a);
    free(b);
  }
  /* unknown type stops the chain */
  struct wmtcmd_base bogus = {.type = 0x7fff};
  uint64_t head = (uint64_t)(uintptr_t)&bogus;
  sbw_reset(&w, 37, &head, 8);
  CHECK(sbw_chain(&w, SB_CHAIN_KIND_RENDER, sbw_pf(&w, 0), &bogus) < 0, "unknown type accepted");
  /* render pass info textures */
  struct WMTRenderPassInfo rp;
  memset(&rp, 0, sizeof rp);
  rp.colors[3].resolve_texture = SB_CLIENT_BIT | 1;
  sbw_reset(&w, 159, &head, 8);
  sbw_pass_info(&w, sbw_pf(&w, 0), &rp);
  CHECK(w.client_in_chain == 1, "pass info client texture not caught");
  sbw_free(&w);
  printf("chains: %d command types, %d handle fields, %d embedded pointers checked\n", nc, handles, ptrs);
}

/* (d) relocation and copy-back through a separate buffer, as over shm */
static void
test_roundtrip(void) {
  struct WMTComputePipelineInfo ci;
  memset(&ci, 0, sizeof ci);
  uint64_t arch[3] = {0x1111000, 0x2222000, 0x3333000};
  ci.compute_function = 0xabc000;
  ci.binary_archives_for_lookup.ptr = arch;
  ci.num_binary_archives_for_lookup = 3;
  struct unixcall_mtldevice_newcomputepso p = {.device = 0xdef000, .ret_error = 0, .ret_pso = 0};
  p.info.ptr = &ci;
  sb_w w = {0};
  sbw_reset(&w, 29, &p, sizeof p);
  uint32_t off = sbw_ptr(&w, sbw_pf(&w, offsetof(struct unixcall_mtldevice_newcomputepso, info)), &ci, sizeof ci,
                         SB_IN, &p.info.ptr);
  sbw_ptr(&w, off + (uint32_t)offsetof(struct WMTComputePipelineInfo, binary_archives_for_lookup), arch, sizeof arch,
          SB_IN, NULL);
  sbw_handle(&w, sbw_pf(&w, offsetof(struct unixcall_mtldevice_newcomputepso, ret_pso)), SB_H_OUT_PLUS1, NULL);
  struct sb_msg *m = sbw_finish(&w);
  CHECK(m && m->nfix == 2 && m->nhfix == 1, "msg shape");
  uint8_t *xfer = malloc(m->bytes);
  memcpy(xfer, m, m->bytes);
  struct sb_msg *d = (struct sb_msg *)xfer;
  CHECK(sb_msg_relocate(d, m->bytes) == 0, "relocate");
  struct unixcall_mtldevice_newcomputepso *dp = sb_msg_params(d);
  const struct WMTComputePipelineInfo *dci = dp->info.ptr;
  CHECK((uint8_t *)dci > xfer && (uint8_t *)dci < xfer + d->bytes, "info relocated into the message");
  CHECK(dci->compute_function == 0xabc000, "info bytes");
  const uint64_t *da = dci->binary_archives_for_lookup.ptr;
  CHECK((uint8_t *)da > xfer && da[2] == 0x3333000, "nested array relocated");
  dp->ret_pso = 0x777000; /* the daemon's answer */
  sbw_copyback(&w, d);
  CHECK(p.ret_pso == 0x777000, "out handle copied back");
  CHECK(p.info.ptr == &ci, "client pointer restored after copy-back");
  CHECK(ci.binary_archives_for_lookup.ptr == arch, "IN blob not written back");
  /* corrupt offsets are refused */
  memcpy(xfer, m, m->bytes);
  ((struct sb_fix *)(xfer + d->fix_off))[0].blob_len = 1u << 30;
  CHECK(sb_msg_relocate((struct sb_msg *)xfer, m->bytes) != 0, "bad blob accepted");
  free(xfer);
  /* client handle in params is counted (R3 auto-fence) and restored */
  struct unixcall_generic_obj_noret q = {.handle = SB_CLIENT_BIT | 42};
  sbw_reset(&w, 13, &q, sizeof q);
  sbw_handle(&w, sbw_pf(&w, 0), SB_H_IN, &q.handle);
  m = sbw_finish(&w);
  CHECK(w.client_in_params == 1, "client handle in params not counted");
  uint64_t daemon_ptr = 0x9999000;
  memcpy((uint8_t *)m + m->params, &daemon_ptr, 8); /* the daemon translated it */
  sbw_copyback(&w, m);
  CHECK(q.handle == (SB_CLIENT_BIT | 42), "client handle restored");
  sbw_free(&w);
  printf("roundtrip: ok\n");
}

int
main(void) {
  test_rows();
  test_chains();
  test_roundtrip();
#if defined(__aarch64__)
  const char *arch = "arm64";
#else
  const char *arch = "x86_64";
#endif
  printf("split_selftest %s: %s (%d failures)\n", arch, fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
