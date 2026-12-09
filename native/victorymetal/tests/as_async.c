/* Host test of as_async.h (#5981 VICTORY_METAL_ASYNC_AS_ENCODE), the code
 * the split daemon and proxy run for sel 167 with a ticket. Pure C, any
 * host: build.sh runs it, scripts/formal/async_as_encode/check.py runs it
 * against mutants of the header.
 *
 * The model is Loopy's async_as_encode.tla: one pass [BLAS b, TLAS t over
 * b] whose op fails = 0 (none), 1 (the BLAS) or 2 (the TLAS); the daemon
 * plans what the GPU will leave in the slots, publishes done, the PE side
 * publishes ops[0..done) once it read the word, the GPU runs the plan, the
 * consumer reads the slots. NoBadRead must hold for every failure.
 *
 * Usage: as_async_test [threaded rounds] */
#include "as_async.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

static int failures;
#define CHECK(c, ...)                                                                                                  \
  do {                                                                                                                 \
    if (!(c)) {                                                                                                        \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                             \
      fprintf(stderr, __VA_ARGS__);                                                                                    \
      fputc('\n', stderr);                                                                                             \
      failures++;                                                                                                      \
    }                                                                                                                  \
  } while (0)

/* --------------------------------------------------------- the TLA model */

enum ver { OLD, NEW, EMPTY };
struct tlas {
  enum ver v;
  enum ver over; /* the BLAS version it was built over (EMPTY: none) */
};

struct model {
  uint32_t fail_at; /* op index that cannot be encoded, 2 = none */
  enum ver plan_b;
  struct tlas plan_t;
  uint32_t encoded[4];
  uint32_t n;
  int no_standin; /* Metal gives no encoder for the stand-in */
};

static int
m_encode(void *ctx, uint32_t i) {
  struct model *m = ctx;
  if (i == m->fail_at)
    return 0;
  m->encoded[m->n++] = i;
  if (i == 0)
    m->plan_b = NEW;
  else
    m->plan_t = (struct tlas){NEW, m->plan_b}; /* built over what the GPU will have in b */
  return 1;
}

static int
m_is_top(void *ctx, uint32_t i) {
  (void)ctx;
  return i == 1;
}

static int
m_standin(void *ctx, uint32_t i) {
  struct model *m = ctx;
  (void)i;
  if (m->no_standin)
    return 0;
  m->plan_t = (struct tlas){EMPTY, EMPTY};
  return 1;
}

/* One pass through daemon, status word, seal, GPU and consumer; 1 when the
 * consumer read nothing bad (NoBadRead and R1/R2). */
static int
model_pass(uint32_t fail, uint32_t mode, int answered) {
  static _Atomic uint64_t slots[VM_AS_SLOTS];
  static _Atomic uint32_t tickets;
  for (uint32_t i = 0; i < VM_AS_SLOTS; i++)
    atomic_store(&slots[i], 0);
  struct model m = {.fail_at = fail == 0 ? 2 : fail - 1, .plan_b = OLD, .plan_t = {OLD, OLD}};
  uint32_t ticket = vm_as_next_ticket(&tickets);
  struct vm_as_ops ops = {&m, m_encode, m_is_top, m_standin};
  struct vm_as_result r = vm_as_run(2, mode, &ops);
  if (answered)
    vm_as_publish(slots, ticket, r.done, r.failed, r.standins - r.missed, r.missed);
  /* seal: R2, ids of ops[0..done) only after the word was read */
  uint32_t done = 0, flags = 0, published = 0;
  if (vm_as_read(slots, ticket, &done, &flags))
    published = done;
  CHECK(answered || !published, "fail=%u: published %u ops with no answer", fail, published);
  /* the GPU runs the plan */
  enum ver slot_b = m.plan_b;
  struct tlas slot_t = m.plan_t;
  int bad = 0;
  if (published >= 2 && slot_t.v != NEW)
    bad = 1; /* a published TLAS id that was not built */
  if (slot_t.v != EMPTY && slot_t.over != slot_b)
    bad = 1; /* stale or dangling TLAS */
  if (published >= 2 && !(slot_t.v == NEW && slot_t.over == NEW && slot_b == NEW))
    bad = 1; /* R1 */
  CHECK(r.done == (fail == 0 ? 2 : fail - 1), "fail=%u: done %u", fail, r.done);
  CHECK(r.failed == (fail != 0), "fail=%u: failed %d", fail, r.failed);
  CHECK(!bad, "fail=%u mode=%u: the consumer reads a bad TLAS (b=%d t=%d over %d, published %u)", fail, mode, slot_b,
        slot_t.v, slot_t.over, published);
  return !bad;
}

/* ContinueAfterFail: nothing past the failed op is encoded. */
static void
test_stops_at_the_failure(void) {
  struct model m = {.fail_at = 0, .plan_b = OLD, .plan_t = {OLD, OLD}};
  struct vm_as_ops ops = {&m, m_encode, m_is_top, m_standin};
  struct vm_as_result r = vm_as_run(2, VM_AS_ASYNC, &ops);
  CHECK(m.n == 0, "an op after the failed one was encoded (%u ops)", m.n);
  CHECK(r.done == 0 && r.failed, "done %u failed %d", r.done, r.failed);
  CHECK(r.standins == 1 && r.missed == 0, "stand-ins %u missed %u", r.standins, r.missed);
}

/* OldAsOnFail: async gives every top level from the failure on a stand-in;
 * shadow (the sync path's encoding) only counts it. */
static void
test_standins(void) {
  struct model m = {.fail_at = 1, .plan_b = OLD, .plan_t = {OLD, OLD}};
  struct vm_as_ops ops = {&m, m_encode, m_is_top, m_standin};
  struct vm_as_result r = vm_as_run(2, VM_AS_ASYNC, &ops);
  CHECK(m.plan_t.v == EMPTY, "async: the failed TLAS keeps its old structure");
  CHECK(r.standins == 1, "async stand-ins %u", r.standins);
  struct model s = {.fail_at = 1, .plan_b = OLD, .plan_t = {OLD, OLD}};
  ops.ctx = &s;
  r = vm_as_run(2, VM_AS_SHADOW, &ops);
  CHECK(s.plan_t.v == OLD, "shadow made a stand-in: it must encode as the base");
  CHECK(r.standins == 1 && r.missed == 0, "shadow counts the stand-in it would make (%u)", r.standins);
  struct model o = {.fail_at = 1, .plan_b = OLD, .plan_t = {OLD, OLD}};
  ops.ctx = &o;
  r = vm_as_run(2, VM_AS_OFF, &ops);
  CHECK(o.plan_t.v == OLD && r.standins == 0, "off: no stand-in");
}

/* A stand-in Metal gives no encoder for is missed, never counted as made,
 * and the word tells the PE side; the slot then names the old structure. */
static void
test_missed(void) {
  struct model m = {.fail_at = 1, .plan_b = OLD, .plan_t = {OLD, OLD}, .no_standin = 1};
  struct vm_as_ops ops = {&m, m_encode, m_is_top, m_standin};
  struct vm_as_result r = vm_as_run(2, VM_AS_ASYNC, &ops);
  CHECK(r.done == 1 && r.failed && r.standins == 1 && r.missed == 1, "done %u stand-ins %u missed %u", r.done,
        r.standins, r.missed);
  CHECK(m.plan_t.v == OLD, "a missed stand-in changed the slot");
  static _Atomic uint64_t slots[VM_AS_SLOTS];
  vm_as_publish(slots, 5, r.done, r.failed, r.standins - r.missed, r.missed);
  uint32_t done = 0, flags = 0;
  CHECK(vm_as_read(slots, 5, &done, &flags) && done == 1, "missed answer");
  CHECK(flags == (VM_AS_READY | VM_AS_FAILED | 1u << VM_AS_MISSED_SHIFT), "missed flags %#x", flags);
  /* shadow never makes one, so it misses none */
  struct model s = {.fail_at = 1, .plan_b = OLD, .plan_t = {OLD, OLD}, .no_standin = 1};
  ops.ctx = &s;
  r = vm_as_run(2, VM_AS_SHADOW, &ops);
  CHECK(r.standins == 1 && r.missed == 0, "shadow missed %u", r.missed);
}

/* A refit's scratch holds a stand-in's build only when marked so. */
static void
test_standin_scratch(void) {
  CHECK(vm_as_standin_fits(0, 0), "a build's scratch fits");
  CHECK(!vm_as_standin_fits(1, 0), "a refit-sized range took a full build");
  CHECK(vm_as_standin_fits(1, VM_RT_OP_STANDIN_SCRATCH), "a marked refit range");
}

/* EarlyPublish: only the word of this very ticket answers. */
static void
test_words(void) {
  static _Atomic uint64_t slots[VM_AS_SLOTS];
  uint32_t done = 9, flags = 9;
  CHECK(!vm_as_read(slots, 1, &done, &flags), "an empty slot answered");
  vm_as_publish(slots, 1, 2, 0, 0, 0);
  CHECK(!vm_as_read(slots, 1 + VM_AS_SLOTS, &done, &flags), "a later ticket read an older pass's word");
  CHECK(vm_as_read(slots, 1, &done, &flags) && done == 2 && flags == VM_AS_READY, "done %u flags %#x", done, flags);
  vm_as_publish(slots, 3, 1, 1, 9000, 0); /* saturates */
  CHECK(vm_as_read(slots, 3, &done, &flags) && done == 1, "failed answer");
  CHECK(flags == (VM_AS_READY | VM_AS_FAILED | VM_AS_COUNT_MAX << VM_AS_STANDIN_SHIFT), "flags %#x", flags);
  vm_as_publish(slots, 3, 1, 1, 2, 9000);
  CHECK(vm_as_read(slots, 3, &done, &flags) &&
            flags == (VM_AS_READY | VM_AS_FAILED | 2u << VM_AS_STANDIN_SHIFT | VM_AS_COUNT_MAX << VM_AS_MISSED_SHIFT),
        "missed saturates: flags %#x", flags);
  vm_as_publish(slots, VM_AS_TICKET_MASK, 65536, 1, 0, 0);
  CHECK(vm_as_read(slots, VM_AS_TICKET_MASK, &done, &flags) && done == 65536 && flags == (VM_AS_READY | VM_AS_FAILED),
        "RT_OPS_MAX and the widest ticket fit: done %u flags %#x", done, flags);
  CHECK(!(vm_as_pad(VM_AS_TICKET_MASK, VM_AS_QUERY) & VM_AS_ANSWER), "a query pad never looks answered");
}

static uint64_t fake_now;
static uint64_t
now_fn(void) {
  return fake_now;
}
static void
relax_fn(void) {
  fake_now += 10;
}
static int dead_flag;
static int
dead_fn(void) {
  return dead_flag;
}

static void
test_wait(void) {
  static _Atomic uint64_t slots[VM_AS_SLOTS];
  uint32_t done = 0, flags = 0;
  fake_now = 0;
  CHECK(!vm_as_wait(slots, 7, 100, now_fn, relax_fn, dead_fn, &done, &flags), "no word: the wait ends");
  CHECK(fake_now >= 100, "it waited until the deadline");
  dead_flag = 1;
  fake_now = 0;
  CHECK(!vm_as_wait(slots, 7, 1000, now_fn, relax_fn, dead_fn, &done, &flags) && fake_now == 0, "daemon gone");
  dead_flag = 0;
  vm_as_publish(slots, 7, 3, 0, 0, 0);
  CHECK(vm_as_wait(slots, 7, 0, now_fn, relax_fn, dead_fn, &done, &flags) && done == 3, "a ready word");
}

static void
test_modes_and_pads(void) {
  CHECK(vm_as_parse_mode(NULL) == VM_AS_OFF, "unset");
  CHECK(vm_as_parse_mode("0") == VM_AS_OFF, "0");
  CHECK(vm_as_parse_mode("on") == VM_AS_OFF, "on is not a value of this switch");
  CHECK(vm_as_parse_mode(" 1\n") == VM_AS_ASYNC, "1");
  CHECK(vm_as_parse_mode("shadow") == VM_AS_SHADOW, "shadow");
  CHECK(vm_as_parse_mode("shadowy") == VM_AS_OFF, "shadowy");
  uint32_t pad = vm_as_pad(12345, VM_AS_ASYNC);
  CHECK(vm_as_ticket_of(pad) == 12345 && vm_as_mode_of(pad) == VM_AS_ASYNC, "pad %#x", pad);
  _Atomic uint32_t c = VM_AS_TICKET_MASK;
  CHECK(vm_as_next_ticket(&c) != 0, "ticket 0 is never given");
}

/* The proxy reads while the daemon publishes, many tickets. */
struct pub_arg {
  _Atomic uint64_t *slots;
  uint32_t rounds;
  _Atomic uint32_t *asked;
};

static void *
daemon_thread(void *p) {
  struct pub_arg *a = p;
  for (uint32_t t = 1; t <= a->rounds; t++) {
    while (atomic_load_explicit(a->asked, memory_order_acquire) < t)
      ;
    vm_as_publish(a->slots, t, t % 7, (t % 7) < 3, t % 3, t % 5);
  }
  return NULL;
}

static uint64_t
real_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static void
spin(void) {}
static int
never_dead(void) {
  return 0;
}

static void
test_threaded(uint32_t rounds) {
  static _Atomic uint64_t slots[VM_AS_SLOTS];
  static _Atomic uint32_t asked;
  struct pub_arg a = {slots, rounds, &asked};
  pthread_t th;
  pthread_create(&th, NULL, daemon_thread, &a);
  for (uint32_t t = 1; t <= rounds; t++) {
    atomic_store_explicit(&asked, t, memory_order_release);
    uint32_t done = 0, flags = 0;
    int ok = vm_as_wait(slots, t, real_now() + 5000000000ull, real_now, spin, never_dead, &done, &flags);
    CHECK(ok && done == t % 7 && !!(flags & VM_AS_FAILED) == ((t % 7) < 3) &&
              (flags >> VM_AS_STANDIN_SHIFT & VM_AS_COUNT_MAX) == t % 3 &&
              (flags >> VM_AS_MISSED_SHIFT & VM_AS_COUNT_MAX) == t % 5,
          "ticket %u: ok %d done %u flags %#x", t, ok, done, flags);
    if (failures) {
      atomic_store_explicit(&asked, rounds, memory_order_release); /* let the daemon thread finish */
      break;
    }
  }
  pthread_join(th, NULL);
}

int
main(int argc, char **argv) {
  uint32_t rounds = argc > 1 ? (uint32_t)strtoul(argv[1], NULL, 10) : 20000;
  test_modes_and_pads();
  test_words();
  test_wait();
  test_stops_at_the_failure();
  test_standins();
  test_missed();
  test_standin_scratch();
  for (uint32_t fail = 0; fail <= 2; fail++)
    model_pass(fail, VM_AS_ASYNC, 1);
  /* no answer: nothing published, whatever the plan */
  for (uint32_t fail = 0; fail <= 2; fail++)
    model_pass(fail, VM_AS_ASYNC, 0);
  test_threaded(rounds);
  if (failures) {
    fprintf(stderr, "as_async: %d failure(s)\n", failures);
    return 1;
  }
  printf("as_async: ok (%u threaded tickets)\n", rounds);
  return 0;
}
