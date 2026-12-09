/* victorymetal: VICTORY_METAL_ASYNC_AS_ENCODE (#5981 L9 C2-2), pure C so the
 * host test (tests/as_async.c) runs this very code.
 *
 * VM_EncodeAccelerationStructurePass (sel 167) goes through the split
 * bridge's ring instead of an ordered sync call. The proxy does not wait:
 * it gives the PE side a ticket, the daemon encodes the pass in ring order
 * and writes the prefix it really encoded (`done`) to the ticket's status
 * word in shm. The PE side asks for that word when it seals the command
 * buffer and publishes ops[0..done) only (Loopy async_as_encode.tla, R2).
 *
 * Modes, as the PE side and the proxy read the switch:
 *   unset/0 (anything else): off, nothing here runs, sel 167 is the base's
 *            fenced sync call and the params' pad stays 0;
 *   shadow:  the sync call as before; the daemon also writes the status
 *            word (no stand-ins), and the PE side checks it against the
 *            sync reply at seal;
 *   1:       the ring record, the status word, and stand-ins on failure.
 *
 * vm_rt_encode_params.pad carries the mode and ticket: pad = ticket << 2 |
 * mode. In: 0 from the PE side for an encode; a query is cmdbuf 0, count 0
 * and pad = ticket << 2 | VM_AS_QUERY. Out: the encode's ticket and mode;
 * a query's VM_AS_ANSWER | VM_AS_* flags, stand-ins made and stand-ins
 * missed (done: the daemon's prefix), or 0 when no answer came.
 *
 * What a stand-in covers: with `1` the PE side has already blitted the
 * predicted top levels' slots and stubs into the command buffer before the
 * daemon encodes the pass, so a top level after a failed op still names its
 * destination there. The stand-in makes that destination an empty
 * structure in the same command buffer, which is what the base's slot-0
 * blit shows a consumer. It needs an AS encoder: when Metal gives none (the
 * only failure the daemon meets after the proxy's rt_op_ok, at the pass's
 * start or after a SPLIT) there is none for the stand-in either, and the
 * top level is `missed`: until the PE side's next run rewrites the slot
 * (that run's buffer) the slot names the destination with its old or
 * unbuilt contents. The base's slot-0 blit is not reachable for it from
 * here: the daemon never sees the slot table, and the PE side reads the
 * answer only at its next run or after the commit. A command buffer that
 * gives no encoder rarely gives the base's slot blit one either. A refit
 * op's stand-in is a full build and runs only when the PE side reserved
 * build-sized scratch for it (VM_RT_OP_STANDIN_SCRATCH); else it is missed. */
#ifndef VICTORYMETAL_AS_ASYNC_H
#define VICTORYMETAL_AS_ASYNC_H

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

enum { VM_AS_OFF = 0, VM_AS_SHADOW = 1, VM_AS_ASYNC = 2, VM_AS_QUERY = 3 };

/* Status words in shm (sb_ctl.as_status): at most one ticket is pending at
 * a time (the PE side resolves it before the next pass and at seal), so the
 * ring only has to outlast a lost answer. */
#define VM_AS_SLOTS 64u
#define VM_AS_TICKET_MASK 0x1fffffffu /* bit 31 of a query pad stays 0 */
#define VM_AS_DONE_MASK 0x1ffffu /* RT_OPS_MAX 65536 fits */
#define VM_AS_COUNT_MAX 0x7fu    /* stand-ins made and missed: 7 bits each, saturated */

/* Query answer flags (pad out), always with VM_AS_ANSWER. */
#define VM_AS_ANSWER (1u << 31)
#define VM_AS_READY 1u
#define VM_AS_FAILED 2u
#define VM_AS_STANDIN_SHIFT 2
#define VM_AS_MISSED_SHIFT 9

/* vm_rt_op.reserved of a REFIT_TLAS op: its scratch range holds a full
 * build too, so a stand-in may build into it. */
#define VM_RT_OP_STANDIN_SCRATCH 1ull

/* `1` and `shadow` exactly (surrounding blanks trimmed), as the Rust side's
 * Mode::parse; everything else, unset included, is off. */
static inline uint32_t
vm_as_parse_mode(const char *v) {
  if (!v)
    return VM_AS_OFF;
  while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n')
    v++;
  size_t len = strlen(v);
  while (len && (v[len - 1] == ' ' || v[len - 1] == '\t' || v[len - 1] == '\r' || v[len - 1] == '\n'))
    len--;
  if (len == 1 && v[0] == '1')
    return VM_AS_ASYNC;
  if (len == 6 && !strncmp(v, "shadow", 6))
    return VM_AS_SHADOW;
  return VM_AS_OFF;
}

static inline uint32_t
vm_as_pad(uint32_t ticket, uint32_t mode) {
  return (ticket & VM_AS_TICKET_MASK) << 2 | (mode & 3u);
}
static inline uint32_t
vm_as_mode_of(uint32_t pad) {
  return pad & 3u;
}
static inline uint32_t
vm_as_ticket_of(uint32_t pad) {
  return pad >> 2;
}

/* The next ticket: never 0 (pad 0 is the base's encode). */
static inline uint32_t
vm_as_next_ticket(_Atomic uint32_t *counter) {
  for (;;) {
    uint32_t t = (atomic_fetch_add_explicit(counter, 1, memory_order_relaxed) + 1) & VM_AS_TICKET_MASK;
    if (t)
      return t;
  }
}

static inline uint32_t
vm_as_count(uint32_t n) {
  return n > VM_AS_COUNT_MAX ? VM_AS_COUNT_MAX : n;
}

/* Word: failed (61) | ticket (32..60) | ready (31) | missed (24..30) |
 * stand-ins made (17..23) | done (0..16). */
static inline uint64_t
vm_as_word(uint32_t ticket, uint32_t done, int failed, uint32_t standins, uint32_t missed) {
  return (uint64_t)(failed != 0) << 61 | (uint64_t)(ticket & VM_AS_TICKET_MASK) << 32 | 1ull << 31 |
         (uint64_t)vm_as_count(missed) << 24 | (uint64_t)vm_as_count(standins) << 17 | (done & VM_AS_DONE_MASK);
}

/* Daemon: the pass of `ticket` ran; its word is published with release so
 * a reader that sees the ticket sees the rest. */
static inline void
vm_as_publish(_Atomic uint64_t *slots, uint32_t ticket, uint32_t done, int failed, uint32_t standins,
              uint32_t missed) {
  atomic_store_explicit(&slots[ticket % VM_AS_SLOTS], vm_as_word(ticket, done, failed, standins, missed),
                        memory_order_release);
}

/* The answer for `ticket` when its word is there: 1 and *done, *flags
 * (VM_AS_READY | VM_AS_FAILED | made << VM_AS_STANDIN_SHIFT | missed <<
 * VM_AS_MISSED_SHIFT); 0 while
 * the slot holds no word or another ticket's (an older pass, never this
 * one's answer: R2 reads only the word of its own ticket). */
static inline int
vm_as_read(_Atomic uint64_t *slots, uint32_t ticket, uint32_t *done, uint32_t *flags) {
  uint64_t w = atomic_load_explicit(&slots[ticket % VM_AS_SLOTS], memory_order_acquire);
  if (!(w >> 31 & 1) || (uint32_t)(w >> 32 & VM_AS_TICKET_MASK) != (ticket & VM_AS_TICKET_MASK))
    return 0;
  *done = (uint32_t)(w & VM_AS_DONE_MASK);
  *flags = VM_AS_READY | (uint32_t)(w >> 61 & 1) * VM_AS_FAILED |
           (uint32_t)(w >> 17 & VM_AS_COUNT_MAX) << VM_AS_STANDIN_SHIFT |
           (uint32_t)(w >> 24 & VM_AS_COUNT_MAX) << VM_AS_MISSED_SHIFT;
  return 1;
}

/* Proxy: waits for the word of `ticket` until `deadline_ns` (now() clock),
 * pausing with relax() between looks; stops early when dead() says the
 * daemon is gone. 1 with the answer, 0 when none came (the PE side then
 * publishes nothing of the pass). */
static inline int
vm_as_wait(_Atomic uint64_t *slots, uint32_t ticket, uint64_t deadline_ns, uint64_t (*now)(void), void (*relax)(void),
           int (*dead)(void), uint32_t *done, uint32_t *flags) {
  for (;;) {
    if (vm_as_read(slots, ticket, done, flags))
      return 1;
    if (dead() || now() >= deadline_ns)
      return 0;
    relax();
  }
}

/* The ops of one pass as the encode loop sees them. encode: op i went into
 * the encoder (0: it could not). is_top: op i builds or refits a top level.
 * standin: an empty top level into op i's destination (0: none made). */
struct vm_as_ops {
  void *ctx;
  int (*encode)(void *ctx, uint32_t i);
  int (*is_top)(void *ctx, uint32_t i);
  int (*standin)(void *ctx, uint32_t i);
};

struct vm_as_result {
  uint32_t done;     /* the prefix really encoded */
  int failed;        /* done < count */
  uint32_t standins; /* top levels after the failure (shadow: all would get a stand-in) */
  uint32_t missed;   /* of those, the ones no stand-in could be made for (async only) */
};

/* Whether a top level's stand-in (a full build) fits the op's scratch
 * range: a build's range always does, a refit's only when the PE side
 * marked it build-sized. */
static inline int
vm_as_standin_fits(int refit, uint64_t reserved) {
  return !refit || (reserved & VM_RT_OP_STANDIN_SCRATCH) != 0;
}

/* Encodes ops[0..count) in order and stops at the first one that fails:
 * nothing after it is encoded (a top level over a bottom level that was not
 * built would read it). With VM_AS_ASYNC every top level from the failed op
 * on gets an empty stand-in, so the slot that op would have rebuilt never
 * keeps an old structure over bottom levels rebuilt in place before it
 * (async_as_encode.tla OldAsOnFail); shadow only counts them. */
static inline struct vm_as_result
vm_as_run(uint32_t count, uint32_t mode, const struct vm_as_ops *ops) {
  struct vm_as_result r = {0, 0, 0, 0};
  while (r.done < count && ops->encode(ops->ctx, r.done))
    r.done++;
  r.failed = r.done < count;
  if (!r.failed || (mode != VM_AS_ASYNC && mode != VM_AS_SHADOW))
    return r;
  for (uint32_t i = r.done; i < count; i++) {
    if (!ops->is_top(ops->ctx, i))
      continue;
    r.standins++;
    if (mode == VM_AS_ASYNC && !ops->standin(ops->ctx, i))
      r.missed++;
  }
  return r;
}

#endif
