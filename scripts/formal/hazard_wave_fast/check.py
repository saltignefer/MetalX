#!/usr/bin/env python3
"""W12-176, W12-190: Z3 model of VICTORY_METAL_HAZARD_WAVE_FAST (metal_render/hazard_fast.rs and its
callers in metal_ccs_hazards.rs: `DispatchAccess::push_from_in`, `find_conflict_hot`,
`HazardWave::decide_inner`).

The fast wave keeps, beside its `Access` list, one row per access (`Row`: Metal, title and
backing ranges as six u64, no backing as 0..0, and the kind), the stores apart, page filters
of each address space (`Pages<W>`: 64 KiB pages hashed onto `64 W` bits, 256 under `1` and 4,096
under `2`, both checked; over all accesses and over
the stores), and a key filter (`Bloom`). A decision scans rows behind the page filters; a join
or a `push_from` skips the dedup search when the key filter has not seen the key.

Proved (each negation UNSAT):
  ROW       `Row::overlaps` (bitwise, 0..0 for a missing backing) equals `Access::overlaps`
            (`GpuRange::overlaps` on Metal and title, backing only when both have one) for
            every u64 range, empty, inverted and u64::MAX-ended ones included.
  PAGE_BIT  `page_bit::<W>` maps each of the `64 W` hash values to a bit of its own: `word < W`, a
            one-bit `mask`, and (word, mask) equal only for equal hash values.
  PAGE      for every u64 pair of overlapping ranges, `may_meet` of one over the `Pages`
            `add` filled with the other holds (`span`, `add`, `may_meet`, `page_bit`): on
            pages exactly (the two spans' page intervals meet, or one side sets every bit, an
            inverted or empty range whose end is not 0, or `64 W`+ pages, and the other sets
            some), then through `page_bit` (a shared page added to any other bits is found by
            the lookup; an every-bit side meets any added page); `span`'s count never wraps.
            So a skipped access meets no access of the filtered set (bounding-set soundness).
  SCAN      over every wave of M accesses and next dispatch of K (symbolic ranges, kinds and
            atomic maps), `find_conflict_hot` returns the reason or pair `find_conflict_with`
            does: unknown wave, unknown next, any-read, texture (R1) in that order, then the
            first access of `next` that meets an access of the wave it does not commute with,
            and the first such wave access; a read scanning the stores alone, every access
            behind its page filter. DECIDE: the elision, barrier, its scope (narrow: a buffer
            pair, no typed view, no batch end) and the narrow debt it leaves, `ends_narrow`
            included (past a barrier of buffers alone, a dispatch that may reach a typed view
            gets a barrier of both scopes even with no conflicting pair), are the default's.
  DEDUP     a join through the key filter (`HotRows::join`) and `push_from_in` give the same
            list (keys, order, merged indirect and store-only flags) as the linear search,
            next dispatches with repeated keys included; `push_from_in` falls back to the
            search while its filter is stale (`dedup_len != len`). `join v2`: the search
            through the parallel key vector (`V2Rows::keys`, colliding keys included) too.

W12-190 (`VICTORY_METAL_HAZARD_WAVE_FAST=2`, shared atomic maps, the push filter's resets):
  ONE_PAGE  a probe's page code (`one_page`) is `ONE_PAGE_NONE` exactly for an end of 0, a bit
            only for a range within one page (`span` count 1, the bit `page_index` of that
            page, below 4,096, so never a sentinel), `ONE_PAGE_MANY` otherwise: `add_one` and
            `may_meet_one` set and test what `Pages::add` and `may_meet` of the range do, so
            PAGE and SCAN hold for the probes' filters.
  PROBE     over three decisions of one recycled list (the same room and length each time),
            any index state, barriers and promotions: every read of the probes (the scan of
            a decision without index, the join of a wave without one, after a barrier that
            dropped the index too) reads the dispatch being decided: `prepare` fills them
            unless `ready`, a barrier keeps them, `done` ends every decision.
  COVER     over six operations on one list (push_from through the filter, a join that
            pushes past it, a raw clear, truncate to one, a wave's reset, recycle: the list's
            room given to a new list) with keys and a key hash free, the filter changed as Rust
            changes it (`covers` and `insert` on push_from only, `forget` on a join,
            `Dedup::clear` on a reset, a new filter on recycle), the list is the plain search's
            (`push_from` merging an equal access, every other operation as written): the
            filter never skips the search for a key the list holds, `push_from` A, clear,
            join B, `push_from` B included.
  SPARE     the recycled room is held by one list at a time, empty when taken, never larger
            than a wave's worth.
  INTERN    `MapRef` equality (one pointer) is map equality: `MapRef::new` returns the stored
            map equal to its argument, or stores this one (a field map; a uniform map is the
            static copy of its operation, one per operation).

Each mutant must break a property (its negation SAT):
  row_sentinel_one      no backing as 0..1 (meets a backing starting at 0)
  row_le                `<=` in the row overlap (adjacent ranges meet)
  page_bit_word_shift5  `bit >> 5` for the word (words W..2W, out of bounds)
  page_bit_hash_shift55 one bit less of hash shift (`128 W` values onto `64 W` bits, out of bounds)
  page_bit_mask_bits32  `1 << (bit & 31)` (in bounds and sound, but two values share a bit)
  page_zero_end_all     an end of 0 sets every bit (harmless) and a non-zero inverted none
  page_last_byte_end    a range sets its start page alone (one spanning pages misses)
  page_drops_last_byte  `(end - 2) >> 16` for the last page (a range whose last byte opens a
                        page misses it)
  scan_reads_all_rows_read_conflict  a read meets reads too (extra barriers)
  scan_reads_skip_atomics  a read scans writes but not atomics
  scan_atomic_no_kind   an atomic skips any wave access its map commutes with, of any kind
  scan_texture_after_buffer  the buffer pair is looked for before the texture reason
  scan_stored_filter_from_reads  the stores' page filter built from the reads
  scan_last_wave_pair   the last wave access of the pair instead of the first
  decide_drops_ends_narrow  the fast decision forgets the narrow debt (`ends_narrow`)
  dedup_no_insert       an append does not set its key's bit (a repeat in `next` doubles)
  dedup_kind_blind      the search matches a key of another kind
  dedup_hash_flags      the key filter hashes the indirect flag (not part of equality)
  dedup_keys_not_pushed  `2`: an append leaves its key out of the vector (a stale key there)
  dedup_keys_desynced   `2`: the key vector off by one from the list
  dedup_key_trusted     `2`: an equal key merges without comparing the access (collisions)
  push_ignores_stale    `push_from_in` trusts a stale filter
  one_page_first_of_many  a range over several pages takes its first page's bit alone
  one_page_inverted_none  an inverted range (end <= start, end != 0) sets no bit
  one_page_index_shift48  `>> 48` for the page bit (bits past 4,095 meet the sentinels)
  probe_never_done      a decision leaves its probes ready (the next reads them)
  probe_barrier_empties  a barrier clears the probes but leaves them ready
  probe_done_unindexed  only a decision that ends without index clears `ready`
  probe_keyed_by_room   probes are taken as ready when the list's room and length match
  cover_shrink_unguarded  `covers` is `len == list` alone (a cleared list grown back)
  join_keeps_filter     a join leaves the push filter as it was (B joined after a clear
                        is taken for A, pushed twice)
  spare_not_cleared     a recycled room keeps its accesses
  spare_take_leaves     taking the room leaves it in the spare (two lists hold it)
  spare_keeps_oversize  a room larger than a wave's worth is kept
  intern_no_lookup      `MapRef::new` stores every map (equal maps, other pointers)
  intern_by_hash        the lookup matches a stored map of the same hash

Run: ~/formal-venv/bin/python scripts/formal/hazard_wave_fast/check.py
"""
import sys

from z3 import (And, BitVec, BitVecSort, BitVecVal, Bool, BoolSort, BoolVal, Function, If, Implies, Int,
                IntSort, IntVal, LShR, Not, Or, Solver, ULE, ULT, UGE, sat, unsat)

U64 = 64
SHIFT = 16
HASH = 0x9E3779B97F4A7C15


def u(x):
    return BitVecVal(x, U64)


def gpu_overlaps(s1, e1, s2, e2, le=False):
    if le:
        return And(ULE(s1, e2), ULE(s2, e1))
    return And(ULT(s1, e2), ULT(s2, e1))


# ---------------------------------------------------------------- ROW

def check_row(mutant=None):
    s = Solver()
    g = [BitVec(f"g{i}", U64) for i in range(4)]
    t = [BitVec(f"t{i}", U64) for i in range(4)]
    b = [BitVec(f"b{i}", U64) for i in range(4)]
    has = [Bool("ha"), Bool("hb")]
    le = mutant == "row_le"
    # Access::overlaps
    spec = Or(gpu_overlaps(g[0], g[1], g[2], g[3]), gpu_overlaps(t[0], t[1], t[2], t[3]),
              And(has[0], has[1], gpu_overlaps(b[0], b[1], b[2], b[3])))
    none = (u(0), u(1)) if mutant == "row_sentinel_one" else (u(0), u(0))
    ra = (If(has[0], b[0], none[0]), If(has[0], b[1], none[1]))
    rb = (If(has[1], b[2], none[0]), If(has[1], b[3], none[1]))
    row = Or(gpu_overlaps(g[0], g[1], g[2], g[3], le), gpu_overlaps(t[0], t[1], t[2], t[3], le),
             gpu_overlaps(ra[0], ra[1], rb[0], rb[1], le))
    s.add(spec != row)
    return s.check()


# ---------------------------------------------------------------- PAGE

# `Pages<W>`: `W` u64 words, `64 W` bits; 4 under `1` (256 bits), `WIDE` = 64 under `2` (4,096).
WORDS = (4, 64)


def hash_shift(words):
    """`58 - W.trailing_zeros()`: 56 for 256 bits, 52 for 4,096."""
    return 58 - (words.bit_length() - 1)


def page_bit(p, mutant=None, words=4):
    """`page_bit::<W>`: (bit, word, mask) of page `p` in `Pages<W>`' `W` u64 words."""
    bit = LShR(p * u(HASH), hash_shift(words) - (1 if mutant == "page_bit_hash_shift55" else 0))
    word = LShR(bit, 5 if mutant == "page_bit_word_shift5" else 6)
    mask = u(1) << (bit & u(31 if mutant == "page_bit_mask_bits32" else 63))
    return bit, word, mask


def check_page_bit(mutant=None, words=4):
    """PAGE_BIT: each of the `64 W` hash values has a bit of its own, in bounds: `word < W`,
    `mask` one bit, and two pages share (word, mask) only with the same hash value."""
    s = Solver()
    p, q = BitVec("p", U64), BitVec("q", U64)
    bp, wp, mp = page_bit(p, mutant, words)
    bq, wq, mq = page_bit(q, mutant, words)
    one_bit = And(mp != u(0), mp & (mp - 1) == u(0))
    s.add(Not(And(ULT(wp, u(words)), one_bit, Implies(And(wp == wq, mp == mq), bp == bq))))
    return s.check()


def span_of(start, end, mutant=None):
    """`span`: (kind, first, count); kind 0 (no bits), 1 (every bit), 2 (pages
    first..first + count, every bit from 256 pages). u64 arithmetic as Rust's."""
    kind = If(end == u(0), 0, If(ULE(end, start), 1, 2))
    if mutant == "page_zero_end_all":
        kind = If(end == u(0), 1, If(ULE(end, start), 0, 2))
    first = LShR(start, SHIFT)
    last = LShR(end - (u(2) if mutant == "page_drops_last_byte" else u(1)), SHIFT)
    if mutant == "page_last_byte_end":
        last = first
    return kind, first, last - first + 1


def check_page(mutant=None, words=4):
    """overlap(a, b) => `b.may_meet` over the `Pages` `a.add` filled. Exact on pages: the
    page sets of the two spans meet, or one sets every bit and the other one. Then through
    `page_bit`: a page both spans hold, added to arbitrary words, is found by the lookup,
    and every-bit words meet any added page."""
    s = Solver()
    s1, e1, s2, e2 = (BitVec(n, U64) for n in ("s1", "e1", "s2", "e2"))
    s.add(gpu_overlaps(s1, e1, s2, e2))
    ka, fa, ca = span_of(s1, e1, mutant)
    kb, fb, cb = span_of(s2, e2, mutant)
    bits = 64 * words
    all_a = Or(ka == 1, And(ka == 2, UGE(ca, u(bits))))
    all_b = Or(kb == 1, And(kb == 2, UGE(cb, u(bits))))
    some_a = Or(all_a, And(ka == 2, ca != u(0)))
    some_b = Or(all_b, And(kb == 2, cb != u(0)))
    w = If(ULT(fa, fb), fb, fa)
    # Both spans hold page `w` (the higher first page) iff their page intervals meet.
    shared = And(ka == 2, kb == 2, Not(all_a), Not(all_b), ULT(w, fa + ca), ULT(w, fb + cb))
    pages_meet = Or(And(all_a, some_b), And(all_b, some_a), shared)
    s.push()
    s.add(Not(pages_meet))
    r = s.check()
    s.pop()
    if r != unsat:
        return r
    # Through `page_bit`, `a` the set (`add`) and `b` the query (`may_meet`). A shared page
    # `w`: added to any other bits, the lookup finds it. Otherwise one side is every bit
    # (`[u64::MAX; 4]`, or a query of 256+ pages that asks for any bit set): the other's
    # first page has an in-bounds bit.
    held = [BitVec(f"a{i}", U64) for i in range(words)]
    _, word, mask = page_bit(w, mutant, words)
    added = [If(word == u(i), held[i] | mask, held[i]) for i in range(words)]
    hit = And(ULT(word, u(words)), Or([And(word == u(i), added[i] & mask != u(0)) for i in range(words)]))

    def lands(page):
        _, wd, mk = page_bit(page, mutant, words)
        return And(ULT(wd, u(words)), mk != u(0))

    s.add(Not(If(shared, hit, If(all_b, If(all_a, BoolVal(True), lands(fa)), lands(fb)))))
    r = s.check()
    if r != unsat:
        return r
    # `span`'s count never wraps: start < end => last - first + 1 in 1..=2^48.
    s = Solver()
    s.add(ULT(s1, e1))
    c = LShR(e1 - 1, SHIFT) - LShR(s1, SHIFT) + 1
    s.add(Or(c == u(0), ULT(u(1 << 48), c), ULT(LShR(e1 - 1, SHIFT), LShR(s1, SHIFT))))
    return s.check()


# ---------------------------------------------------------------- SCAN

M, K = 4, 3  # wave accesses, next accesses
R, W, A = 0, 1, 2


def check_scan(mutant=None):
    s = Solver()
    wk = [Int(f"wk{i}") for i in range(M)]
    nk = [Int(f"nk{j}") for j in range(K)]
    for x in wk + nk:
        s.add(x >= 0, x <= 2)
    ov = [[Bool(f"ov{j}_{i}") for i in range(M)] for j in range(K)]  # Row::overlaps (ROW)
    cm = [[Bool(f"cm{j}_{i}") for i in range(M)] for j in range(K)]  # maps commute (atomic pairs)
    unknown_w, unknown_n, any_read, texture = (Bool(n) for n in ("uw", "un", "ar", "tx"))

    def commutes(j, i):
        return Or(And(nk[j] == R, wk[i] == R), And(nk[j] == A, wk[i] == A, cm[j][i]))

    # Default: reasons in order, then the first n, first e with overlap and no commute.
    NONE = (IntVal(-1), IntVal(-1))

    def first_pair(conflict):
        res = NONE
        for j in reversed(range(K)):
            e = IntVal(-1)
            for i in reversed(range(M)):
                e = If(conflict(j, i), IntVal(i), e)
            res = (If(e >= 0, IntVal(j), res[0]), If(e >= 0, e, res[1]))
        return res

    def reasons(buffer):
        code = If(unknown_w, 1, If(unknown_n, 2, If(any_read, 3, If(texture, 4, 0))))
        return code, If(code == 0, buffer[0], IntVal(-1)), If(code == 0, buffer[1], IntVal(-1))

    default = reasons(first_pair(lambda j, i: And(ov[j][i], Not(commutes(j, i)))))

    # Page filters: any sound over-approximation (PAGE): a pair that overlaps passes.
    f_store = [Bool(f"fs{j}") for j in range(K)]
    f_all = [Bool(f"fa{j}") for j in range(K)]
    for j in range(K):
        for i in range(M):
            stored = wk[i] != R
            if mutant == "scan_stored_filter_from_reads":
                stored = wk[i] == R
            s.add(Implies(And(ov[j][i], stored), f_store[j]))
            s.add(Implies(ov[j][i], f_all[j]))

    def fast_conflict(j, i):
        read = nk[j] == R
        store_row = wk[i] != R
        if mutant == "scan_reads_skip_atomics":
            store_row = wk[i] == W
        read_hit = And(f_store[j], store_row, ov[j][i])
        if mutant == "scan_reads_all_rows_read_conflict":
            read_hit = And(f_all[j], ov[j][i])
        skip = And(nk[j] == A, wk[i] == A, cm[j][i])
        if mutant == "scan_atomic_no_kind":
            skip = And(nk[j] == A, cm[j][i])
        other_hit = And(f_all[j], ov[j][i], Not(skip))
        return If(read, read_hit, other_hit)

    if mutant == "scan_last_wave_pair":
        res = NONE
        for j in reversed(range(K)):
            e = IntVal(-1)
            for i in range(M):
                e = If(fast_conflict(j, i), IntVal(i), e)
            res = (If(e >= 0, IntVal(j), res[0]), If(e >= 0, e, res[1]))
        buffer = res
    else:
        buffer = first_pair(fast_conflict)
    if mutant == "scan_texture_after_buffer":
        code = If(unknown_w, 1, If(unknown_n, 2, If(any_read, 3, If(buffer[0] >= 0, 0, If(texture, 4, 0)))))
        fast = (code, If(code == 0, buffer[0], IntVal(-1)), If(code == 0, buffer[1], IntVal(-1)))
    else:
        fast = reasons(buffer)
    # DECIDE (`decide_inner`): the elision, the barrier, its scope and the narrow debt it
    # leaves, from the result and flags both paths share. `ends_narrow`: a barrier of
    # buffers alone came since the last of both scopes (`narrowed`) and the next dispatch
    # may reach a typed buffer view; it ends the wave whatever the scan found, before any
    # batch elision.
    narrow_on, wave_typed, next_typed, ends_batch, narrowed, can_elide = (
        Bool(n) for n in ("narrow", "wtyped", "ntyped", "ends", "narrowed", "elide"))

    def decide(r, drop_debt=False):
        found = Or(r[0] != 0, r[1] >= 0)
        is_buffer = And(r[0] == 0, r[1] >= 0)
        ends_narrow = BoolVal(False) if drop_debt else And(narrowed, next_typed)
        elided = And(is_buffer, Not(ends_narrow), can_elide)
        barrier = And(Not(elided), Or(ends_batch, ends_narrow, found))
        scope_narrow = And(barrier, narrow_on, is_buffer, Not(Or(wave_typed, next_typed)), Not(ends_batch))
        debt = If(barrier, scope_narrow, narrowed)
        return elided, barrier, scope_narrow, debt

    d_default = decide(default)
    d_fast = decide(fast, drop_debt=mutant == "decide_drops_ends_narrow")
    same = And(default[0] == fast[0], default[1] == fast[1], default[2] == fast[2],
               *[x == y for x, y in zip(d_default, d_fast)])
    # The debt's rule itself: past a barrier of buffers alone, a dispatch that may reach
    # a typed view gets a barrier of both scopes, with or without a conflicting pair.
    paid = Implies(And(narrowed, next_typed), And(d_fast[1], Not(d_fast[2]), Not(d_fast[3])))
    s.add(Not(And(same, paid)))
    return s.check()


# ---------------------------------------------------------------- DEDUP

KEYS = 3  # distinct keys among accesses
L0, NX = 2, 3  # wave list before the join, next accesses


def check_dedup(mutant=None, push=False, v2=False):
    """Join `next` into a list through the key filter and through the search; compare lists.
    Keys are small ints, kinds 0..2, an atomic map id; equality is (key, kind, map).
    `v2` (`V2Rows::join`): past the filter, the search walks the parallel 32-bit key vector
    (`keys`, key `i` of access `i`, a free hash of key and kind that may collide) and compares
    an access only at an equal key; each append pushes its key."""
    s = Solver()
    h = Function("h", BitVecSort(4), BitVecSort(4))  # any hash of the key
    hf = Function("hf", BitVecSort(4), BoolSort(), BitVecSort(4))
    kh = Function("kh", IntSort(), IntSort(), BitVecSort(2))  # `access_key`: free, colliding

    def acc(prefix):
        k, kind, m, ind, so = Int(f"{prefix}k"), Int(f"{prefix}kind"), Int(f"{prefix}m"), Bool(f"{prefix}i"), Bool(f"{prefix}s")
        s.add(k >= 0, k < KEYS, kind >= 0, kind <= 2, m >= 0, m <= 1)
        return [k, kind, If(kind == 2, m, IntVal(0)), ind, so]

    wave = [acc(f"w{i}") for i in range(L0)]
    nxt = [acc(f"n{j}") for j in range(NX)]
    # The wave list is deduplicated, as every join and push_from keeps it.
    for a in range(L0):
        for b in range(a + 1, L0):
            s.add(Not(And(wave[a][0] == wave[b][0], wave[a][1] == wave[b][1], wave[a][2] == wave[b][2])))
    wave_len = Int("wlen")
    s.add(wave_len >= 0, wave_len <= L0)
    # push_from: a prefix of the list may have been pushed past the filter (stale).
    stale = Bool("stale") if push else BoolVal(False)

    def bit(a):
        key = If(a[0] == 0, BitVecVal(0, 4), If(a[0] == 1, BitVecVal(1, 4), BitVecVal(2, 4)))
        return hf(key, a[3]) if mutant == "dedup_hash_flags" else h(key)

    def eq(a, b, kind_blind=False):
        if kind_blind:
            return a[0] == b[0]
        return And(a[0] == b[0], a[1] == b[1], a[2] == b[2])

    def key(a):
        return kh(a[0], a[1])

    def run(fast):
        lst = [(IntVal(i) < wave_len, list(wave[i])) for i in range(L0)]
        # `v2`: the key vector, in step with the list (`dedup_keys_desynced`: off by one).
        if mutant == "dedup_keys_desynced":
            keys = [key(wave[(i + 1) % L0]) for i in range(L0)]
        else:
            keys = [key(wave[i]) for i in range(L0)]
        # The filter's bits (a predicate over the 16 hash values): every listed key's,
        # unless the list was pushed past it (stale: it saw none of them).
        bloom = [BoolVal(False)] * 16
        for live, a in lst:
            b = bit(a)
            bloom = [Or(bloom[v], And(live, Not(stale), b == BitVecVal(v, 4))) for v in range(16)]
        valid = Not(stale) if push else BoolVal(True)
        for n in nxt:
            nb = bit(n)
            seen = Or([And(bloom[v], nb == BitVecVal(v, 4)) for v in range(16)])
            unseen = And(valid, Not(seen)) if (fast and not (push and mutant == "push_ignores_stale")) else (
                Not(seen) if fast else BoolVal(False))
            # first equal live entry
            found = BoolVal(False)
            new = []
            for i, (live, a) in enumerate(lst):
                same = eq(a, n, fast and mutant == "dedup_kind_blind")
                if fast and v2:
                    # Only an equal key is compared (`dedup_key_trusted`: an equal key merges).
                    keyed = keys[i] == key(n)
                    same = keyed if mutant == "dedup_key_trusted" else And(keyed, same)
                hit = And(live, Not(found), Not(unseen), same)
                a2 = [a[0], a[1], a[2], Or(a[3], And(hit, n[3])), And(a[4], Or(Not(hit), n[4]))]
                new.append((live, a2))
                found = Or(found, hit)
            lst = new + [(Not(found), list(n))]
            # An append pushes its key (`dedup_keys_not_pushed`: the vector lags the list, a
            # stale key in the appended slot).
            keys = keys + [key(wave[0]) if mutant == "dedup_keys_not_pushed" else key(n)]
            if not (fast and mutant == "dedup_no_insert"):
                bloom = [Or(bloom[v], And(Not(found), nb == BitVecVal(v, 4))) for v in range(16)]
        return lst

    a, b = run(False), run(True)
    diffs = []
    # Lists are positional with liveness; compare liveness and fields per slot (appends
    # occupy the same slots in both runs when the found flags agree, which the equality forces).
    for (la, xa), (lb, xb) in zip(a, b):
        diffs.append(la != lb)
        diffs.append(And(la, Or([xa[f] != xb[f] for f in range(5)])))
    s.add(Or(diffs))
    return s.check()


# ---------------------------------------------------------------- W12-190: ONE_PAGE

U16_NONE, U16_MANY = 0xFFFF, 0xFFFE


def check_one_page(mutant=None, words=64):
    """`one_page` against `span`: NONE iff end == 0; a bit iff one page, that page's
    `page_index::<WIDE>` (< 4,096); MANY otherwise (delegating to the range's `add`/`may_meet`)."""
    s = Solver()
    start, end = BitVec("s", U64), BitVec("e", U64)
    kind, first, count = span_of(start, end)
    index = LShR(first * u(HASH), 48 if mutant == "one_page_index_shift48" else hash_shift(words))
    if mutant == "one_page_inverted_none":
        kind = If(end == u(0), 0, If(ULE(end, start), 0, 2))
    one = count == u(1)
    if mutant == "one_page_first_of_many":
        one = BoolVal(True)
    code = If(kind == 0, u(U16_NONE), If(And(kind == 2, one), index, u(U16_MANY)))
    # The spec, from `span` itself.
    k0, f0, c0 = span_of(start, end)
    is_bit = And(code != u(U16_NONE), code != u(U16_MANY))
    spec = And(
        (code == u(U16_NONE)) == (k0 == 0),
        Implies(is_bit, And(k0 == 2, c0 == u(1), code == LShR(f0 * u(HASH), hash_shift(words)),
                            ULT(code, u(64 * words)))),
        Implies(And(k0 == 2, c0 == u(1)), is_bit),
    )
    s.add(Not(spec))
    return s.check()


# ---------------------------------------------------------------- W12-190: PROBE

def check_probe(mutant=None, decisions=3):
    """Probe lifetime across decisions of one recycled list. State: the wave's index, the
    probes' contents (a dispatch id, -1 none), `ready`, and the room they were filled for
    (`probe_keyed_by_room`: every dispatch is built in the same room at the same length)."""
    s = Solver()
    idx = Bool("idx0")
    probe, ready, keyed = IntVal(-1), BoolVal(False), BoolVal(False)
    ok = []

    def prepare(d, probe, ready, keyed):
        if mutant == "probe_keyed_by_room":
            fresh = Not(keyed)
            return If(fresh, d, probe), BoolVal(True), BoolVal(True)
        return If(ready, probe, d), BoolVal(True), keyed

    for i in range(decisions):
        d = IntVal(i)
        barrier, promote = Bool(f"barrier{i}"), Bool(f"promote{i}")
        scanned = Not(idx)
        # The scan of a wave without index prepares and reads the probes.
        p2, r2, k2 = prepare(d, probe, ready, keyed)
        probe, ready, keyed = If(scanned, p2, probe), If(scanned, r2, ready), If(scanned, k2, keyed)
        ok.append(Implies(scanned, probe == d))
        # A barrier drops the index (into the spare) and the wave's rows, not the probes.
        idx = And(idx, Not(barrier))
        if mutant == "probe_barrier_empties":
            probe = If(barrier, IntVal(-1), probe)
        # The join of a wave without index reads them, prepared now if not yet.
        joined = Not(idx)
        p2, r2, k2 = prepare(d, probe, ready, keyed)
        probe, ready, keyed = If(joined, p2, probe), If(joined, r2, ready), If(joined, k2, keyed)
        ok.append(Implies(joined, probe == d))
        idx = Or(idx, And(joined, promote))
        if mutant == "probe_never_done":
            pass
        elif mutant == "probe_done_unindexed":
            ready = If(idx, ready, BoolVal(False))
        else:
            ready = BoolVal(False)
    s.add(Not(And(ok)))
    return s.check()


# ---------------------------------------------------------------- W12-190: COVER + SPARE

OPS, NKEYS = 6, 3


def check_cover(mutant=None):
    """One list under `push_from` (filter), joins, clears, truncate to one, a wave's reset and
    recycle, against the plain list. Lists hold up to OPS keys (slots with liveness). The
    filter changes as Rust changes it: `covers` (its shrink reset) and `insert` on a
    `push_from` alone, `forget` on a join, `Dedup::clear` on a wave's reset, a new filter on
    recycle; a raw clear or truncate leaves it as it was."""
    s = Solver()
    h = Function("h", BitVecSort(3), BitVecSort(3))  # any key hash onto 8 filter bits
    STALE = 1 << 32  # `forget`: `len = u32::MAX`, past any list

    def hb(k):
        return h(If(k == 0, BitVecVal(0, 3), If(k == 1, BitVecVal(1, 3), BitVecVal(2, 3))))

    # Lists as (length, slots); ref is the plain list, fast the filtered one with its room.
    ref = (IntVal(0), [IntVal(-1)] * OPS)
    fast = (IntVal(0), [IntVal(-1)] * OPS)
    bloom = [BoolVal(False)] * 8
    dlen = IntVal(0)
    ok = []

    def holds(lst, k):
        n, slots = lst
        return Or([And(IntVal(i) < n, slots[i] == k) for i in range(OPS)])

    def append(lst, k):
        n, slots = lst
        return n + 1, [If(n == IntVal(i), k, slots[i]) for i in range(OPS)]

    for t in range(OPS):
        op, k = Int(f"op{t}"), Int(f"k{t}")
        s.add(op >= 0, op <= 5, k >= 0, k < NKEYS)
        # 0 push_from, 1 a join (pushes past the filter), 2 a raw clear of the list,
        # 3 truncate to one, 4 recycle, 5 a wave's reset (list and filter cleared).
        n = fast[0]
        # `covers`, run by push_from alone.
        if mutant == "cover_shrink_unguarded":
            reset = BoolVal(False)
            covered = dlen == n
        else:
            reset = And(op == 0, dlen > n)
            covered = If(reset, n == 0, dlen == n)
        bloom0 = [And(b, Not(reset)) for b in bloom]
        dlen0 = If(reset, IntVal(0), dlen)
        kb = hb(k)
        seen = Or([And(bloom0[v], kb == BitVecVal(v, 3)) for v in range(8)])
        unseen = And(covered, Not(seen))
        # The filter's skip is sound: an unseen key is not in the list.
        ok.append(Implies(And(op == 0, unseen), Not(holds(fast, k))))
        pushed = Or(op == 1, And(op == 0, Not(holds(fast, k))))
        insert = And(op == 0, covered, Not(holds(fast, k)))
        after_push = append(fast, k)
        new_bloom = [Or(bloom0[v], And(insert, kb == BitVecVal(v, 3))) for v in range(8)]
        new_dlen = If(insert, dlen0 + 1, dlen0)
        trunc = (If(n > 1, IntVal(1), n), fast[1])
        # Recycled: a new list in the old room, cleared (`spare_not_cleared`: kept).
        recycled = (n if mutant == "spare_not_cleared" else IntVal(0), fast[1])
        fast_n = If(op <= 1, If(pushed, after_push[0], n), If(op == 3, trunc[0], If(op == 4, recycled[0], IntVal(0))))
        fast_slots = [If(And(op <= 1, pushed), after_push[1][i], fast[1][i]) for i in range(OPS)]
        fast = (fast_n, fast_slots)
        # A join forgets the filter (`join_keeps_filter`: it does not); a wave's reset and a
        # recycled list (a new `DispatchAccess`) start with an empty one.
        joined = If(op == 1, dlen0 if mutant == "join_keeps_filter" else IntVal(STALE), new_dlen)
        fresh = Or(op == 4, op == 5)
        bloom = [If(fresh, BoolVal(False), If(op == 0, new_bloom[v], bloom0[v])) for v in range(8)]
        dlen = If(fresh, IntVal(0), If(op <= 1, joined, dlen0))
        # The plain list.
        rn = ref[0]
        rpushed = Or(op == 1, And(op == 0, Not(holds(ref, k))))
        rafter = append(ref, k)
        ref_n = If(op <= 1, If(rpushed, rafter[0], rn), If(op == 3, If(rn > 1, IntVal(1), rn), IntVal(0)))
        ref = (ref_n, [If(And(op <= 1, rpushed), rafter[1][i], ref[1][i]) for i in range(OPS)])
        ok.append(fast[0] == ref[0])
        ok.extend(Implies(IntVal(i) < ref[0], fast[1][i] == ref[1][i]) for i in range(OPS))
    s.add(Not(And(ok)))
    return s.check()


def check_spare(mutant=None, steps=5):
    """`keep_spare` / `take_spare` over any sequence: the room is held by one list at most
    (the spare or a list), empty when taken, at most INDEX_AT."""
    s = Solver()
    index_at = 1024
    spare_cap, spare_len = IntVal(0), IntVal(0)
    holders = IntVal(0)  # holders of the one recycled room besides the list that keeps it
    ok = []
    for t in range(steps):
        op, cap, length = Bool(f"keep{t}"), Int(f"cap{t}"), Int(f"len{t}")
        s.add(cap >= 0, length >= 0, length <= cap)
        keep_ok = And(cap != 0, cap <= index_at) if mutant != "spare_keeps_oversize" else cap != 0
        kept_len = length if mutant == "spare_not_cleared" else IntVal(0)
        # keep: the list gives its room up (it held it alone).
        k_cap, k_len, k_holders = If(keep_ok, cap, spare_cap), If(keep_ok, kept_len, spare_len), If(keep_ok, IntVal(1), holders)
        # take: a new list holds the room; the spare is left empty.
        took = spare_cap != 0
        ok.append(Implies(And(Not(op), took), spare_len == 0))
        if mutant == "spare_take_leaves":
            t_cap, t_len, t_holders = spare_cap, spare_len, If(took, holders + 1, holders)
        else:
            t_cap, t_len, t_holders = IntVal(0), IntVal(0), IntVal(0)
        spare_cap, spare_len, holders = If(op, k_cap, t_cap), If(op, k_len, t_len), If(op, k_holders, t_holders)
        ok.append(And(holders <= 1, spare_cap <= index_at))
    s.add(Not(And(ok)))
    return s.check()


# ---------------------------------------------------------------- W12-190: INTERN

def check_intern(mutant=None, calls=3):
    """`MapRef::new` over a sequence of maps (contents 0..2, hash free): two handles are
    the same pointer exactly when their maps are equal."""
    s = Solver()
    hsh = Function("hash", IntSort(), IntSort())
    maps = [Int(f"m{i}") for i in range(calls)]
    for m in maps:
        s.add(m >= 0, m <= 2)
    stored = []  # (content, pointer)
    ptrs = []
    for i, m in enumerate(maps):
        ptr = IntVal(100 + i)
        for content, p in reversed(stored):
            if mutant == "intern_no_lookup":
                break
            match = hsh(content) == hsh(m) if mutant == "intern_by_hash" else content == m
            ptr = If(match, p, ptr)
        stored.append((m, ptr))
        ptrs.append(ptr)
    s.add(Not(And([(ptrs[a] == ptrs[b]) == (maps[a] == maps[b]) for a in range(calls) for b in range(calls)])))
    return s.check()


PROPS = [
    ("ROW", lambda m: check_row(m), ["row_sentinel_one", "row_le"]),
    *((f"PAGE_BIT(W={w})", lambda m, w=w: check_page_bit(m, w), [
        "page_bit_word_shift5", "page_bit_hash_shift55", "page_bit_mask_bits32"]) for w in WORDS),
    *((f"PAGE(W={w})", lambda m, w=w: check_page(m, w), [
        "page_zero_end_all", "page_last_byte_end", "page_drops_last_byte",
        "page_bit_word_shift5", "page_bit_hash_shift55"]) for w in WORDS),
    ("SCAN+DECIDE", lambda m: check_scan(m), [
        "scan_reads_all_rows_read_conflict", "scan_reads_skip_atomics", "scan_atomic_no_kind",
        "scan_texture_after_buffer", "scan_stored_filter_from_reads", "scan_last_wave_pair",
        "decide_drops_ends_narrow"]),
    ("DEDUP(join)", lambda m: check_dedup(m, push=False), ["dedup_no_insert", "dedup_kind_blind", "dedup_hash_flags"]),
    ("DEDUP(join v2)", lambda m: check_dedup(m, push=False, v2=True), [
        "dedup_no_insert", "dedup_keys_not_pushed", "dedup_keys_desynced", "dedup_key_trusted"]),
    ("DEDUP(push_from)", lambda m: check_dedup(m, push=True), ["push_ignores_stale"]),
    ("ONE_PAGE", lambda m: check_one_page(m), [
        "one_page_first_of_many", "one_page_inverted_none", "one_page_index_shift48"]),
    ("PROBE", lambda m: check_probe(m), [
        "probe_never_done", "probe_barrier_empties", "probe_done_unindexed", "probe_keyed_by_room"]),
    ("COVER", lambda m: check_cover(m), [
        "cover_shrink_unguarded", "join_keeps_filter", "spare_not_cleared"]),
    ("SPARE", lambda m: check_spare(m), ["spare_take_leaves", "spare_keeps_oversize", "spare_not_cleared"]),
    ("INTERN", lambda m: check_intern(m), ["intern_no_lookup", "intern_by_hash"]),
]


def main():
    ok = True
    for name, check, mutants in PROPS:
        r = check(None)
        holds = r == unsat
        ok &= holds
        print(f"{name:<18} {'HOLDS' if holds else 'FAIL: ' + str(r)}")
        for m in mutants:
            r = check(m)
            killed = r == sat
            ok &= killed
            print(f"  mutant {m:<36} {'killed' if killed else 'SURVIVED: ' + str(r)}")
    print("ALL PROVED, ALL MUTANTS KILLED" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
