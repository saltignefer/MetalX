#!/usr/bin/env python3
"""W12-243 VICTORY_METAL_DEFERRED_ORDINARY_V3: exhaustive state search of the
refresh-ahead helper and the submit thread sharing the heaps lock, with the
switch off (as at c25d2d1a) and on, plus mutation kills. Pure Python, no
dependencies; writes nothing.

Code it stands for (MAP.md has the line-level map):
  - helper (`refresh_ahead_pool` in metal/pure_slots.rs, the buffer loop in
    metal.rs): `yield_to_submit` (bounded: YIELD_LIMIT), `lock_for_batch`
    (`acquire_politely`: try only, a batch given up while the submit thread
    waits is its), the `taken(job)` check under the lock, `Holds::take`
    (holds of up to 2 slots here), a `DemandCut` hold (one slot per step;
    V3 may cut before the first), `give_back_unserved`, then the stamps of
    the slots written published only if `heap_epoch` is the hold's, and
    `release`.
  - submit thread: `metal_deferred_ordinary_v3::intent()` raised before the
    slot sync (V3 only), the mailbox taking the job (`note_taken`), the
    boundary's `heaps_lock::lock` (`try_lock`; else `submit_wants`, then with
    V3 `spin_lock`, then the blocking lock), per slot `slot_holds` (the
    stamp names the slot's current record; `take_ahead` only counts) or a
    write of the answer and its stamp, the lock let go, the intent dropped
    after `view_heaps`.
  - world: the title rewrites a descriptor (new record key; its stamp is
    invalidated, `note_title_write`) only before the job is taken (D3D12
    ordering); an eviction makes every entry resolved before it stale,
    invalidates the stamps published so far and moves `heap_epoch`, with
    no heaps lock (`texture_released`), outside the boundary's hold.

Properties, over every interleaving:
  Exclusive  never two holders of the heaps lock.
  Correct    when the boundary lets the lock go, every slot's entry is the
             answer for its current record and memory, and every stamp
             names the slot's current record only over such an entry.
  Same       the set of (entries, stamps) the boundary can end with is the
             same with V3 as off: the switch changes who writes and when,
             never what.
  Done       every run ends with the boundary done and the helper finished
             (no deadlock, the helper's waits are bounded).
Each mutation must break the property named with it.

usage: check.py [--slots N] [--quiet] [--root REPO]
"""

import argparse
import os
import sys
from collections import deque

YIELD_BUDGET = 2  # helper yields before it goes ahead anyway (YIELD_LIMIT)
HOLD = 2          # slots per helper hold


def answer(key, gen):
    return (key, gen)


FIELDS = ("keys", "gen", "epoch", "entries", "stamps", "marks", "lock", "wants", "intent", "taken",
          "rewrites", "evicts", "hpc", "hat", "hbatch", "hserved", "he0", "hyield", "hwritten", "spc", "sidx")


class Model:
    def __init__(self, slots, v3, mutant=None):
        self.n = slots
        self.v3 = v3
        self.mut = mutant

    def init(self):
        n = self.n
        return dict(keys=(0,) * n, gen=0, epoch=0, entries=(None,) * n, stamps=(None,) * n, marks=(False,) * n,
                    lock=None, wants=False, intent=False, taken=False, rewrites=0, evicts=0,
                    hpc="yield", hat=0, hbatch=0, hserved=0, he0=0, hyield=0, hwritten=(),
                    spc="pre", sidx=0)

    @staticmethod
    def freeze(d):
        return tuple(d[f] for f in FIELDS)

    @staticmethod
    def thaw(t):
        return dict(zip(FIELDS, t))

    def succ(self, s):
        n = self.n
        out = []

        def mk(**kw):
            d = dict(s)
            d.update(kw)
            return d

        def put(tup, i, v):
            lst = list(tup)
            lst[i] = v
            return tuple(lst)

        in_boundary = s["lock"] == "S"
        # ---- world ----
        if not s["taken"] and s["rewrites"] < 1:
            for i in range(n):
                keys = put(s["keys"], i, s["keys"][i] + 1)
                out.append(("rewrite", mk(keys=keys, stamps=put(s["stamps"], i, None), rewrites=s["rewrites"] + 1)))
        if s["evicts"] < 1 and not in_boundary:
            out.append(("evict", mk(gen=s["gen"] + 1, epoch=s["epoch"] + 1, stamps=(None,) * n, evicts=s["evicts"] + 1)))

        # ---- submit thread ----
        spc = s["spc"]
        if spc == "pre":
            out.append(("s_intent", mk(intent=self.v3, spc="take")))
        elif spc == "take":
            out.append(("s_take", mk(taken=True, spc="lock")))
        elif spc == "lock":
            if s["lock"] is None:
                out.append(("s_trylock", mk(lock="S", spc="boundary", sidx=0)))
            else:
                out.append(("s_wants", mk(wants=True, spc="wait")))
        elif spc == "wait":
            # Spin (V3) and block both end only with the lock free and taken.
            if s["lock"] is None or (self.v3 and self.mut == "spin_unchecked"):
                out.append(("s_acquire", mk(lock="S", wants=False, spc="boundary", sidx=0)))
        elif spc == "boundary":
            i = s["sidx"]
            if i < n:
                key = s["keys"][i]
                holds = s["stamps"][i] == key
                if self.mut == "mark_trusted" and s["marks"][i]:
                    holds = True
                marks = put(s["marks"], i, False)  # take_ahead
                if holds:
                    out.append(("s_hit", mk(marks=marks, sidx=i + 1)))
                else:
                    out.append(("s_write", mk(entries=put(s["entries"], i, answer(key, s["gen"])),
                                              stamps=put(s["stamps"], i, key), marks=marks, sidx=i + 1)))
            else:
                out.append(("s_release", mk(lock=None, spc="views")))
        elif spc == "views":
            out.append(("s_views", mk(intent=False, spc="done")))

        # ---- helper ----
        hpc = s["hpc"]
        waiting_now = s["wants"] or s["intent"]  # submit_waiting_now; intent is only raised with V3
        if hpc == "yield":
            if s["hat"] >= n:
                out.append(("h_finish", mk(hpc="done")))
            elif waiting_now and s["hyield"] < YIELD_BUDGET:
                out.append(("h_yield", mk(hyield=s["hyield"] + 1)))
            else:
                out.append(("h_try", mk(hpc="try", hyield=0)))
        elif hpc == "try":
            if s["wants"]:
                # acquire_politely sees the submit thread waiting and, out of
                # tries, leaves the batch to it (Holds::skip).
                out.append(("h_skip", mk(hat=min(n, s["hat"] + HOLD), hpc="yield")))
            elif s["lock"] is None:
                out.append(("h_lock", mk(lock="H", hpc="taken_check")))
            else:
                out.append(("h_retry", mk(hpc="yield")))
        elif hpc == "taken_check":
            if s["taken"]:
                out.append(("h_late", mk(lock=None, hpc="done")))
            else:
                out.append(("h_take", mk(hpc="serve", hbatch=min(n - s["hat"], HOLD), hserved=0, he0=s["epoch"], hwritten=())))
        elif hpc == "serve":
            served = s["hserved"]
            left = s["hbatch"] - served
            # DemandCut: on with V3 (or AHEAD_DEMAND_YIELD, off here as in
            # the measured run); V3 also asks before the first slot.
            cut = self.v3 and left > 0 and waiting_now and (served > 0 or self.mut != "no_first_cut")
            if cut:
                if self.mut == "cut_marks_unserved" and served == 0:
                    i = s["hat"]
                    out.append(("h_cut", mk(stamps=put(s["stamps"], i, s["keys"][i]), marks=put(s["marks"], i, True),
                                            hpc="end", hbatch=served)))
                else:
                    out.append(("h_cut", mk(hpc="end", hbatch=served)))
            elif left > 0:
                i = s["hat"] + served
                key = s["keys"][i]
                out.append(("h_write", mk(entries=put(s["entries"], i, answer(key, s["gen"])), hserved=served + 1,
                                          hwritten=s["hwritten"] + ((i, key),))))
            else:
                out.append(("h_end", mk(hpc="end")))
        elif hpc == "end":
            stamps, marks = s["stamps"], s["marks"]
            if s["epoch"] == s["he0"] or self.mut == "publish_moved":
                for i, key in s["hwritten"]:
                    stamps = put(stamps, i, key)
                    marks = put(marks, i, True)
            # give_back_unserved: the next hold starts at the first slot not served.
            out.append(("h_release", mk(stamps=stamps, marks=marks, lock=None, hat=s["hat"] + s["hserved"],
                                        hbatch=0, hserved=0, hwritten=(), hpc="yield")))
        return out

    def explore(self):
        start = self.freeze(self.init())
        seen = {start}
        queue = deque([start])
        ends = set()
        bad = []
        while queue:
            t = queue.popleft()
            s = self.thaw(t)
            nxt = self.succ(s)
            if not nxt:
                if not (s["spc"] == "done" and s["hpc"] == "done"):
                    bad.append(("Done", s))
                continue
            for label, d in nxt:
                if label == "s_release":
                    n = self.n
                    ok = all(s["entries"][i] == answer(s["keys"][i], s["gen"]) for i in range(n))
                    ok = ok and all(s["stamps"][i] != s["keys"][i] or s["entries"][i] == answer(s["keys"][i], s["gen"])
                                    for i in range(n))
                    if not ok:
                        bad.append(("Correct", s))
                    ends.add((s["entries"], s["stamps"], s["keys"], s["gen"]))
                if label in ("s_trylock", "s_acquire", "h_lock") and s["lock"] is not None:
                    bad.append(("Exclusive", s))
                f = self.freeze(d)
                if f not in seen:
                    seen.add(f)
                    queue.append(f)
        return seen, ends, bad


MUTANTS = [
    ("publish_moved", "Correct", "the helper publishes its stamps though heap_epoch moved during the hold"),
    ("cut_marks_unserved", "Correct", "a hold cut before its first slot publishes and marks a slot it never wrote"),
    ("spin_unchecked", "Exclusive", "the submit thread's spin takes the lock without a try_lock that succeeded"),
    ("mark_trusted", "Correct", "the boundary takes a slot marked ahead as held without its stamp"),
]


def run(slots, quiet):
    ok = True
    base_states, base_ends, base_bad = Model(slots, v3=False).explore()
    v3_states, v3_ends, v3_bad = Model(slots, v3=True).explore()
    for name, bad, states in (("off", base_bad, base_states), ("v3", v3_bad, v3_states)):
        if bad:
            ok = False
            print(f"FAIL {slots} slots {name}: {bad[0][0]} at {bad[0][1]}")
        elif not quiet:
            print(f"ok   {slots} slots {name}: {len(states)} states; Exclusive, Correct, Done hold")
    if base_ends != v3_ends:
        ok = False
        print(f"FAIL {slots} slots Same: off {len(base_ends)} end states, v3 {len(v3_ends)}")
    elif not quiet:
        print(f"ok   {slots} slots Same: {len(v3_ends)} boundary end states, equal off and v3")
    killed = 0
    for mutant, prop, why in MUTANTS:
        _, _, bad = Model(slots, v3=True, mutant=mutant).explore()
        props = {p for p, _ in bad}
        if prop in props:
            killed += 1
            if not quiet:
                print(f"kill {slots} slots {mutant}: {prop} ({why})")
        else:
            ok = False
            print(f"LIVE {slots} slots {mutant}: {prop} not broken ({why}); broke {sorted(props)}")
    # Not a bug: without the first-slot cut V3 only waits longer.
    _, ends, bad = Model(slots, v3=True, mutant="no_first_cut").explore()
    if bad or ends != base_ends:
        ok = False
        print(f"FAIL {slots} slots no_first_cut should stay safe")
    print(f"{'PASS' if ok else 'FAIL'}: {slots} slots, mutants killed {killed}/{len(MUTANTS)}")
    return ok


# The source facts the model rests on (MAP.md): each must still be in the
# file named, or the model no longer stands for the code.
BINDINGS = [
    ("crates/victory-gpu/src/backend/metal_refresh_ahead.rs",
     "if self.on && (self.first || self.served.get() > 0) && !self.slots.as_slice().is_empty() && (self.waiting)() { return None; }"),
    ("crates/victory-gpu/src/backend/metal_refresh_ahead.rs",
     "SUBMIT_WAITING.load(Ordering::Relaxed) != 0 || super::metal_deferred_ordinary_v3::intent_now()"),
    ("crates/victory-gpu/src/backend/metal_refresh_ahead.rs",
     "if !(waiting || intent_now()) || start.elapsed() >= YIELD_LIMIT { break; }"),
    ("crates/victory-gpu/src/backend/metal_refresh_ahead.rs", "self.at = self.at.saturating_sub(left);"),
    ("crates/victory-gpu/src/backend/metal/pure_slots.rs", "let demand = ahead::hold_cuts();"),
    ("crates/victory-gpu/src/backend/metal/pure_slots.rs", "if pass.epoch == self.heap_epoch.load(Ordering::Acquire) {"),
    ("crates/victory-gpu/src/backend/metal/pure_slots.rs", "if ahead::taken(job) {"),
    ("crates/victory-gpu/src/backend/metal/descriptor_sync.rs", "let demand = ahead::hold_cuts();"),
    ("crates/victory-gpu/src/backend/metal/heaps_lock.rs",
     "if submit && let Some(guard) = super::super::metal_deferred_ordinary_v3::spin_lock(|| try_recovering(heaps)) {"),
    ("crates/victory-gpu/src/backend/metal_deferred_ordinary_v3.rs", "if let Some(guard) = try_acquire() { return Some(guard); }"),
    ("crates/victory-gpu/src/backend/metal_render.rs", "let slot_sync_intent = super::metal_deferred_ordinary_v3::intent();"),
    ("crates/victory-gpu/src/backend/metal_render.rs", "drop(slot_sync_intent);"),
]


def bound(root):
    ok = True
    for rel, text in BINDINGS:
        path = os.path.join(root, rel)
        try:
            with open(path, encoding="utf-8") as f:
                found = text in f.read()
        except OSError:
            found = False
        if not found:
            ok = False
            print(f"UNBOUND {rel}: {text}")
    if ok:
        print(f"ok   bindings: {len(BINDINGS)} source facts found")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    args = ap.parse_args()
    ok = bound(args.root)
    ok = all([run(n, args.quiet) for n in range(1, args.slots + 1)]) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
