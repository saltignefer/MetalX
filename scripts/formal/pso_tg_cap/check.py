#!/usr/bin/env python3
"""W12-200 VICTORY_METAL_PSO_TG_CAP, proved with Z3, with mutation kills.

The lever sets `maxTotalThreadsPerThreadgroup` on MSC compute pipeline
descriptors to `victory_metal::msc::threadgroup_cap(threadgroup)`
(`crates/victory-metal/src/msc.rs`): the exact product of the host
threadgroup's dimensions when it is a whole number of 32-lane SIMD groups
no larger than 1024, else 0 (no hint, Metal's default).

Metal requires every dispatch with a pipeline to use at most the pipeline's
`maxTotalThreadsPerThreadgroup` threads per group. Three parts:

A  The cap function (Z3 over unbounded integers, dimensions in u32 range,
   the Rust `try_fold(1u64, u64::checked_mul)` with each step's overflow
   explicit): a nonzero cap is the exact thread count, a multiple of 32, at
   most 1024; the cap is nonzero for every such count (no lost hint); an off
   lever leaves the field 0 (the descriptor of before).

B  Bind/dispatch safety (Z3, bounded trace of K steps over symbolic
   pipelines whose caps satisfy part A's lemma, `cap = 0 or cap = count`):
   the backend makes each `MetalCompute` with `threadgroup =
   shader.threadgroup` and creates its pipeline with the same
   `shader.threadgroup` (`metal.rs::prepare_compute` / `archived_compute_pso`);
   the encoder's pipeline step loads that threadgroup into the encoder state
   (`metal_render.rs`, `Compute::Pipeline { threads_per_group }`), and every
   dispatch uses the state. Invariant at every dispatch: the bound pipeline's
   cap is 0 or at least the dispatched threads per group. The encoder starts
   with no pipeline and an arbitrary threadgroup (an earlier pipeline's).

   Metal may make a capped pipeline for fewer threads than asked (its own
   `maxTotalThreadsPerThreadgroup` E with 0 < E <= cap, a function's own
   limit). The post-create check (`msc::capped_pipeline_fits`, and the unix
   side of `VM_NewComputePipelineTgCap2` before it collects the pipeline)
   keeps a capped pipeline only when E >= cap, else makes it again without
   the cap (no cap of ours, as before the lever). The invariant is over the
   bound pipeline's effective limit.

C  Archive isolation: the `-tgcap` stems differ from every stem of a run
   without the lever (descriptors differ, lookups would only miss), and
   direct MSL compute stems are untouched.

D  Cache parity: the PSO failure fingerprint (`pso-failed.txt`) gains a tag
   only when the lever is on (a capped failure never skips the uncapped
   build; off keeps the fingerprint of before), and the launcher's warm
   stamp reads every off value of the lever (`0`, `off`, empty, ...) as
   unset and every on value (`1`, `on`, ` 1 `, ...) as the same `1`.

E  Bridge ABI: selector 29 reads `WMTComputePipelineInfo`, 32 bytes in
   every build; the cap crosses on selector 178 beside it, so an EXE and a
   victorymetal of other builds never read past each other's struct.

F  Mixed builds (exhaustive over every pairing of an old or new EXE,
   victorymetal.dll (8f6d54ec's took five arguments under the name a4289334
   gave six, so the six-argument export is `VM_NewComputePipelineTgCap2`),
   unix side (`victorymetal.so`: winemetal_unix's call table and, split, the
   proxy; 176 entries before W12-200, 179 after, a4289334's table answering
   selector 170 with the retired bit 0x100 that its proxy passed through
   unchecked) and
   split daemon, direct or split, Metal making the capped pipeline for the
   cap or for fewer threads): nothing indexes a call table past its end or
   calls a missing export, every pipeline Metal can make without the cap is
   made, and with every part new the cap is used. The path:
   `pso_tg_cap::enabled` (the export and `VM_ComputePipelineTgCapSupported`,
   which asks selector 170 `VM_ThreadQos` for `VM_THREAD_QOS_TG_CAP_E2E`,
   0x200, and takes that bit alone as the answer; 170 runs in a split proxy,
   which keeps the bit only when its own table and the daemon's,
   `SB_CTL_HELLO` a2, both hold 178), the thunk (that
   probe again, then the NTSTATUS of selector 178: the proxy still refuses
   it for a daemon whose a2 is below 179, an older daemon answers
   `STATUS_NOT_IMPLEMENTED` past its table), and
   `new_capped_compute_pipeline` (a refusal turns the cap off and the
   pipeline is made through selector 29).

G  Archive order (`archive/policy.rs::compute_pipeline`): a pipeline an
   earlier run made again without the cap is found by an uncapped lookup and
   never compiled again; a fitting capped one is built capped; off, one
   lookup and one build as before.

H  Persisted failures across mixed builds: an earlier run with every part
   new recorded a capped failure in `pso-failed.txt` (the capped
   fingerprint). Over every pairing of F, a run whose bridge cannot carry the
   cap reads the uncapped fingerprint (`enabled()` already off, the probe
   having asked the daemon) and makes the pipeline through selector 29,
   never `CACHED_PSO_FAILURE`; with every part new the failure stands. And
   a selector 170 call that does not ask for 0x200 (every ordinary
   `VM_ThreadQos`, title threads included) never starts the daemon.

Exit 0 iff the model holds and every mutant is killed.
"""

import sys

from z3 import And, If, Implies, Int, Ints, Not, Or, Solver, sat, unsat

LIMIT = 1024
SIMD = 32
U32 = 1 << 32
U64_MAX = (1 << 64) - 1
K = 6  # trace length for part B
PIPELINES = 3


def cap(x, y, z, mut=None):
    """(cap, true count) of `threadgroup_cap([x, y, z])` under mutant `mut`."""
    true_total = x * y * z
    xy = x * y
    over = Or(xy > U64_MAX, xy * z > U64_MAX)
    total = true_total
    if mut == "M1_u32_wrap":
        total, over = true_total % U32, False
    if mut == "M8_ignore_z":
        total, over = xy, xy > U64_MAX
    if mut == "M9_drop_overflow_check":
        # the product taken modulo 2^64 with no overflow report
        total, over = true_total % (U64_MAX + 1), False
    lo, hi, whole = total > 0, total <= LIMIT, total % SIMD == 0
    if mut == "M3_limit_2048":
        hi = total <= 2048
    if mut == "M4_any_size":
        whole = True
    value = total
    if mut == "M5_round_up":
        value, whole = (total + SIMD - 1) / SIMD * SIMD, True
    if mut == "M6_off_by_one":
        value = total - 1
    if mut == "M7_max_dim":
        value = If(x >= y, If(x >= z, x, z), If(y >= z, y, z))
    return If(And(Not(over), lo, hi, whole), value, 0), true_total


def dims(solver, names):
    vs = Ints(names)
    for v in vs:
        solver.add(v >= 0, v < U32)
    return vs


def part_a(mut):
    s = Solver()
    s.set("timeout", 60_000)
    x, y, z = dims(s, "x y z")
    c, true_total = cap(x, y, z, mut)
    if mut == "M9_drop_overflow_check":
        # Nonlinear wrap-around is beyond Z3's search here; pin the known
        # witness 320 * 107367629 * 536903681 = 2^64 + 64 (2^58 + 1 =
        # 5 * 107367629 * 536903681), which wraps to 64 threads.
        s.add(x == 320, y == 107367629, z == 536903681)
    exact = Implies(c != 0, And(c == true_total, c <= LIMIT, c % SIMD == 0))
    complete = Implies(And(true_total > 0, true_total <= LIMIT, true_total % SIMD == 0), c == true_total)
    on = Int("on")
    s.add(Or(on == 0, on == 1))
    field = If(on == 1, c, 0)
    if mut == "M10_off_still_caps":
        field = c
    off_identity = Implies(on == 0, field == 0)
    s.add(Not(And(exact, complete, off_identity)))
    return s.check()


def part_b(mut):
    """K steps; each is (kind, pipeline): kind 0 binds the pipeline, 1 dispatches.

    Pipeline i has a creation count G_i (its threadgroup's thread count) and a
    requested cap satisfying part A (`0` or `G_i`). Metal makes it for E_i
    threads, 0 < E_i <= the cap when capped; the post-create check keeps it
    only when E_i >= the cap, else the pipeline is made again uncapped (limit
    0: none of ours). Binding loads the MetalCompute's threadgroup (the
    backend sets it to the creation threadgroup) into the encoder state; a
    dispatch before any bind is never encoded.
    """
    s = Solver()
    s.set("timeout", 60_000)
    G = [Int(f"g{i}") for i in range(PIPELINES)]
    caps = [Int(f"c{i}") for i in range(PIPELINES)]
    made = [Int(f"e{i}") for i in range(PIPELINES)]
    limits = []
    for g, c, e in zip(G, caps, made):
        s.add(g >= 0)
        if mut == "M6_off_by_one":
            s.add(Or(c == 0, c == g - 1))
        else:
            s.add(Or(c == 0, c == g))
        # Metal never raises a cap, and may lower it
        s.add(Implies(c != 0, And(e > 0, e <= c)))
        if mut == "M15_skip_post_create_check":
            limits.append(If(c != 0, e, 0))
        else:
            limits.append(If(And(c != 0, e >= c), e, 0))
    bind_group = list(G)
    if mut == "M11_bind_other_pipelines_group":
        bind_group = [G[(i + 1) % PIPELINES] for i in range(PIPELINES)]
    bound, state = Int("bound0"), Int("state0")
    # nothing bound; the encoder's threadgroup is whatever an earlier
    # pipeline left
    s.add(bound == PIPELINES, state >= 0)
    bad = []
    for k in range(K):
        kind, which = Int(f"kind{k}"), Int(f"which{k}")
        s.add(Or(kind == 0, kind == 1), which >= 0, which < PIPELINES)
        cur = 0
        for i in range(PIPELINES):
            cur = If(bound == i, limits[i], cur)
        bad.append(And(kind == 1, bound < PIPELINES, cur != 0, state > cur))
        loaded = state
        if mut != "M12_setpso_keeps_group":
            for i in range(PIPELINES):
                loaded = If(which == i, bind_group[i], loaded)
        state = If(kind == 0, loaded, state)
        bound = If(kind == 0, which, bound)
    s.add(Or(*bad))
    return s.check()


def stems(tg_cap, mut):
    """MSC compute stems (`metal_archive_files::tg_cap_prefix`), both flag settings."""
    out = set()
    for flags in (False, True):
        base = "compute-pso-flags" if flags else "compute-pso"
        if tg_cap and mut != "M13_stem_shared":
            base += "-tgcap"
        out.add(base)
    return out


def part_c(mut):
    direct = {"compute-pso-dmsl-v2", "compute-pso-dmsl-v2-flags"}
    direct_on = {d + "-tgcap" for d in direct} if mut == "M14_direct_gets_tgcap" else set(direct)
    on, off = stems(True, mut), stems(False, mut)
    return on.isdisjoint(off | direct) and direct_on == direct


def fingerprint(base, on, mut):
    """`FailedPsos::open`'s build hash: `hash_tg_cap` adds a tag only when on."""
    if on and mut != "M16_fingerprint_ignores_cap":
        return base + ("VICTORY_METAL_PSO_TG_CAP=1",)
    if not on and mut == "M17_fingerprint_tags_off":
        return base + ("VICTORY_METAL_PSO_TG_CAP=0",)
    return base


def stamped(value, mut):
    """`runtime.rs::stamp`: the stamp entry of the lever set to `value`."""
    if value is None:
        return None
    on = value.strip() in ("1", "on")
    if mut == "M18_off_value_stamped":
        return value
    if mut == "M21_on_value_stamped_raw":
        return value if on else None
    return "1" if on else None


def part_d(mut):
    base = ("sources", "switches")
    # a failure recorded under one setting is skipped only under the same fingerprint
    apart = fingerprint(base, True, mut) != fingerprint(base, False, mut)
    off_as_before = fingerprint(base, False, mut) == base
    unset = stamped(None, mut)
    offs = all(stamped(v, mut) == unset for v in ("0", "off", "", " 0 ", "2"))
    ons = {stamped(v, mut) for v in ("1", "on", " 1 ", " on", "1\n")}
    return apart and off_as_before and offs and unset not in ons and len(ons) == 1


SIZES = {"obj_handle_t": 8, "ptr": 8, "u8": 1, "bool": 1, "u32": 4}


def layout(fields):
    size, align = 0, 1
    for ty in fields:
        n = SIZES[ty]
        size = (size + n - 1) // n * n + n
        align = max(align, n)
    return (size + align - 1) // align * align


def part_e(mut):
    """Selector 29 reads 32 bytes from every build; the cap's params cross on 178."""
    info = ["obj_handle_t", "ptr", "obj_handle_t", "u8", "bool", "bool", "bool", "u32"]
    if mut == "M19_cap_inside_info":
        info = info + ["u32"]
    tgcap_params = ["obj_handle_t", "ptr", "u32", "u32", "obj_handle_t", "obj_handle_t"]
    selector_of_cap = 29 if mut == "M20_cap_on_selector_29" else 178
    # an older EXE hands 32 bytes to the newer bridge's selector 29, and the other way
    return layout(info) == 32 and layout(tgcap_params) == 40 and selector_of_cap != 29


OLD_TABLE, NEW_TABLE = 176, 179
# The thread-cap export each victorymetal.dll has (name: arguments) and the one
# each EXE looks up by name. 8f6d54ec's took five; a4289334 added `pso_out` under
# the same name, so W12-200 names the six-argument one apart.
DLL_EXPORTS = {
    "old": {},
    "8f6d54ec": {"VM_NewComputePipelineTgCap": 5},
    "a4289334": {"VM_NewComputePipelineTgCap": 6},
    "new": {"VM_NewComputePipelineTgCap2": 6},
}
EXE_IMPORT = {"8f6d54ec": ("VM_NewComputePipelineTgCap", 5), "new": ("VM_NewComputePipelineTgCap2", 6)}
TG_CAP_SELECTOR, QOS_SELECTOR = 178, 170


TG_CAP_E2E, LEGACY_BIT = 0x200, 0x100


class Crash(Exception):
    pass


def qos_call(unix, split, daemon, ask, mut):
    """Selector 170 with `valid` carrying 0x200 in or not: (the cap bits `valid`
    carries out, whether the proxy started the daemon)."""
    if unix == "old":
        return 0, False  # no cap bit at all; the handler zeroes `valid`
    if unix == "a4289334":
        return LEGACY_BIT, False  # its own table's 0x100, direct or through its proxy
    bits = TG_CAP_E2E if ask else 0  # the handler echoes the ask: its table holds 178
    if not split:
        return bits, False
    ensured = ask or mut == "M31_ordinary_qos_calls_sb_ensure"
    hello = (NEW_TABLE if daemon == "new" else 0) if ensured else 0  # SB_CTL_HELLO a2
    if not (ask and (hello > TG_CAP_SELECTOR or mut == "M29_probe_ignores_daemon")):
        bits = 0
    return bits, ensured


def make_pso(exe, dll, unix, split, daemon, metal, mut, persisted=False, refused=False):
    """One eligible compute pipeline made with the lever asked: its limit ("capped",
    "uncapped"), "cached" (`CACHED_PSO_FAILURE`), or `Crash`. Every component old
    or new; `metal` is "fits" or "fewer" (Metal makes the capped pipeline for
    fewer threads than the cap); `persisted`: `pso-failed.txt` holds the
    pipeline's key under the capped fingerprint; `refused`: selector 178 answers
    an NTSTATUS whatever the tables say."""
    local = OLD_TABLE if unix == "old" else NEW_TABLE
    remote = NEW_TABLE if daemon == "new" else OLD_TABLE

    def wine_call(selector):
        """`__wine_unix_call`: indexes this process's table with no bound."""
        if selector >= local:
            raise Crash(f"selector {selector} past a {local}-entry table")

    def probe():
        """`VM_ComputePipelineTgCapSupported`: selector 170 asked for 0x200."""
        if mut == "M22_probe_export_only":
            return True
        wine_call(QOS_SELECTOR)
        if split and mut == "M25_probe_answered_by_daemon":
            return (remote if daemon == "new" else 0) > TG_CAP_SELECTOR
        bits, _ = qos_call(unix, split, daemon, True, mut)
        return bool(bits & (TG_CAP_E2E | (LEGACY_BIT if mut == "M32_accepts_legacy_0x100_bit" else 0)))

    def thunk():
        """`VM_NewComputePipelineTgCap2`: (ran, status-free outs) or `Crash`."""
        if not probe():
            return False, None
        wine_call(TG_CAP_SELECTOR)
        status = 0
        if split:
            # the proxy (new: its table holds 178) gates on the daemon's HELLO a2;
            # an older daemon answers STATUS_NOT_IMPLEMENTED past its table anyway
            hello = remote if daemon == "new" else 0
            if hello <= TG_CAP_SELECTOR or remote <= TG_CAP_SELECTOR:
                status = 0xC0000002
        if refused:
            status = 0xC0000002
        if status and mut != "M23_status_discarded":
            return False, None
        if status:
            return True, ("none", 0)
        return True, ("made", metal)

    if exe == "old":
        return "uncapped"  # never asks for the cap: selector 29's 32 bytes as before
    exports = dict(DLL_EXPORTS[dll])
    if mut == "M30_export_name_kept" and dll == "new":
        exports = {"VM_NewComputePipelineTgCap": 6}
    name, arity = EXE_IMPORT[exe]
    if name not in exports and mut == "M27_call_without_export":
        raise Crash("calls a missing export")
    if name in exports and exports[name] != arity:
        raise Crash(f"{name} called with {arity} arguments, exported with {exports[name]}")
    if exe == "8f6d54ec":
        # that EXE with its own victorymetal is its own build, outside this model;
        # what matters here is that it never reaches a newer export
        return "uncapped" if name not in exports else "skip"
    export = name in exports
    if mut == "M28_always_off":
        return "uncapped"
    if not (export and probe()):
        return "uncapped"  # `enabled()` off: the uncapped fingerprint, selector 29 only
    if persisted:
        return "cached"  # `FailedPsos::compile` under the capped fingerprint
    ran, out = thunk()
    if not ran:
        if mut == "M24_refusal_fails_the_pso":
            return "failed"
        return "uncapped"  # one warning, the cap off for the process, selector 29
    if out[0] == "none":
        return "failed"  # no pipeline, no error: Rust's `Err`
    return "capped" if out[1] == "fits" else "uncapped"


def part_f(mut):
    from itertools import product
    old_new = ("old", "new")
    # a4289334's victorymetal.dll is the pairing this rename retires (an 8f6d54ec
    # EXE called its six-argument export with five); M30 is that DLL again
    exes, dlls, unixes = ("old", "8f6d54ec", "new"), ("old", "8f6d54ec", "new"), ("old", "a4289334", "new")
    for exe, dll, unix, daemon, split, metal in product(exes, dlls, unixes, old_new, (False, True), ("fits", "fewer")):
        try:
            got = make_pso(exe, dll, unix, split, daemon, metal, mut)
        except Crash:
            return False
        if got in ("failed", "cached"):
            return False
        all_new = exe == dll == unix == "new" and (not split or daemon == "new")
        if all_new and metal == "fits" and got != "capped":
            return False
    # The refusal fallback's own contract. Since the probe asks the daemon, no
    # pairing above reaches it; it stays for a selector 178 that answers an
    # NTSTATUS anyway, and must still make the pipeline uncapped.
    for split, metal in product((False, True), ("fits", "fewer")):
        if make_pso("new", "new", "new", split, "new", metal, mut, refused=True) != "uncapped":
            return False
    return True


def part_g(mut):
    """`compute_pipeline` against an archive holding the capped or uncapped pipeline."""

    def run(loaded, cap, stored, falls_back):
        calls = []

        def capped(lookup):
            calls.append((178, lookup))
            if falls_back:
                return None
            return ("err",) if lookup and not stored[0] else ("ok", 178)

        def uncapped(lookup):
            calls.append((29, lookup))
            return ("err",) if lookup and not stored[1] else ("ok", 29)

        c = cap
        if loaded:
            if c:
                r = capped(True)
                if r is None:
                    c = False
                elif r[0] == "ok":
                    return (r[1], True), calls
            if mut != "M26_no_uncapped_lookup":
                r = uncapped(True)
                if r[0] == "ok":
                    return (r[1], True), calls
        if c:
            r = capped(False)
            if r is not None:
                return (r[1] if r[0] == "ok" else None, False), calls
        r = uncapped(False)
        return (r[1] if r[0] == "ok" else None, False), calls

    warmed = run(True, True, (False, True), False) == ((29, True), [(178, True), (29, True)])
    fewer = run(True, True, (False, True), True) == ((29, True), [(178, True), (29, True)])
    fits = run(False, True, (False, False), False) == ((178, False), [(178, False)])
    off = run(True, False, (False, False), False) == ((29, False), [(29, True), (29, False)])
    return warmed and fewer and fits and off


def part_h(mut):
    from itertools import product
    old_new, unixes = ("old", "new"), ("old", "a4289334", "new")
    for unix, daemon, split in product(unixes, old_new, (False, True)):
        if qos_call(unix, split, daemon, False, mut)[1]:
            return False  # an ordinary VM_ThreadQos started the daemon
    for dll, unix, daemon, split in product(old_new, unixes, old_new, (False, True)):
        try:
            got = make_pso("new", dll, unix, split, daemon, "fits", mut, persisted=True)
        except Crash:
            return False
        all_new = dll == unix == "new" and (not split or daemon == "new")
        if got != ("cached" if all_new else "uncapped"):
            return False
    return True


RUNS = [
    ("A", None, "holds"),
    ("A", "M1_u32_wrap", "breaks"),
    ("A", "M3_limit_2048", "breaks"),
    ("A", "M4_any_size", "breaks"),
    ("A", "M5_round_up", "breaks"),
    ("A", "M6_off_by_one", "breaks"),
    ("A", "M7_max_dim", "breaks"),
    ("A", "M8_ignore_z", "breaks"),
    ("A", "M9_drop_overflow_check", "breaks"),
    ("A", "M10_off_still_caps", "breaks"),
    ("B", None, "holds"),
    ("B", "M6_off_by_one", "breaks"),
    ("B", "M11_bind_other_pipelines_group", "breaks"),
    ("B", "M12_setpso_keeps_group", "breaks"),
    ("B", "M15_skip_post_create_check", "breaks"),
    ("C", None, "holds"),
    ("C", "M13_stem_shared", "breaks"),
    ("C", "M14_direct_gets_tgcap", "breaks"),
    ("D", None, "holds"),
    ("D", "M16_fingerprint_ignores_cap", "breaks"),
    ("D", "M17_fingerprint_tags_off", "breaks"),
    ("D", "M18_off_value_stamped", "breaks"),
    ("D", "M21_on_value_stamped_raw", "breaks"),
    ("E", None, "holds"),
    ("E", "M19_cap_inside_info", "breaks"),
    ("E", "M20_cap_on_selector_29", "breaks"),
    ("F", None, "holds"),
    ("F", "M22_probe_export_only", "breaks"),
    ("F", "M23_status_discarded", "breaks"),
    ("F", "M24_refusal_fails_the_pso", "breaks"),
    ("F", "M25_probe_answered_by_daemon", "breaks"),
    ("F", "M27_call_without_export", "breaks"),
    ("F", "M28_always_off", "breaks"),
    ("F", "M30_export_name_kept", "breaks"),
    ("G", None, "holds"),
    ("G", "M26_no_uncapped_lookup", "breaks"),
    ("H", None, "holds"),
    ("H", "M29_probe_ignores_daemon", "breaks"),
    ("H", "M31_ordinary_qos_calls_sb_ensure", "breaks"),
    ("H", "M32_accepts_legacy_0x100_bit", "breaks"),
]


def verdict(r):
    return "breaks" if r == sat else "holds" if r == unsat else "unknown"


def main():
    failed = killed = mutants = 0
    for part, mut, expect in RUNS:
        if part == "A":
            got = verdict(part_a(mut))
        elif part == "B":
            got = verdict(part_b(mut))
        else:
            check = {"C": part_c, "D": part_d, "E": part_e, "F": part_f, "G": part_g, "H": part_h}[part]
            got = "holds" if check(mut) else "breaks"
        ok = got == expect
        failed += not ok
        if mut:
            mutants += 1
            killed += ok
        print(f"{'ok  ' if ok else 'FAIL'} {part} {mut or 'model':<34} {got}; expected {expect}", flush=True)
    print(f"{len(RUNS) - failed}/{len(RUNS)} as expected; {killed}/{mutants} mutants killed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
