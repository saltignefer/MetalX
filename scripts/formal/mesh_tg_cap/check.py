#!/usr/bin/env python3
"""W12-211 VICTORY_METAL_MESH_TG_CAP, proved with Z3, with mutation kills.

The lever sets `maxTotalThreadsPerMeshThreadgroup` (and
`maxTotalThreadsPerObjectThreadgroup` with an object stage) on MSC mesh
pipeline descriptors to `victory_metal::msc::MeshThreadgroupCaps::for_pipeline`
(`crates/victory-metal/src/msc.rs`): per stage, `threadgroup_cap` of the host
group MSC reflects (`Converted::mesh_caps`), the exact product of its
dimensions when it is a whole number of 32-lane SIMD groups no larger than
1024, else 0 (no hint). The title's mesh pipelines have no object stage.

Metal requires every draw with a pipeline to dispatch at most the pipeline's
`maxTotalThreadsPerMeshThreadgroup` threads per mesh group (and object group).
The backend dispatches `mesh_tg` (`metal_render/pipelines.rs`): the reflected
group with y and z raised to 1, or `[128, 1, 1]` when the reflection has x 0.

A  Eligibility (Z3 over u32 dimensions, the Rust `try_fold(1u64,
   u64::checked_mul)` with each step's overflow explicit): a nonzero mesh cap
   is exactly the threads every draw dispatches, a multiple of 32, at most
   1024, and only from a fully known group (no zero dimension: dynamic or
   unknown gets none); every such group gets its cap; no object stage gives no
   object cap; the lever off asks nothing (the descriptor of before).

B  Draw safety with the post-create checks (Z3, bounded trace over symbolic
   pipelines): Metal may reject a capped descriptor (a cap that differs from a
   mesh function's own `max_total_threads_per_threadgroup`, `MTLRenderPipeline.h`)
   or make the pipeline for fewer threads than asked (its own limits
   0 < E <= cap per stage). The unix side of `VM_NewMeshPipelineTgCap2` (and
   `MeshThreadgroupCaps::fit`) keeps it only when both limits reach their caps,
   else it is built once without the caps (`VM_MESH_TG_CAP_UNCAPPED`,
   `new_checked_mesh_pipeline`). That build may fail or make limits F of any
   value (symbolic, unconstrained: Metal's defaults are not ours to assume); it
   is kept only when F reaches the caps too, else the pipeline fails and is never
   bound. Invariants: at every draw the bound pipeline's limits hold the
   dispatched groups of every stage the lever bounds, for every F; and a
   pipeline the uncapped build can make (no error, F reaching the caps) is never
   lost to the caps, a rejected capped descriptor included.

C  Archive isolation: `-mtcap` mesh stems (after `-hints`, before `-nfcmp`)
   differ from every stem of a run without the lever; render and compute stems
   ignore it; off keeps every stem.

D  Cache parity: the graphics key of a mesh pipeline gains ` mesh-tg-cap` only
   when the lever is on (vertex pipelines never); `pso-failed.txt`'s
   fingerprint gains a tag only when on; the launcher's warm stamp reads every
   off value as unset and every on value as `1`; the bridge is never asked
   when the lever is off (unset, `0`, `off`, empty).

E  Bridge ABI: selectors 35 and 154 read the 176-byte
   `WMTMeshRenderPipelineInfo` in every build; the caps and their flags cross
   beside it on selector 179 (56-byte params), never 35 nor W12-200's 178, and
   `SB_UNIX_COUNT` is 180.

F  Mixed builds, exhaustive over every pairing of EXE, victorymetal.dll, unix
   side (`victorymetal.so`: winemetal_unix's table and, split, its proxy) and
   split daemon from 880369ca (`old`: 176 entries, HELLO a2 0), 4b9edcc0
   (`w200`: 179 entries, a2 179, no HELLO bits, answers only 0x200), bf57bfe3
   (`w211`: 180 entries, a2 180, no HELLO bits, a 48-byte selector 179 without
   flags behind the eight-argument export `VM_NewMeshPipelineTgCap` and the
   probe bit 0x400, its proxy judging the daemon by a2 alone), this change
   (`new`: 180 entries, a2 180, bits for 178 and 179, the 56-byte selector 179
   behind `VM_NewMeshPipelineTgCap2` and 0x800, a daemon refusing any other
   length with STATUS_INVALID_PARAMETER) and a daemon whose
   table is longer but whose slot 179 is empty (`gap`: a2 181, bit for 178
   only), direct or split, Metal making the capped pipeline for the caps, for
   fewer threads or rejecting it, and the uncapped retry fitting, short or
   failing: nothing indexes a call table past its end, calls an empty slot or a
   missing export, calls an export with another argument count, or hands a
   handler, proxy or daemon params of another size (bf57bfe3's 48 bytes reaching
   this daemon through bf57bfe3's proxy are refused); this EXE never calls
   bf57bfe3's DLL; a probe that said yes is never refused; a pipeline the
   uncapped build can make is made; with the lever on no pipeline short of its
   draws is used; with every part new and Metal fitting the caps are used.

G  Archive order (`archive/policy.rs::capped_attempt` across
   `RenderArchiveAttempt::compile`'s lookup batches and its build): a capped
   miss is followed by the uncapped lookup (a fallback an earlier run
   collected is found, not compiled again) and leaves the caps on for the
   build; a fallback turns the caps off for the pipeline's later attempts; a
   capped build error is built exactly once without the caps, whose error then
   stands (no loop); off, the attempts of before.

H  Probe and persisted failures: an ordinary `VM_ThreadQos` never starts the
   daemon; `0x200` comes back exactly when the daemon's table holds 178 and
   `0x800` exactly when it holds the 56-byte 179, read from the HELLO's explicit
   `SB_HELLO_*` bits (a daemon of a2 181 with slot 179 empty, or bf57bfe3's
   48-byte one, never claims `0x800`), a daemon without bits (W12-200) keeping
   `0x200` by its a2 alone; bf57bfe3's retired `0x400` is never answered.
   A capped mesh failure recorded with every
   part new is honored only when this run's bridge carries the caps; any older
   part makes the lever read off (the uncapped fingerprint) and selector 35
   builds the pipeline.

Exit 0 iff the model holds and every mutant is killed.
"""

import sys
from itertools import product

from z3 import And, Bools, If, Implies, Int, Ints, Not, Or, Solver, sat, unsat

LIMIT = 1024
SIMD = 32
U32 = 1 << 32
U64_MAX = (1 << 64) - 1
K = 6
PIPELINES = 3


def threadgroup_cap(x, y, z, mut=None):
    """(cap, exact product) of `threadgroup_cap([x, y, z])` under mutant `mut`."""
    true_total = x * y * z
    xy = x * y
    over = Or(xy > U64_MAX, xy * z > U64_MAX)
    total = true_total
    if mut == "M1_u32_wrap":
        total, over = true_total % U32, False
    if mut == "M3_ignore_z":
        total, over = xy, xy > U64_MAX
    if mut == "M4_drop_overflow_check":
        total, over = true_total % (U64_MAX + 1), False
    lo, hi, whole = total > 0, total <= LIMIT, total % SIMD == 0
    if mut == "M2_limit_2048":
        hi = total <= 2048
    return If(And(Not(over), lo, hi, whole), total, 0), true_total


def dispatched(x, y, z):
    """`mesh_tg`'s thread count: y, z raised to 1; x 0 dispatches 128."""
    return If(x > 0, x * If(y > 0, y, 1) * If(z > 0, z, 1), 128)


def mesh_caps(x, y, z, object_stage, on, mut=None):
    """`MeshThreadgroupCaps::for_pipeline(mesh, object, on)` with the object group
    unknown to the model: (mesh cap, object cap)."""
    if mut == "M5_guest_dims":
        # the console's group: a packed wave64 program of 2x lanes on the host's x
        gx = 2 * x
        mesh, _ = threadgroup_cap(gx, y, z, mut)
    elif mut == "M8_unknown_as_128":
        known, _ = threadgroup_cap(x, If(y > 0, y, 1), If(z > 0, z, 1), mut)
        mesh = If(x > 0, known, 128)
    else:
        mesh, _ = threadgroup_cap(x, y, z, mut)
    obj = 0
    if mut == "M7_object_without_stage":
        obj = mesh
    elif object_stage:
        obj = Int("object_cap")
    if mut == "M6_off_still_caps":
        return mesh, obj
    return If(on == 1, mesh, 0), If(on == 1, obj, 0)


def part_a(mut):
    s = Solver()
    s.set("timeout", 60_000)
    x, y, z = Ints("x y z")
    for v in (x, y, z):
        s.add(v >= 0, v < U32)
    if mut == "M4_drop_overflow_check":
        # 320 * 107367629 * 536903681 = 2^64 + 64 wraps to 64 threads
        s.add(x == 320, y == 107367629, z == 536903681)
    on = Int("on")
    s.add(Or(on == 0, on == 1))
    mesh, obj = mesh_caps(x, y, z, False, on, mut)
    true_total = x * y * z
    known = And(x > 0, y > 0, z > 0)
    exact = Implies(mesh != 0, And(known, mesh == dispatched(x, y, z), mesh <= LIMIT, mesh % SIMD == 0))
    complete = Implies(
        And(on == 1, known, true_total <= LIMIT, true_total % SIMD == 0), mesh == true_total
    )
    no_object = obj == 0
    off_identity = Implies(on == 0, And(mesh == 0, obj == 0))
    s.add(Not(And(exact, complete, no_object, off_identity)))
    return s.check()


def part_b(mut):
    """K steps of (kind, pipeline): kind 0 binds the pipeline, 1 draws with it.

    Pipeline i dispatches G_i mesh threads and O_i object threads per group and
    asks caps (part A: 0 or exact, at least one) Cm_i, Co_i. The capped build is
    rejected (rej_i) or makes limits 0 < Em_i <= Cm_i, 0 < Eo_i <= Co_i where
    asked; it is kept when both reach their caps. Else the one uncapped build
    fails (ferr_i) or makes limits Fm_i, Fo_i, unconstrained; it is kept when
    both reach the caps, else the pipeline fails. A failed pipeline is never
    bound (its draws are skipped)."""
    s = Solver()
    s.set("timeout", 60_000)
    mesh_g = [Int(f"g{i}") for i in range(PIPELINES)]
    obj_g = [Int(f"o{i}") for i in range(PIPELINES)]
    made, limits, caps, recovered = [], [], [], []
    for i in range(PIPELINES):
        g, o = mesh_g[i], obj_g[i]
        cm, co, em, eo, fm, fo = Ints(f"cm{i} co{i} em{i} eo{i} fm{i} fo{i}")
        rej, ferr = Bools(f"rej{i} ferr{i}")
        s.add(g > 0, o > 0, Or(cm == 0, cm == g), Or(co == 0, co == o), Or(cm != 0, co != 0))
        s.add(Implies(cm != 0, And(em > 0, em <= cm)), Implies(co != 0, And(eo > 0, eo <= co)))
        # fm, fo: whatever Metal's defaults make of the functions, any value at all
        fits_mesh = Or(cm == 0, em >= cm)
        fits_obj = Or(co == 0, eo >= co)
        if mut == "M9_skip_post_create_check":
            keep = Not(rej)
        elif mut == "M10_check_mesh_only":
            keep = And(Not(rej), fits_mesh)
        else:
            keep = And(Not(rej), fits_mesh, fits_obj)
        fallback_fits = And(Or(cm == 0, fm >= cm), Or(co == 0, fo >= co))
        if mut == "M39_fallback_unchecked":
            keep_fallback = Not(ferr)
        elif mut == "M40_fallback_checks_mesh_only":
            keep_fallback = And(Not(ferr), Or(cm == 0, fm >= cm))
        else:
            keep_fallback = And(Not(ferr), fallback_fits)
        if mut == "M41_capped_error_stands":
            keep_fallback = And(keep_fallback, Not(rej))
        made.append(Or(keep, keep_fallback))
        limits.append((If(keep, em, fm), If(keep, eo, fo)))
        caps.append((cm, co))
        recovered.append(Implies(And(Not(ferr), fallback_fits), made[i]))
    groups = list(zip(mesh_g, obj_g))
    if mut == "M11_bind_other_group":
        groups = groups[1:] + groups[:1]
    bound, state_m, state_o = Int("bound0"), Int("sm0"), Int("so0")
    s.add(bound == PIPELINES, state_m >= 0, state_o >= 0)
    bad = []
    for k in range(K):
        kind, which = Int(f"kind{k}"), Int(f"which{k}")
        s.add(Or(kind == 0, kind == 1), which >= 0, which < PIPELINES)
        over = False
        for i in range(PIPELINES):
            cm, co = caps[i]
            lim_m, lim_o = limits[i]
            over = If(bound == i, Or(And(cm != 0, state_m > lim_m), And(co != 0, state_o > lim_o)), over)
        bad.append(And(kind == 1, bound < PIPELINES, over))
        lm, lo, ok = state_m, state_o, False
        for i in range(PIPELINES):
            lm = If(which == i, groups[i][0], lm)
            lo = If(which == i, groups[i][1], lo)
            ok = If(which == i, made[i], ok)
        state_m = If(kind == 0, lm, state_m)
        state_o = If(kind == 0, lo, state_o)
        bound = If(kind == 0, If(ok, which, PIPELINES), bound)
    s.add(Or(Or(*bad), Not(And(*recovered))))
    return s.check()


def stem(kind, hints, nfcmp, mtcap, mut):
    """`archive_stem` for render and mesh kinds; compute stems are W12-200's."""
    if kind == "compute":
        return "compute-pso"
    base = f"{kind}-pso" + ("-hints" if hints else "")
    if mtcap and (kind == "mesh" or mut == "M13_render_gets_mtcap") and mut != "M12_stem_shared":
        base += "-mtcap"
    return base + ("-nfcmp" if nfcmp else "")


def part_c(mut):
    kinds = ("compute", "render", "mesh")
    off = {stem(k, h, n, False, mut) for k in kinds for h in (0, 1) for n in (0, 1)}
    for h, n in product((0, 1), (0, 1)):
        if stem("mesh", h, n, True, mut) in off:
            return False
        for k in ("compute", "render"):
            if stem(k, h, n, True, mut) != stem(k, h, n, False, mut):
                return False
    return True


def key(mesh_stage, hints, on, mut):
    """`graphics_pso_key_tagged`'s tags."""
    tag = " apple9-pso-hints" if hints else ""
    if on and (mesh_stage or mut == "M14_key_tags_vertex") and mut != "M15_key_ignores_cap":
        tag += " mesh-tg-cap"
    return "shaders input variant" + tag


def fingerprint(on, mut):
    base = ("sources", "switches")
    if on and mut != "M16_fingerprint_ignores_cap":
        return base + ("VICTORY_METAL_MESH_TG_CAP=1",)
    if not on and mut == "M17_fingerprint_tags_off":
        return base + ("VICTORY_METAL_MESH_TG_CAP=0",)
    return base


def stamped(value, mut):
    if value is None:
        return None
    on = value.strip() in ("1", "on")
    if mut == "M18_off_value_stamped":
        return value
    if mut == "M19_on_value_stamped_raw":
        return value if on else None
    return "1" if on else None


def lever(value, bridge, mut):
    """`mesh_tg_cap::lever`: (on, whether the bridge was asked)."""
    asked = value is not None and value.strip() in ("1", "on")
    if mut == "M38_bridge_asked_when_off":
        b = bridge()
        return asked and b, True
    return (asked and bridge()), asked


def part_d(mut):
    for hints in (False, True):
        if key(True, hints, True, mut) == key(True, hints, False, mut):
            return False
        if key(False, hints, True, mut) != key(False, hints, False, mut):
            return False
        if key(True, hints, True, mut) == key(True, not hints, True, mut):
            return False
    if key(True, False, False, mut) != "shaders input variant":
        return False
    if fingerprint(True, mut) == fingerprint(False, mut) or fingerprint(False, mut) != ("sources", "switches"):
        return False
    unset = stamped(None, mut)
    if any(stamped(v, mut) != unset for v in ("0", "off", "", " 0 ", "2")):
        return False
    ons = {stamped(v, mut) for v in ("1", "on", " 1 ", " on", "1\n")}
    if unset in ons or len(ons) != 1:
        return False
    for value in (None, "0", "off", "", " 0 "):
        on, asked_bridge = lever(value, lambda: True, mut)
        if on or asked_bridge:
            return False
    return lever(" 1 ", lambda: True, mut) == (True, True) and lever("on", lambda: False, mut)[0] is False


SIZES = {"obj_handle_t": 8, "ptr": 8, "u8": 1, "bool": 1, "u32": 4}


def layout(fields):
    size, align = 0, 1
    for ty in fields:
        n = SIZES[ty]
        size = (size + n - 1) // n * n + n
        align = max(align, n)
    return (size + align - 1) // align * align


MESH_INFO_BYTES = 176  # winemetal_thunks.h _Static_assert, sys.rs const assert


def part_e(mut):
    info = MESH_INFO_BYTES + (8 if mut == "M20_caps_inside_info" else 0)
    # device, info, max_mesh, max_object, flags, reserved, ret_mesh, ret_object, ret_error, ret_pso
    params = ["obj_handle_t", "ptr", "u32", "u32", "u32", "u32", "u32", "u32", "obj_handle_t", "obj_handle_t"]
    selector = {"M21_caps_on_selector_35": 35, "M22_reuse_selector_178": 178}.get(mut, 179)
    count = 180
    return info == 176 and layout(params) == 56 and selector not in (35, 154, 178) and count == selector + 1


TABLE = {"old": 176, "w200": 179, "w211": 180, "new": 180}
COMPUTE_SEL, MESH_SEL, QOS_SEL = 178, 179, 170
BIT_COMPUTE, BIT_MESH, RETIRED_BIT_MESH = 0x200, 0x800, 0x400
HELLO_SELECTORS, HELLO_SEL_178, HELLO_SEL_179 = 1, 2, 4
# Selector 179's params, as the PE thunk fills them and the unix handler (or a
# proxy) reads and writes them: bf57bfe3's had no flags.
PARAMS = {"w211": 48, "new": 56}
# The mesh export each victorymetal.dll has and each EXE looks up (name, arguments).
DLL_EXPORT = {"w211": ("VM_NewMeshPipelineTgCap", 8), "new": ("VM_NewMeshPipelineTgCap2", 9)}
INVALID_PARAMETER, NOT_IMPLEMENTED = 0xC000000D, 0xC0000002
# split daemons: (table length, {selector: params bytes its handler takes} of
# 178/179, HELLO a2, HELLO a3)
DAEMON = {
    "old": (176, {}, 0, 0),
    "w200": (179, {178: 40}, 179, 0),
    "w211": (180, {178: 40, 179: 48}, 180, 0),
    "new": (180, {178: 40, 179: 56}, 180, HELLO_SELECTORS | HELLO_SEL_178 | HELLO_SEL_179),
    "gap": (181, {178: 40}, 181, HELLO_SELECTORS | HELLO_SEL_178),
}


class Crash(Exception):
    pass


def mesh_bit(build, mut):
    """The probe bit a build's DLL asks and its unix side answers for selector 179."""
    if build == "w211" or mut == "M48_probe_bit_kept_0x400":
        return RETIRED_BIT_MESH
    return BIT_MESH


def exports(dll, mut):
    if dll not in DLL_EXPORT:
        return {}
    name, arity = DLL_EXPORT[dll]
    if dll == "new" and mut == "M46_export_name_kept":
        name = DLL_EXPORT["w211"][0]
    return {name: arity}


def daemon_holds(daemon, sel, mut):
    """split_proxy.m's `daemon_holds` of this change."""
    _, _, a2, a3 = DAEMON[daemon]
    if a2 <= sel:
        return False
    if mut == "M43_holds_by_length":
        return True
    if not a3 & HELLO_SELECTORS:
        return sel == COMPUTE_SEL and mut != "M44_bits_required_for_178"
    bit = HELLO_SEL_178 if sel == COMPUTE_SEL or mut == "M25_mesh_reads_178_bit" else HELLO_SEL_179
    return bool(a3 & bit)


def qos_call(unix, split, daemon, ask, mut):
    """Selector 170 with the probe bits `ask` in: (bits out, whether the daemon was
    started). The unix side's handler echoes the bits its table holds; under the
    split bridge the proxy of the same build gates them on the daemon."""
    held = {"old": 0, "w200": BIT_COMPUTE}.get(unix, BIT_COMPUTE | mesh_bit(unix, mut))
    echo = ask & held
    if not split or unix == "old":
        return echo, False
    asked = ask & held
    ensured = bool(asked) or mut == "M36_ordinary_qos_calls_sb_ensure"
    keep = 0
    if asked:
        a2 = DAEMON[daemon][2]
        if unix in ("w200", "w211"):
            # 4b9edcc0's and bf57bfe3's proxies: the daemon's a2 alone
            keep |= BIT_COMPUTE if a2 > COMPUTE_SEL else 0
            keep |= RETIRED_BIT_MESH if unix == "w211" and a2 > MESH_SEL else 0
        else:
            keep |= BIT_COMPUTE if daemon_holds(daemon, COMPUTE_SEL, mut) else 0
            if daemon_holds(daemon, MESH_SEL, mut) or mut == "M37_probe_ignores_daemon":
                keep |= mesh_bit(unix, mut)
    return echo & keep, ensured


def selector_179(dll, unix, split, daemon, mut):
    """Selector 179 with the params `dll`'s thunk filled: the NTSTATUS, or `Crash`
    where a part reads or writes params of another size than were sent."""
    sent = PARAMS[dll]
    if MESH_SEL >= TABLE[unix]:
        raise Crash(f"selector {MESH_SEL} past a {TABLE[unix]}-entry table")
    if not split:
        if PARAMS[unix] != sent:
            raise Crash(f"a {PARAMS[unix]}-byte handler given {sent} bytes")
        return 0
    # the proxy of `unix`'s build
    if unix == "w211":
        if DAEMON[daemon][2] <= MESH_SEL:
            return NOT_IMPLEMENTED  # bf57bfe3's proxy: a2 alone
    elif not daemon_holds(daemon, MESH_SEL, mut):
        return NOT_IMPLEMENTED  # the proxy refuses: the PE thunk makes it through 35
    if PARAMS[unix] != sent:
        raise Crash(f"a {PARAMS[unix]}-byte proxy given {sent} bytes")
    table, slots, _, _ = DAEMON[daemon]
    if MESH_SEL >= table:
        raise Crash(f"selector {MESH_SEL} past the daemon's {table}-entry table")
    if MESH_SEL not in slots:
        return NOT_IMPLEMENTED  # the daemon's empty slot
    if slots[MESH_SEL] != sent:
        if daemon == "new" and mut != "M47_daemon_len_unchecked":
            return INVALID_PARAMETER  # split_daemon.m: params_len != 56
        raise Crash(f"a {slots[MESH_SEL]}-byte daemon handler given {sent} bytes")
    return 0


def make_mesh_pso(exe, dll, unix, split, daemon, metal, mut, persisted=False, refused=False, fallback="fits"):
    """One eligible mesh pipeline made with the lever asked: "capped", "uncapped"
    (checked against its draws), "legacy" (selector 35 unchecked, the lever off),
    "refused" (the bridge refused a call its probe allowed), "cached"
    (`CACHED_PSO_FAILURE`), "failed", "bf57bfe3" (that EXE's own flow, judged
    only for not crashing), or `Crash`. `metal`: the capped build "fits", makes
    "fewer" threads or is "rejected"; `fallback`: the uncapped retry "fits", is
    "short" of the draws or is an "error"."""

    def probe():
        """`VM_MeshPipelineTgCapSupported` of `dll`."""
        if mut == "M23_probe_export_only":
            return True
        if QOS_SEL >= TABLE[unix]:
            raise Crash("selector 170 past the table")
        bit = BIT_COMPUTE if mut == "M24_probe_asks_0x200" else mesh_bit(dll, mut)
        bits, _ = qos_call(unix, split, daemon, bit, mut)
        return bool(bits & bit)

    def thunk(outcome):
        """`dll`'s mesh export: (ran, outcome)."""
        if not probe():
            return False, None
        status = selector_179(dll, unix, split, daemon, mut)
        if refused:
            status = NOT_IMPLEMENTED
        if status and mut != "M27_status_discarded":
            return False, None
        if status:
            return True, "none"
        return True, outcome

    if exe in ("old", "w200"):
        return "legacy"  # never asks for the caps: selector 35's 176 bytes as before
    name, arity = DLL_EXPORT[exe]
    found = exports(dll, mut)
    if name not in found:
        if mut == "M29_call_without_export":
            raise Crash("calls a missing export")
        return "legacy"  # `enabled()` off: uncapped key, stem, fingerprint; selector 35
    if found[name] != arity:
        raise Crash(f"{name} called with {arity} arguments, exported with {found[name]}")
    if exe == "w211":
        # bf57bfe3's EXE with its own DLL: its flow is its own; nothing may crash
        ran, _ = thunk(metal)
        return "bf57bfe3" if ran else "legacy"
    if mut == "M30_always_off":
        return "legacy"
    if not probe():
        return "legacy"
    if persisted:
        return "cached"
    ran, out = thunk(metal)
    if not ran:
        if mut == "M28_refusal_fails_the_pso":
            return "failed"
        return "refused"
    if out == "none":
        return "failed"
    if out == "fits":
        return "capped"
    if out == "rejected" and mut == "M41_capped_error_stands":
        return "failed"
    # once without the caps, checked against the draws (`VM_MESH_TG_CAP_UNCAPPED`)
    ran, out = thunk(fallback)
    if not ran:
        return "refused"
    if out == "fits" or (out == "short" and mut == "M39_fallback_unchecked"):
        return "uncapped"
    return "failed"


BUILDS = ("old", "w200", "w211", "new")
DAEMONS = ("old", "w200", "w211", "new", "gap")
METAL = ("fits", "fewer", "rejected")
FALLBACK = ("fits", "short", "error")


def part_f(mut):
    for exe, dll, unix, daemon, split, metal, fallback in product(
        BUILDS, BUILDS, BUILDS, DAEMONS, (False, True), METAL, FALLBACK
    ):
        try:
            got = make_mesh_pso(exe, dll, unix, split, daemon, metal, mut, fallback=fallback)
        except Crash:
            return False
        if exe != "new":
            continue  # never crashing is all an older EXE is held to
        if dll != "new" and got != "legacy":
            return False  # bf57bfe3's DLL (no VM_NewMeshPipelineTgCap2) is never called
        if got in ("cached", "refused"):
            return False
        if got == "failed" and (metal == "fits" or fallback == "fits"):
            return False  # a pipeline the uncapped build can make is made
        if got == "uncapped" and fallback != "fits":
            return False  # the lever on never uses a pipeline short of its draws
        all_new = exe == dll == unix == "new" and (not split or daemon == "new")
        if all_new and metal == "fits" and got != "capped":
            return False
        if metal != "fits" and got == "capped":
            return False
    # bf57bfe3's proxy judges a daemon by its a2 alone: its 48 bytes reach this
    # daemon, which refuses them (STATUS_INVALID_PARAMETER) instead of reading them
    try:
        if selector_179("w211", "w211", True, "new", mut) != INVALID_PARAMETER:
            return False
    except Crash:
        return False
    for split, metal in product((False, True), METAL):
        if make_mesh_pso("new", "new", "new", split, "new", metal, mut, refused=True) != "refused":
            return False
    return True


def part_g(mut):
    """`capped_attempt` over `batches` lookups and one build."""

    def run(cap, batches, stored, falls_back, build_fails=(False, False)):
        calls = []
        on = [cap]

        def uncapped(lookup):
            calls.append((35, lookup))
            fails = (lookup and not stored[1]) or (not lookup and build_fails[1])
            return ("err",) if fails else ("ok", 35)

        def attempt(lookup):
            if not on[0]:
                return uncapped(lookup)
            calls.append((179, lookup))
            if falls_back:
                r = None
            elif (lookup and not stored[0]) or (not lookup and build_fails[0]):
                r = ("err",)
            else:
                r = ("ok", 179)
            if r is not None and r[0] == "ok":
                return r
            if r is not None and lookup:
                if mut == "M42_lookup_miss_clears_cap":
                    on[0] = False
                if mut == "M33_no_uncapped_lookup":
                    return r
                return uncapped(lookup)
            if r is not None and mut == "M34_capped_error_stands":
                return r
            if mut != "M35_fallback_not_sticky":
                on[0] = False
            made = uncapped(lookup)
            if made[0] == "err" and r is not None and mut == "M45_retry_repeats":
                made = uncapped(lookup)
            return made

        for _ in range(batches):
            r = attempt(True)
            if r[0] == "ok":
                return (r[1], True), calls
        r = attempt(False)
        return (r[1] if r[0] == "ok" else None, False), calls

    return (
        run(True, 1, (False, True), False) == ((35, True), [(179, True), (35, True)])
        and run(True, 2, (False, False), True) == ((35, False), [(179, True), (35, True), (35, True), (35, False)])
        and run(True, 1, (True, False), False) == ((179, True), [(179, True)])
        and run(True, 1, (False, False), False) == ((179, False), [(179, True), (35, True), (179, False)])
        and run(True, 0, (False, False), False, (True, False)) == ((35, False), [(179, False), (35, False)])
        and run(True, 0, (False, False), False, (True, True)) == ((None, False), [(179, False), (35, False)])
        and run(True, 0, (False, False), True, (False, True)) == ((None, False), [(179, False), (35, False)])
        and run(False, 1, (True, True), False) == ((35, True), [(35, True)])
        and run(False, 0, (False, False), False) == ((35, False), [(35, False)])
        and run(False, 0, (False, False), False, (True, True)) == ((None, False), [(35, False)])
    )


def part_h(mut):
    for unix, daemon, split in product(BUILDS, DAEMONS, (False, True)):
        if qos_call(unix, split, daemon, 0, mut)[1]:
            return False  # an ordinary VM_ThreadQos started the daemon
        if unix == "new" and qos_call(unix, split, daemon, RETIRED_BIT_MESH, mut) != (0, False):
            return False  # bf57bfe3's 0x400 asks nothing of this bridge
        if split and unix == "new":
            _, slots, _, _ = DAEMON[daemon]
            # 0x800 only for the 56-byte selector 179
            for bit, sel, size in ((BIT_COMPUTE, COMPUTE_SEL, 40), (BIT_MESH, MESH_SEL, PARAMS["new"])):
                bits, ensured = qos_call(unix, split, daemon, bit, mut)
                if not ensured or bool(bits & bit) != (slots.get(sel) == size):
                    return False
    for dll, unix, daemon, split in product(BUILDS, BUILDS, DAEMONS, (False, True)):
        try:
            got = make_mesh_pso("new", dll, unix, split, daemon, "fits", mut, persisted=True)
        except Crash:
            return False
        all_new = dll == unix == "new" and (not split or daemon == "new")
        if got != ("cached" if all_new else "legacy"):
            return False
    return True


RUNS = [
    ("A", None, "holds"),
    ("A", "M1_u32_wrap", "breaks"),
    ("A", "M2_limit_2048", "breaks"),
    ("A", "M3_ignore_z", "breaks"),
    ("A", "M4_drop_overflow_check", "breaks"),
    ("A", "M5_guest_dims", "breaks"),
    ("A", "M6_off_still_caps", "breaks"),
    ("A", "M7_object_without_stage", "breaks"),
    ("A", "M8_unknown_as_128", "breaks"),
    ("B", None, "holds"),
    ("B", "M9_skip_post_create_check", "breaks"),
    ("B", "M10_check_mesh_only", "breaks"),
    ("B", "M11_bind_other_group", "breaks"),
    ("B", "M39_fallback_unchecked", "breaks"),
    ("B", "M40_fallback_checks_mesh_only", "breaks"),
    ("B", "M41_capped_error_stands", "breaks"),
    ("C", None, "holds"),
    ("C", "M12_stem_shared", "breaks"),
    ("C", "M13_render_gets_mtcap", "breaks"),
    ("D", None, "holds"),
    ("D", "M14_key_tags_vertex", "breaks"),
    ("D", "M15_key_ignores_cap", "breaks"),
    ("D", "M16_fingerprint_ignores_cap", "breaks"),
    ("D", "M17_fingerprint_tags_off", "breaks"),
    ("D", "M18_off_value_stamped", "breaks"),
    ("D", "M19_on_value_stamped_raw", "breaks"),
    ("D", "M38_bridge_asked_when_off", "breaks"),
    ("E", None, "holds"),
    ("E", "M20_caps_inside_info", "breaks"),
    ("E", "M21_caps_on_selector_35", "breaks"),
    ("E", "M22_reuse_selector_178", "breaks"),
    ("F", None, "holds"),
    ("F", "M23_probe_export_only", "breaks"),
    ("F", "M27_status_discarded", "breaks"),
    ("F", "M28_refusal_fails_the_pso", "breaks"),
    ("F", "M29_call_without_export", "breaks"),
    ("F", "M30_always_off", "breaks"),
    ("F", "M39_fallback_unchecked", "breaks"),
    ("F", "M41_capped_error_stands", "breaks"),
    ("F", "M43_holds_by_length", "breaks"),
    ("F", "M46_export_name_kept", "breaks"),
    ("F", "M47_daemon_len_unchecked", "breaks"),
    ("F", "M48_probe_bit_kept_0x400", "breaks"),
    ("G", None, "holds"),
    ("G", "M33_no_uncapped_lookup", "breaks"),
    ("G", "M34_capped_error_stands", "breaks"),
    ("G", "M35_fallback_not_sticky", "breaks"),
    ("G", "M42_lookup_miss_clears_cap", "breaks"),
    ("G", "M45_retry_repeats", "breaks"),
    ("H", None, "holds"),
    ("H", "M24_probe_asks_0x200", "breaks"),
    ("H", "M25_mesh_reads_178_bit", "breaks"),
    ("H", "M36_ordinary_qos_calls_sb_ensure", "breaks"),
    ("H", "M37_probe_ignores_daemon", "breaks"),
    ("H", "M43_holds_by_length", "breaks"),
    ("H", "M44_bits_required_for_178", "breaks"),
    ("H", "M48_probe_bit_kept_0x400", "breaks"),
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
