//! The lean form's scoped declarations ([`super::lean::scope`]) on printed bodies.

use super::lean::scope_for_tests as scope;

fn names(top: &[u32], vars: &[(&str, &str)]) -> Vec<String> {
    top.iter().map(|&v| vars[v as usize].1.to_string()).collect()
}

/// A value computed and read within one run of a loop body is declared in the body: no
/// declaration outside the loop is left for Clang to carry around its back edge.
#[test]
fn a_value_read_in_the_same_run_is_declared_in_the_loop() {
    let vars = [("uint", "v1"), ("uint", "v2")];
    let body = "while (true) {\nif (c) {\nv1 = a + 1u;\n} else {\nv1 = b;\n}\nv2 = v1 * 2u;\nif (v2 == 0u) {\nbreak;\n}\n}\n";
    let s = scope(body, &vars).unwrap();
    assert!(s.top.is_empty(), "{:?}", names(&s.top, &vars));
    assert_eq!(
        s.body,
        "while (true) {\nuint v1{};\nif (c) {\nv1 = a + 1u;\n} else {\nv1 = b;\n}\nconst uint v2 = v1 * 2u;\nif (v2 == 0u) {\nbreak;\n}\n}\n"
    );
}

/// A loop-carried value (a header phi: read in the body before the run assigns it) stays
/// outside the loop.
#[test]
fn a_value_carried_around_the_back_edge_stays_outside_the_loop() {
    let vars = [("uint", "v1"), ("uint", "v2")];
    let body = "v1 = 0u;\ndo {\nwhile (true) {\nv2 = v1 + 1u;\nv1 = v2;\nif (v2 > 9u) {\nbreak;\n}\n}\n} while (false);\nx = v1;\n";
    let s = scope(body, &vars).unwrap();
    assert!(s.top.is_empty());
    // `v1`: assigned before the loop, read in it and after: declared in the function body
    // (where its first assignment is), never in the loop.
    assert!(s.body.starts_with("uint v1{};\n"), "v1 has two assignments: {}", s.body);
    assert!(s.body.contains("while (true) {\nconst uint v2 = v1 + 1u;"), "{}", s.body);
}

/// A read that some path reaches before any assignment (an `undef` phi input) keeps the
/// declaration at the top: its value there is whatever the top variable held.
#[test]
fn a_read_before_every_assignment_keeps_the_top() {
    let vars = [("uint", "v1")];
    let body = "while (true) {\nx = v1;\nif (c) {\nv1 = 2u;\n}\nif (d) {\nbreak;\n}\n}\n";
    let s = scope(body, &vars).unwrap();
    assert_eq!(names(&s.top, &vars), ["v1"]);
    assert_eq!(s.body, body);
}

/// Assigned on one arm only: not definitely assigned after the `if`, so a read after it
/// keeps the variable outside the loop whose body would otherwise hold it.
#[test]
fn one_armed_assignment_is_not_definite() {
    let vars = [("uint", "v1")];
    let body = "v1 = 5u;\nwhile (true) {\nif (c) {\nv1 = 2u;\n}\ny = v1;\nif (d) {\nbreak;\n}\n}\n";
    let s = scope(body, &vars).unwrap();
    assert!(s.body.starts_with("uint v1{};\nv1 = 5u;\nwhile (true) {\nif (c) {"), "{}", s.body);
}

/// Every `break` out of a `do { } while (false)` must carry the assignment for a read after it.
#[test]
fn breaks_meet_at_the_exit() {
    let vars = [("uint", "v1")];
    let assigned_on_both = "while (true) {\ndo {\nif (c) {\nv1 = 1u;\nbreak;\n}\nv1 = 2u;\n} while (false);\nz = v1;\nif (d) {\nbreak;\n}\n}\n";
    let s = scope(assigned_on_both, &vars).unwrap();
    assert!(s.body.starts_with("while (true) {\nuint v1{};\ndo {"), "{}", s.body);
    let not_on_the_break = "while (true) {\ndo {\nif (c) {\nbreak;\n}\nv1 = 2u;\n} while (false);\nz = v1;\nif (d) {\nbreak;\n}\n}\n";
    let s = scope(not_on_the_break, &vars).unwrap();
    assert_eq!(names(&s.top, &vars), ["v1"]);
    // `continue` in a `do { } while (false)` leaves it too.
    let continued = "while (true) {\ndo {\nif (c) {\ncontinue;\n}\nv1 = 2u;\n} while (false);\nz = v1;\nif (d) {\nbreak;\n}\n}\n";
    let s = scope(continued, &vars).unwrap();
    assert_eq!(names(&s.top, &vars), ["v1"]);
}

/// A `continue` of a `while (true)` starts a new run: a read at the top of the body is not
/// assigned by the previous run's statements.
#[test]
fn continue_starts_a_new_run() {
    let vars = [("uint", "v1")];
    let body = "v1 = 0u;\nwhile (true) {\nif (c) {\nv1 = 1u;\ncontinue;\n}\nq = v1;\nbreak;\n}\n";
    let s = scope(body, &vars).unwrap();
    assert!(s.body.starts_with("uint v1{};\nv1 = 0u;"), "{}", s.body);
}

/// Nothing is declared between `case` labels: a value of one case only goes in its block, one
/// shared by cases goes outside the `switch`.
#[test]
fn switch_bodies_take_no_declaration() {
    let vars = [("uint", "v1"), ("uint", "v2")];
    let body = "while (true) {\nswitch (vm_bb) {\ncase 0u: {\nv1 = 3u;\nv2 = v1;\nvm_bb = 1u; break;\n}\ncase 1u: {\nw = v2;\nreturn;\n}\ndefault: return;\n}\n}\n";
    let s = scope(body, &vars).unwrap();
    assert!(s.body.contains("case 0u: {\nconst uint v1 = 3u;"), "{}", s.body);
    // `v2` is read in another case: the state there is the switch's, so it stays on top.
    assert_eq!(names(&s.top, &vars), ["v2"]);
    let shared = "switch (s) {\ncase 0u: vm_bb = 1u; break;\ndefault: v1 = 2u; break;\n}\n";
    let s = scope(shared, &vars).unwrap();
    assert!(s.body.starts_with("uint v1{};\nswitch (s) {"), "{}", s.body);
}

/// Heap read variables (`P::cached`) are pointers: declared one a line, never `const T*`.
#[test]
fn pointer_variables_are_declared_one_a_line() {
    let vars = [("constant uchar*", "vm_d0"), ("constant uchar*", "vm_d1")];
    let body = "if (c) {\nvm_d0 = res + 24ul;\nvm_d1 = res + 48ul;\nx = vm_d0[0] + vm_d1[0];\n}\n";
    let s = scope(body, &vars).unwrap();
    assert_eq!(s.body, "if (c) {\nconstant uchar* vm_d0 = res + 24ul;\nconstant uchar* vm_d1 = res + 48ul;\nx = vm_d0[0] + vm_d1[0];\n}\n");
}

/// Struct fields assigned in an inner block and read after it are declared before the block.
#[test]
fn fields_assigned_in_a_block_are_declared_before_it() {
    let vars = [("uint", "v4_0"), ("uint", "v4_1")];
    let body = "{\nuint4 vm_v = f();\nv4_0 = vm_v.x;\nv4_1 = vm_v.y;\n}\ny = v4_0 + v4_1;\n";
    let s = scope(body, &vars).unwrap();
    assert!(s.body.starts_with("uint v4_0{}, v4_1{};\n{\n"), "{}", s.body);
}

/// Only a whole assignment heading a statement assigns. Any other change of a tracked variable
/// (a compound assignment, an increment, a member or element assigned, an assignment inside an
/// expression, an address taken), parenthesised or not, is neither a declaration nor a read, so
/// the body keeps the plain layout: `v1 = 42u; v1 += 2u;` (or `(v1) += 2u;`, W12-227c) would
/// otherwise make `v1` a `const` written again (W12-227 review). Comparisons, `&&` and a binary
/// `&` are reads.
#[test]
fn only_a_plain_assignment_assigns() {
    let vars = [("uint", "v1"), ("uint4", "v2")];
    for body in [
        "v1 = 42u;\nv1 += 2u;\nq = v1;\n",
        "if (c) {\nv1 += 1u;\ny = v1;\n}\n",
        "v1 = 1u;\nf(&v1);\n",
        "v1 = 1u;\nv1++;\n",
        "v1 = 1u;\n--v1;\n",
        "v1 = 1u;\nv1 <<= 2u;\n",
        "v2 = f();\nv2.x = 1u;\n",
        "v2 = f();\nv2[1] = 1u;\n",
        "v1 = 1u;\nq = v1 = 2u;\n",
        "v1 = 1u;\nif ((v1 = 2u) != 0u) {\nq = 1u;\n}\n",
        "v1 = 1u;\nreturn v1++;\n",
        // Parenthesised (W12-227c review).
        "v1 = 42u;\n(v1) += 2u;\nq = v1;\n",
        "v1 = 42u;\n((v1)) = 2u;\nq = v1;\n",
        "v1 = 1u;\n++(v1);\nq = v1;\n",
        "v1 = 1u;\n( v1 )--;\nq = v1;\n",
        "v2 = f();\n(v2).x = 1u;\nq = v2;\n",
        "v2 = f();\n(v2.x) = 1u;\nq = v2;\n",
        "v1 = 1u;\nf(&(v1));\n",
    ] {
        assert!(scope(body, &vars).is_none(), "{body}");
    }
    let reads = "v1 = 1u;\nq = v1 == 2u && c & v1 != 0u ? (v1 & 3u) : v1 >= 4u;\nr = a&&v1;\nt = (v1) == 2u ? ((v1)) : (v1) << 1u;\n";
    let s = scope(reads, &vars).unwrap();
    assert!(s.body.starts_with("const uint v1 = 1u;\n"), "{}", s.body);
}

/// A `case` that sets `vm_j` and falls through: the label after it meets the switch's `vm_j`
/// with the fall-through's, so the hand-off after the `do` takes the jump too and `v1`, which
/// that way skips, is not taken as assigned before its read. The review's program
/// (`/work/tmp/w12-227-rev/cases.py`): run with every declaration at the top it stores 42 and
/// 42 (the second run reads the first run's `v1`); it must keep that layout for `v1`.
#[test]
fn a_case_falling_through_with_vm_j_set_is_followed() {
    let vars = [("uint", "v1")];
    let body = "while (true) {\ndo {\nswitch (i) {\ncase 1u: vm_j = 7u;\ndefault: break;\n}\nif (vm_j != 0u) { if (vm_j == 7u) { vm_j = 0u; } break; }\nv1 = 42u;\n} while (false);\nresult[i] = v1;\ni = i + 1u;\nif (i == 2u) { break; }\n}\n";
    let s = scope(body, &vars).unwrap();
    assert_eq!(names(&s.top, &vars), ["v1"], "{}", s.body);
    assert_eq!(s.body, body);
    // Without the fall-through (the `case` breaks with `vm_j` 0), `v1` is assigned on every
    // way to its read in the same run.
    let breaks = body.replace("case 1u: vm_j = 7u;\n", "case 1u: break;\n");
    let s = scope(&breaks, &vars).unwrap();
    assert!(s.top.is_empty(), "{}", s.body);
    assert!(s.body.starts_with("while (true) {\nuint v1{};\ndo {"), "{}", s.body);
}

/// A statement form it does not know (a `for`, an `else if`, a comment) gives `None`: the
/// caller declares everything at the top.
#[test]
fn unknown_forms_give_up() {
    let vars = [("uint", "v1")];
    for body in [
        "for (;;) { v1 = 1u; }\n",
        "if (c) {\nv1 = 1u;\n} else if (d) {\nv1 = 2u;\n}\n",
        "v1 = 1u; // one\n",
        "while (c) {\nv1 = 1u;\n}\n",
        "case 0u: v1 = 1u;\n",
        "{\nv1 = 1u;\n",
    ] {
        assert!(scope(body, &vars).is_none(), "{body}");
    }
}

/// The printer's jump hand-off is followed by `vm_j`: a value assigned on the way to the
/// fall-through is definitely assigned after it, though a jump past it (which the hand-off
/// sends on) did not assign it; with `vm_j` unknown the fall-through is not so sure.
#[test]
fn jumps_are_followed_by_vm_j() {
    let vars = [("uint", "v1")];
    let jump = "while (true) {\ndo {\nwhile (true) {\nif (c) {\nvm_j = 7u; break;\n}\nv1 = 2u;\nbreak;\n}\nif (vm_j != 0u) { if (vm_j == 3u) { vm_j = 0u; } break; }\nz = v1;\n} while (false);\nif (vm_j != 0u) { if (vm_j == 7u) { vm_j = 0u; } break; }\nif (d) {\nbreak;\n}\n}\n";
    let s = scope(jump, &vars).unwrap();
    assert!(s.top.is_empty(), "{}", s.body);
    assert!(s.body.starts_with("while (true) {\ndo {\nuint v1{};\nwhile (true) {"), "{}", s.body);
    // A statement that may change `vm_j` some other way: the fall-through is any path.
    let unknown = jump.replace("vm_j = 7u; break;", "vm_j = f(); break;");
    let s = scope(&unknown, &vars).unwrap();
    assert_eq!(names(&s.top, &vars), ["v1"]);
    // The hand-off that matches resets `vm_j` and leaves: its target's code after it reads
    // only what every way there assigned.
    let matched = "do {\ndo {\nif (c) {\nvm_j = 4u; break;\n}\nv1 = 1u;\n} while (false);\nif (vm_j != 0u) { if (vm_j == 4u) { vm_j = 0u; } break; }\nz = v1;\n} while (false);\nq = v1;\n";
    let s = scope(matched, &vars).unwrap();
    assert_eq!(names(&s.top, &vars), ["v1"], "{}", s.body);
}

/// A `while` body whose next run would start with another `vm_j` is walked again with `vm_j`
/// unknown: a hand-off in it then takes every way.
#[test]
fn a_loop_entered_with_another_vm_j_is_walked_again() {
    let vars = [("uint", "v1")];
    let body = "while (true) {\ndo {\nif (c) {\nvm_j = 3u; break;\n}\nv1 = 1u;\n} while (false);\nif (vm_j != 0u) { if (vm_j == 9u) { vm_j = 0u; } break; }\nz = v1;\nvm_j = 3u;\n}\n";
    // A next run entered with `vm_j` 3 reaches the hand-off only with 3 (the jump sets it, the
    // other way keeps it) and leaves: `z = v1` reads only after `v1 = 1u`.
    let s = scope(body, &vars).unwrap();
    assert!(s.top.is_empty(), "{}", s.body);
    let reset = body.replace("vm_j = 3u;\n}\n", "vm_j = 0u;\n}\n");
    let s = scope(&reset, &vars).unwrap();
    assert!(s.top.is_empty(), "{}", s.body);
    // A plain `break` keeps `vm_j` 0 on the first run: the fall-through takes it unassigned.
    let plain = body.replace("vm_j = 3u; break;", "break;");
    let s = scope(&plain, &vars).unwrap();
    assert_eq!(names(&s.top, &vars), ["v1"], "{}", s.body);
}

/// Code after a `return` or `break` is never run: its reads ask nothing.
#[test]
fn unreachable_reads_ask_nothing() {
    let vars = [("uint", "v1")];
    let body = "while (true) {\nv1 = 1u;\nz = v1;\nbreak;\nq = v1;\n}\n";
    let s = scope(body, &vars).unwrap();
    assert!(s.body.starts_with("while (true) {\nconst uint v1 = 1u;"), "{}", s.body);
}

/// The review's two kernels at their limits (W12-227c), from the compute container corpus in
/// `VICTORY_LEAN_SIZE_CS` (`<hash>.<form>.container`, e.g. `/work/t3-wt/w12-183-data/cs`) with
/// the native Metal target's settings (`examples/msl_why.rs`): `4e65e4280be47b4b` at 75,350 is
/// printed with its declarations at the top (75,268 bytes; scoped 75,469), `1674f1c286402b92`
/// at 11,708 scoped (11,708 bytes; top 11,733) and is refused one byte below.
#[test]
#[ignore = "needs the container corpus in VICTORY_LEAN_SIZE_CS"]
fn lean_size_cases_from_env() {
    let Some(dir) = std::env::var_os("VICTORY_LEAN_SIZE_CS").map(std::path::PathBuf::from) else {
        return;
    };
    crate::emit::set_host_max_wave(32);
    crate::emit::set_host_f64(false);
    crate::emit::set_host_native_f16(true);
    crate::emit::set_host_sampler_bias(true);
    crate::emit::set_host_const_window(true);
    crate::emit::set_host_shared_size_queries(true);
    let source_at = |file: &str, source_limit: usize| {
        let bytes = std::fs::read(dir.join(file)).unwrap();
        let hash = file.split('.').next().unwrap();
        let options = super::Options { source_limit, lean: true, ..super::Options::DEFAULT };
        let (host, kernels) = super::capture(|| {
            super::with_options(options, || {
                crate::emit::with_wave32_exact_loop(crate::emit::wave32_exact_loop_for(hash), || {
                    crate::emit::with_lds_past_header(crate::emit::lds_past_header_for(hash), || {
                        crate::emit::with_pixel_mask(false, || crate::emit::translate(&bytes))
                    })
                })
            })
        });
        let host = host.unwrap();
        let (_, k) = kernels.into_iter().rev().find(|(dxil, _)| *dxil == host.dxil).unwrap();
        k.and_then(|k| {
            let layout: Vec<super::Location> = k
                .roots()
                .iter()
                .enumerate()
                .map(|(i, r)| super::Location {
                    binding: match *r {
                        super::Root::UserData => super::Binding::UserData,
                        super::Root::Cbv(n) => super::Binding::RootCbv(n),
                        super::Root::Srv(n) => super::Binding::RootSrv(n),
                        super::Root::Uav(n) => super::Binding::RootUav(n),
                        super::Root::StaticSamplers => super::Binding::StaticSamplers,
                    },
                    offset: 8 * i as u32,
                })
                .collect();
            k.source(&layout, super::MathMode::Safe)
        })
    };
    let top = source_at("4e65e4280be47b4b.w32.container", 75_350).unwrap();
    assert_eq!(top.len(), 75_268);
    assert!(!top.contains("{};"), "top layout");
    let scoped = source_at("1674f1c286402b92.w64.container", 11_708).unwrap();
    assert_eq!(scoped.len(), 11_708);
    assert!(scoped.contains("\nuint v3_0{};\n"), "scoped layout");
    let e = source_at("1674f1c286402b92.w64.container", 11_707).unwrap_err();
    assert!(e.0.contains("source size limit"), "{e}");
}

/// `scripts/formal/direct_msl_lean/check.py --rust`: the planner on the checker's programs
/// (`VICTORY_LEAN_SCOPE_IN`, NUL-separated bodies over `v1`..`v3`), each output to
/// `VICTORY_LEAN_SCOPE_OUT` (NUL-separated; `<none>` where it gave up), which the checker runs
/// against the top layout.
#[test]
#[ignore = "driven by scripts/formal/direct_msl_lean/check.py --rust"]
fn scope_corpus_from_env() {
    let (Some(input), Some(output)) =
        (std::env::var_os("VICTORY_LEAN_SCOPE_IN"), std::env::var_os("VICTORY_LEAN_SCOPE_OUT"))
    else {
        return;
    };
    let vars = [("uint", "v1"), ("uint", "v2"), ("uint", "v3")];
    let text = std::fs::read_to_string(input).unwrap();
    let out: Vec<String> = text
        .split('\0')
        .map(|body| scope(body, &vars).map_or_else(|| "<none>".to_string(), |s| s.body))
        .collect();
    std::fs::write(output, out.join("\0")).unwrap();
}
