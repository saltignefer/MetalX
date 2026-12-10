use std::hint::black_box;
use std::time::Instant;

use super::*;
use super::super::metal_depth_uav_scope::{CbvProvenance, GpuWriteTracker};

// ---------------------------------------------------------------------------
// RDNA2 instruction encoders for static extraction tests (matches metal_depth_uav_scope)
// ---------------------------------------------------------------------------

fn s_mov_b32(sdst: u32, ssrc: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | ssrc
}

fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    (2 << 30) | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

fn s_movk_i32(sdst: u32, imm16: i16) -> u32 {
    0xB000_0000 | (sdst << 16) | u32::from(imm16 as u16)
}

fn s_addk_i32(sdst: u32, imm16: i16) -> u32 {
    0xB780_0000 | (sdst << 16) | u32::from(imm16 as u16)
}

fn smem(op: u32, sdata: u32, sbase: u32, soffset: u32, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (op << 18) | (sdata << 6) | (sbase >> 1),
        (soffset << 25) | (offset & 0x001F_FFFF),
    ]
}

fn image_load_2d(srsrc_group: u32) -> [u32; 2] {
    // MIMG image_load (op=0, dmask=0xF, dim=1 => 2D)
    [0xF000_1700, (srsrc_group << 16) | 0x0D06]
}

fn image_store_2d(srsrc_group: u32) -> [u32; 2] {
    // MIMG image_store (op=8, dmask=0xF, dim=1 => 2D)
    [0xF020_1700, (srsrc_group << 16) | 0x0D06]
}

const S_ENDPGM: u32 = 0xBF81_0000;

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn make_ps_program(words: &[u32], layout: Vec<RootParam>) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 256,
        layout,
        used: Vec::new(),
        io: victory_shader::native::StageIo::None,
        code: words_to_bytes(words),
        float_mode: None,
    }
}

fn root_param(root: RootType, slot: u8, user_data: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    }
}

fn valid_cbv_prov(va: u64) -> CbvProvenance {
    CbvProvenance {
        va,
        size: 256,
        entry_len: 256,
        entry_gpu_va: 0x8000_0000,
        buffer_handle: 0xBEEF,
        buffer_gpu_va: 0x8000_0000,
        buffer_offset: 0,
        buffer_len: 4096,
        span_live: true,
    }
}

// ---------------------------------------------------------------------------
// 1. Mode parsing, telemetry & RDNA2 extraction unit tests
// ---------------------------------------------------------------------------

#[test]
fn mode_parse_and_telemetry_format() {
    assert_eq!(Mode::parse(None), Mode::Off);
    assert_eq!(Mode::parse(Some("")), Mode::Off);
    assert_eq!(Mode::parse(Some("0")), Mode::Off);
    assert_eq!(Mode::parse(Some("off")), Mode::Off);
    assert_eq!(Mode::parse(Some("1")), Mode::On);
    assert_eq!(Mode::parse(Some("on")), Mode::On);
    assert_eq!(Mode::parse(Some("ON")), Mode::On);
    assert_eq!(Mode::parse(Some("shadow")), Mode::Shadow);
    assert_eq!(Mode::parse(Some(" SHADOW ")), Mode::Shadow);

    let snap = TelemetrySnapshot {
        tbdr_exact_merges: 42,
        tbdr_exact_bytes_saved: 1024 << 20,
        tbdr_exact_blocked_real_hazard: 7,
        tbdr_exact_hazard_mismatches: 0,
        draws_checked: 300,
        draws_resolved: 290,
        draws_disproved_dwr: 112,
        draws_kept_unknown: 10,
        depth_conflicts_avoided: 19,
        shadow_readback_checked: 128,
        shadow_readback_skipped: 3,
        unknown_why: [0; WHY_COUNT],
        cbv_taint: [0, 0, 0, 5, 0, 0, 0, 2, 0, 0],
    };
    let line = snap.format_line(Mode::Shadow);
    assert!(line.ends_with(" cbv_taint=persistent_alias_unbounded:5,flight_range:2"), "{line}");
    assert!(line.contains("mode=shadow"), "{line}");
    assert!(line.contains("tbdr_exact_merges=42"), "{line}");
    assert!(line.contains("tbdr_exact_mb_saved=1024.00"), "{line}");
    assert!(line.contains("tbdr_exact_blocked_real_hazard=7"), "{line}");
    assert!(line.contains("tbdr_exact_hazard_mismatches=0"), "{line}");
    assert!(line.contains("depth_conflicts_avoided=19"), "{line}");
    assert!(line.contains("shadow_readback_checked=128"), "{line}");
    assert!(line.contains("shadow_readback_skipped=3"), "{line}");
}

#[test]
fn rdna2_extracts_zero_image_and_cbv_indexed_reads_and_writes() {
    // 1. Zero-image PS: empty exact refs.
    let empty_prog = make_ps_program(&[S_ENDPGM], vec![]);
    let refs = extract_exact_image_refs(&empty_prog).expect("empty PS extracts");
    assert!(refs.refs.is_empty());
    assert!(!refs.has_cbv_refs);
    assert!(!refs.has_writes);

    // 2. CBV-indexed bindless texture read (`ResourceDescriptorHeap[cb[0x10] << 5]`),
    //    the 95.9% GTA VI graphics shader pattern!
    //    Table(0) at user_data s8 (ResourceHeap/dst), Table(1) at user_data s9 (CBV table).
    let mut words = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
        s_mov_b32(2, 9),   // s2 = s9 (Table(1))
        s_mov_b32(3, 128), // s3 = 0
    ];
    words.extend(smem(0x02, 4, 2, 0x7d, 0x140));       // s_load_dwordx4 s[4:7], s[2:3], 0x140
    words.extend(smem(0x0a, 12, 4, 0x7d, 0x10));       // s_buffer_load_dwordx4 s[12:15], s[4:7], 0x10
    words.push(sop2(0x1e, 10, 12, 128 + 5));           // s_lshl_b32 s10, s12, 5 (lane 0 => cb_byte = 0x10)
    words.extend(smem(0x03, 16, 0, 10, 0));            // s_load_dwordx8 s[16:23], s[0:1], s10 + 0
    words.extend(image_load_2d(4));                    // image_load s[16:23]
    words.push(S_ENDPGM);

    let layout = vec![
        root_param(RootType::ResourceHeap, 0, 8),
        root_param(RootType::Table, 1, 9),
    ];
    let prog = make_ps_program(&words, layout.clone());
    let refs = extract_exact_image_refs(&prog).expect("CBV-indexed read PS extracts");
    assert!(refs.has_cbv_refs);
    assert!(!refs.has_writes);
    assert_eq!(refs.refs.len(), 1);
    match &refs.refs[0] {
        ImageSlotRef::CbvIndexed {
            dst_root,
            cbv_root,
            cbv_slot,
            cbv_byte_offset,
            cb_offset,
            cb_lane,
            cb_load_dwords,
            cb_soffset,
            expr,
            is_write,
            ..
        } => {
            assert_eq!(*dst_root, RootType::ResourceHeap);
            assert_eq!(*cbv_root, RootType::Table);
            assert_eq!(*cbv_slot, 1);
            assert_eq!(*cbv_byte_offset, 0x140);
            assert_eq!(*cb_offset, 0x10);
            assert_eq!(*cb_lane, 0);
            assert_eq!(*cb_load_dwords, 4);
            assert_eq!(*cb_soffset, CbvSoffset::Const(0));
            assert_eq!(expr.eval(77), 77 << 5);
            assert!(!*is_write);
        }
        other => panic!("expected CbvIndexed, got {other:?}"),
    }

    // Resolve the extracted ref with live CBV memory containing heap slot 77.
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let cbv_count = resolve_stage_refs(
        &refs,
        None,
        |root, slot, _| match (root, slot) {
            (RootType::Table, 1) => Some(0x200),
            _ => None,
        },
        |cbv_slot| {
            assert_eq!(cbv_slot, (0x200 + 0x140) >> 5);
            Some(valid_cbv_prov(0x1000_0000))
        },
        |_, _, _| None,
        |va| {
            assert_eq!(va, 0x1000_0010);
            Some(77)
        },
        &mut reads,
        &mut writes,
    )
    .expect("resolve succeeds");
    assert_eq!(cbv_count, 1);
    assert_eq!(reads, vec![77]);
    assert!(writes.is_empty());

    // 3. Packed 16-bit CBV index (`((word >> 16) & 0xFFFF) << 5`) + image_store!
    let mut packed_words = vec![
        s_mov_b32(0, 8),
        s_mov_b32(1, 128),
        s_mov_b32(2, 9),
        s_mov_b32(3, 128),
    ];
    packed_words.extend(smem(0x02, 4, 2, 0x7d, 0x140));
    packed_words.extend(smem(0x0a, 12, 4, 0x7d, 0x10));
    packed_words.push(sop2(0x20, 20, 13, 128 + 16));   // s_lshr_b32 s20, s13, 16 (lane 1 => cb_byte = 0x14)
    packed_words.push(sop2(0x0e, 21, 20, 255));        // s_and_b32 s21, s20, literal
    packed_words.push(0x0000_FFFF);
    packed_words.push(sop2(0x1e, 10, 21, 128 + 5));    // s_lshl_b32 s10, s21, 5
    packed_words.extend(smem(0x03, 16, 0, 10, 0));
    packed_words.extend(image_store_2d(4));
    packed_words.push(S_ENDPGM);

    let packed_prog = make_ps_program(&packed_words, layout);
    let packed_refs = extract_exact_image_refs(&packed_prog).expect("packed CBV write extracts");
    assert!(packed_refs.has_cbv_refs);
    assert!(packed_refs.has_writes);
    reads.clear();
    writes.clear();
    resolve_stage_refs(
        &packed_refs,
        None,
        |root, slot, _| match (root, slot) {
            (RootType::Table, 1) => Some(0x200),
            _ => None,
        },
        |_| Some(valid_cbv_prov(0x2000_0000)),
        |_, _, _| None,
        |va| {
            assert_eq!(va, 0x2000_0014);
            Some((123u32 << 16) | 999)
        },
        &mut reads,
        &mut writes,
    )
    .expect("packed resolve succeeds");
    assert_eq!(reads, vec![123]);
    assert_eq!(writes, vec![123]);

    // 4. Static Table image_load also extracts cleanly.
    let mut static_words = vec![
        s_mov_b32(2, 9),
        s_mov_b32(3, 128),
    ];
    static_words.extend(smem(0x03, 16, 2, 0x7d, 0x80));
    static_words.extend(image_load_2d(4));
    static_words.push(S_ENDPGM);
    let static_prog = make_ps_program(
        &static_words,
        vec![
            root_param(RootType::ResourceHeap, 0, 8),
            root_param(RootType::Table, 1, 9),
        ],
    );
    let static_refs = extract_exact_image_refs(&static_prog).expect("static PS extracts");
    assert!(!static_refs.has_cbv_refs);
    assert!(!static_refs.has_writes);
    assert_eq!(static_refs.refs.len(), 1);
    assert!(matches!(
        static_refs.refs[0],
        ImageSlotRef::Static { dst_root: RootType::Table, dst_slot: 1, dst_byte_offset: 0x80, is_write: false }
    ));

    // 5. GPU-tainted CBV fails closed with `CbvGpuTainted`.
    let mut tracker = GpuWriteTracker::default();
    tracker.record_range(0x1000_0000, Some(64));
    let err = resolve_stage_refs(
        &refs,
        None,
        |root, slot, _| (root == RootType::Table && slot == 1).then_some(0x200),
        |_| Some(valid_cbv_prov(0x1000_0000)),
        |va, len, h| tracker.overlaps(va, len, h).then_some(UnresolvedWhy::CbvGpuTainted),
        |_| Some(77),
        &mut Vec::new(),
        &mut Vec::new(),
    );
    assert_eq!(err, Err(UnresolvedWhy::CbvGpuTainted));

    // 6. Stale span_live fails closed with `CbvOob`.
    let mut stale = valid_cbv_prov(0x1000_0000);
    stale.span_live = false;
    let err = resolve_stage_refs(
        &refs,
        None,
        |root, slot, _| (root == RootType::Table && slot == 1).then_some(0x200),
        |_| Some(stale),
        |_, _, _| None,
        |_| Some(77),
        &mut Vec::new(),
        &mut Vec::new(),
    );
    assert_eq!(err, Err(UnresolvedWhy::CbvOob));
}

#[test]
fn subresource_and_alias_footprint_checks_catch_every_hazard() {
    let depth_att = AttachmentFootprint {
        texture_handle: 0xD320,
        resource_key: 0x100,
        alias_address: Some(0x5000_0000),
        byte_range: Some((0x5000_0000, 0x5080_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01), // depth plane only, mip 0 slice 0
        alloc_first_mip: 0,
        is_depth: true,
    };

    // Completely unrelated color texture -> disjoint!
    let other_color = SlotFootprint {
        texture_handle: 0xC001,
        resource_key: 0x200,
        alias_address: Some(0x6000_0000),
        byte_range: Some((0x6000_0000, 0x6040_0000)),
        subresource: SubresourceFootprint::all_subresources(),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(!slot_aliases_attachment(&depth_att, &other_color));

    // Same texture (alloc_first_mip == 0), different mip -> disjoint!
    let other_mip = SlotFootprint {
        texture_handle: 0xD320,
        resource_key: 0x100,
        alias_address: None,
        byte_range: None,
        subresource: SubresourceFootprint::single(1, 0, 0b01),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(!slot_aliases_attachment(&depth_att, &other_mip));

    // Same texture (alloc_first_mip == 0), same mip/slice, stencil-only plane -> disjoint from depth-only plane!
    let stencil_plane = SlotFootprint {
        texture_handle: 0xD320,
        resource_key: 0x100,
        alias_address: None,
        byte_range: None,
        subresource: SubresourceFootprint::single(0, 0, 0b10),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(!slot_aliases_attachment(&depth_att, &stencil_plane));

    // Same guest resource_key across TWO DIFFERENT Metal texture wrappers -> MUST unconditionally alias!
    let different_wrapper_same_res = SlotFootprint {
        texture_handle: 0xD321,
        resource_key: 0x100,
        alias_address: None,
        byte_range: None,
        subresource: SubresourceFootprint::single(2, 0, 0b10),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(slot_aliases_attachment(&depth_att, &different_wrapper_same_res));

    // Same texture_handle, but trimmed (`alloc_first_mip > 0`) -> MUST unconditionally alias even on different mip!
    let trimmed_att = AttachmentFootprint { alloc_first_mip: 1, ..depth_att };
    assert!(slot_aliases_attachment(&trimmed_att, &other_mip));
    let trimmed_slot = SlotFootprint { alloc_first_mip: 1, ..other_mip };
    assert!(slot_aliases_attachment(&depth_att, &trimmed_slot));

    // Placed view starting BEFORE attachment and overlapping into it -> MUST alias!
    let placed_before_overlap = SlotFootprint {
        texture_handle: 0,
        resource_key: 0,
        alias_address: Some(0x4FC0_0000),
        byte_range: Some((0x4FC0_0000, 0x5010_0000)),
        subresource: SubresourceFootprint::all_subresources(),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(slot_aliases_attachment(&depth_att, &placed_before_overlap));

    // Same texture, overlapping mip range -> ALIAS!
    let overlapping_mip = SlotFootprint {
        texture_handle: 0xD320,
        resource_key: 0x100,
        alias_address: None,
        byte_range: None,
        subresource: SubresourceFootprint { first_mip: 0, mip_count: 3, first_slice: 0, slice_count: 1, plane_mask: 0b01 },
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(slot_aliases_attachment(&depth_att, &overlapping_mip));

    // Different resource_key & texture_handle, SAME placed alias_address -> ALIAS!
    let placed_alias = SlotFootprint {
        texture_handle: 0x9999,
        resource_key: 0x999,
        alias_address: Some(0x5000_0000),
        byte_range: None,
        subresource: SubresourceFootprint::single(3, 2, 0b10),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(slot_aliases_attachment(&depth_att, &placed_alias));

    // Different resource_key & alias_address, OVERLAPPING heap byte_range -> ALIAS!
    let heap_range_alias = SlotFootprint {
        texture_handle: 0x8888,
        resource_key: 0x888,
        alias_address: Some(0x5040_0000),
        byte_range: Some((0x5040_0000, 0x5090_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    assert!(slot_aliases_attachment(&depth_att, &heap_range_alias));

    // Conservative unknown slot -> ALIAS!
    let conservative = SlotFootprint { conservative_alias_all: true, ..Default::default() };
    assert!(slot_aliases_attachment(&depth_att, &conservative));
}

#[test]
fn decide_exact_sample_crosscheck_and_color_feedback() {
    // Disproves false unknown_heap_has_z when exact slots only touch diffuse textures (slots 2, 3).
    let resolved = ResolvedDrawImageSlots {
        reads: vec![2, 3],
        writes: vec![],
        cbv_resolved_count: 2,
    };
    let v = decide_exact_sample(
        Mode::On,
        true,
        true,
        Some(&resolved),
        None,
        Some(&[]),
        None,
        |s| s == 10, // Z is in slot 10
        |s| s == 20, // Color RT0 is in slot 20
    );
    assert!(!v.samples_depth);
    assert!(!v.samples_color);
    assert!(v.disproved_depth_sample);
    assert!(!v.real_hazard);
    assert!(!v.mismatch);

    // Genuine depth-SRV read (slot 10) -> BLOCKED as real hazard!
    let resolved_z = ResolvedDrawImageSlots {
        reads: vec![2, 10],
        writes: vec![],
        cbv_resolved_count: 1,
    };
    let v = decide_exact_sample(
        Mode::On,
        true,
        true,
        Some(&resolved_z),
        None,
        Some(&[]),
        None,
        |s| s == 10,
        |s| s == 20,
    );
    assert!(v.samples_depth);
    assert!(!v.disproved_depth_sample);
    assert!(v.real_hazard);
    assert!(!v.mismatch);

    // Genuine color-as-SRV feedback (slot 20) -> BLOCKED as real hazard!
    let resolved_rt = ResolvedDrawImageSlots {
        reads: vec![2, 20],
        writes: vec![],
        cbv_resolved_count: 1,
    };
    let v = decide_exact_sample(
        Mode::On,
        true,
        true,
        Some(&resolved_rt),
        None,
        Some(&[]),
        None,
        |s| s == 10,
        |s| s == 20,
    );
    assert!(!v.samples_depth);
    assert!(v.samples_color);
    assert!(!v.disproved_depth_sample);
    assert!(v.real_hazard);
    assert!(!v.mismatch);

    // Cross-check failure: known_reads contains slot 10 (Z) missing from resolved -> fail closed + mismatch!
    let v = decide_exact_sample(
        Mode::On,
        true,
        true,
        Some(&resolved),
        Some(&[10]),
        Some(&[]),
        None,
        |s| s == 10,
        |s| s == 20,
    );
    assert!(v.samples_depth);
    assert!(v.mismatch);
    assert!(!v.disproved_depth_sample);
}

// ---------------------------------------------------------------------------
// 2. Realistic GTA VI Frame Render-Pass Suite (GBuffer 6xMRT+D32S8 1706x960,
//    Lighting, Shadows, Hair, Transparents) + Standalone Verifier
// ---------------------------------------------------------------------------

struct FrameEvalStats {
    total_same_att_pairs: u64,
    oracle_safe_pairs: u64,
    oracle_safe_mb: f64,
    baseline_merged_pairs: u64,
    baseline_saved_mb: f64,
    exact_merged_pairs: u64,
    exact_saved_mb: f64,
    exact_blocked_real_hazards: u64,
    false_merges: u64,
    depth_conflicts_baseline: u64,
    depth_conflicts_exact: u64,
}

fn evaluate_frame(heap: &OracleHeap, ops: &[OracleOp], allow_buffer_writers: bool) -> FrameEvalStats {
    let mut stats = FrameEvalStats {
        total_same_att_pairs: 0,
        oracle_safe_pairs: 0,
        oracle_safe_mb: 0.0,
        baseline_merged_pairs: 0,
        baseline_saved_mb: 0.0,
        exact_merged_pairs: 0,
        exact_saved_mb: 0.0,
        exact_blocked_real_hazards: 0,
        false_merges: 0,
        depth_conflicts_baseline: 0,
        depth_conflicts_exact: 0,
    };

    let mut i = 0;
    while i < ops.len() {
        let OracleOp::Draw(head) = &ops[i] else {
            i += 1;
            continue;
        };
        let mut prior_oracle: Vec<&OracleDraw> = vec![head.as_ref()];
        let mut prior_base: Vec<&OracleDraw> = vec![head.as_ref()];
        let mut prior_exact: Vec<&OracleDraw> = vec![head.as_ref()];
        let mut j = i + 1;
        while j < ops.len() {
            let mut barriers: Vec<&OracleOp> = Vec::new();
            while j < ops.len() && matches!(ops[j], OracleOp::Barrier { .. }) {
                barriers.push(&ops[j]);
                j += 1;
            }
            if j >= ops.len() {
                break;
            }
            let OracleOp::Draw(next) = &ops[j] else {
                break;
            };
            if head.attachments != next.attachments || head.depth_attachment != next.depth_attachment {
                break;
            }

            if barriers.is_empty() {
                // Adjacent draws: check RenderDepthConflict!
                let base_v = planner_can_merge(heap, &prior_base, &[], next, true, false);
                let exact_v = planner_can_merge(heap, &prior_exact, &[], next, true, true);
                let oracle_v = oracle_can_merge(heap, &prior_oracle, &[], next, true);
                let oracle_on_exact_run = oracle_can_merge(heap, &prior_exact, &[], next, true);
                if base_v == HazardVerdict::DepthShadowConflict {
                    stats.depth_conflicts_baseline += 1;
                }
                if exact_v == HazardVerdict::DepthShadowConflict {
                    stats.depth_conflicts_exact += 1;
                }
                if exact_v == HazardVerdict::Safe && oracle_on_exact_run != HazardVerdict::Safe {
                    stats.false_merges += 1;
                }
                if oracle_v == HazardVerdict::Safe {
                    prior_oracle.push(next);
                } else {
                    prior_oracle.clear();
                    prior_oracle.push(next);
                }
                if base_v == HazardVerdict::Safe {
                    prior_base.push(next);
                } else {
                    prior_base.clear();
                    prior_base.push(next);
                }
                if exact_v == HazardVerdict::Safe {
                    prior_exact.push(next);
                } else {
                    prior_exact.clear();
                    prior_exact.push(next);
                }
                j += 1;
                continue;
            }

            // SameAttachments split across barrier(s): compare Oracle vs Baseline vs Exact!
            stats.total_same_att_pairs += 1;
            let load_store_mb = (2 * head.attachment_bytes) as f64 / (1024.0 * 1024.0);

            let oracle_v = oracle_can_merge(heap, &prior_oracle, &barriers, next, allow_buffer_writers);
            let base_v = planner_can_merge(heap, &prior_base, &barriers, next, allow_buffer_writers, false);
            let exact_v = planner_can_merge(heap, &prior_exact, &barriers, next, allow_buffer_writers, true);

            // CRITICAL INVARIANT: verify exact decision against ground-truth oracle on the EXACT same `prior_exact` run!
            let oracle_on_exact_run = oracle_can_merge(heap, &prior_exact, &barriers, next, allow_buffer_writers);
            if exact_v == HazardVerdict::Safe && oracle_on_exact_run != HazardVerdict::Safe {
                stats.false_merges += 1;
            }

            if oracle_v == HazardVerdict::Safe {
                stats.oracle_safe_pairs += 1;
                stats.oracle_safe_mb += load_store_mb;
                prior_oracle.push(next);
            } else {
                prior_oracle.clear();
                prior_oracle.push(next);
            }

            if base_v == HazardVerdict::Safe {
                stats.baseline_merged_pairs += 1;
                stats.baseline_saved_mb += load_store_mb;
                prior_base.push(next);
            } else {
                prior_base.clear();
                prior_base.push(next);
            }

            if exact_v == HazardVerdict::Safe {
                stats.exact_merged_pairs += 1;
                stats.exact_saved_mb += load_store_mb;
                prior_exact.push(next);
            } else {
                if oracle_on_exact_run != HazardVerdict::Safe {
                    stats.exact_blocked_real_hazards += 1;
                }
                prior_exact.clear();
                prior_exact.push(next);
            }

            j += 1;
        }
        i = j;
    }
    stats
}

fn build_realistic_gtavi_frame() -> (OracleHeap, Vec<OracleOp>) {
    // Resolution: 1706x960 (Wave 12.10b Series S / SX-RT GBuffer)
    const W: u64 = 1706;
    const H: u64 = 960;
    const PX: u64 = W * H;

    // 6xMRT GBuffer (4xRGBA8 + 2xRGBA16F = 32 B/px) + D32S8 (5 B/px) => 37 B/px => 60.6 MB one-way, 121.2 MB load+store!
    let gbuf_rts: Vec<AttachmentFootprint> = (0..6u64)
        .map(|k| AttachmentFootprint {
            texture_handle: 0x1000 + k,
            resource_key: 0x100 + k as usize,
            alias_address: Some(0x1000_0000 + (k as usize) * 0x0100_0000),
            byte_range: Some((0x1000_0000 + k * 0x0100_0000, 0x1000_0000 + (k + 1) * 0x0100_0000)),
            subresource: SubresourceFootprint::single(0, 0, 0b01),
            alloc_first_mip: 0,
            is_depth: false,
        })
        .collect();
    let main_z = AttachmentFootprint {
        texture_handle: 0xD000,
        resource_key: 0xD00,
        alias_address: Some(0x2000_0000),
        byte_range: Some((0x2000_0000, 0x20A0_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b11),
        alloc_first_mip: 0,
        is_depth: true,
    };
    let gbuf_bytes = PX * (4 * 4 + 2 * 8 + 5); // 60,597,120 B (~57.79 MiB one-way, ~115.58 MiB load+store)

    // Lighting pass: 2xRGBA16F + D32S8 => 21 B/px (~32.8 MiB one-way, ~65.6 MiB load+store)
    let light_rts = vec![
        AttachmentFootprint {
            texture_handle: 0x2000,
            resource_key: 0x200,
            alias_address: Some(0x3000_0000),
            byte_range: Some((0x3000_0000, 0x3100_0000)),
            subresource: SubresourceFootprint::single(0, 0, 0b01),
            alloc_first_mip: 0,
            is_depth: false,
        },
        AttachmentFootprint {
            texture_handle: 0x2001,
            resource_key: 0x201,
            alias_address: Some(0x3100_0000),
            byte_range: Some((0x3100_0000, 0x3200_0000)),
            subresource: SubresourceFootprint::single(0, 0, 0b01),
            alloc_first_mip: 0,
            is_depth: false,
        },
    ];
    let light_bytes = PX * (2 * 8 + 5);

    // Shadow cascade: 2048x2048 D32F => 16 MiB one-way, 32 MiB load+store
    let shadow_z = AttachmentFootprint {
        texture_handle: 0xD100,
        resource_key: 0xD10,
        alias_address: Some(0x2800_0000),
        byte_range: Some((0x2800_0000, 0x2900_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_depth: true,
    };
    let shadow_bytes = 2048 * 2048 * 4;

    // Hair / Transparent: 1xRGBA16F + D32S8 => 13 B/px (~20.3 MiB one-way, ~40.6 MiB load+store)
    let hair_rts = vec![light_rts[0]];
    let hair_bytes = PX * (8 + 5);

    // Build shared view heap with:
    // - Slots 0..63: diffuse/normal/roughness/LUT textures (unrelated to attachments)
    // - Slot 100: native SRV of `main_z` (causes baseline unknown_heap_has_z on EVERY CBV-indexed draw!)
    // - Slot 101: shadow UAV of `main_z` (causes baseline RenderDepthConflict on dynamic image_store!)
    // - Slot 102: native SRV of `shadow_z`
    // - Slot 103: shadow UAV of `shadow_z`
    // - Slot 110: SRV of GBuffer RT0 (for color-as-SRV feedback hazard!)
    // - Slot 111: Placed alias overlapping `main_z` byte_range `[0x2040_0000, 0x2080_0000)`!
    let mut heap = OracleHeap::default();
    for s in 0..64u32 {
        heap.slots.insert(
            s,
            SlotFootprint {
                texture_handle: 0x5000 + u64::from(s),
                resource_key: 0x5000 + s as usize,
                alias_address: Some(0x4000_0000 + (s as usize) * 0x10_0000),
                byte_range: Some((0x4000_0000 + u64::from(s) * 0x10_0000, 0x4000_0000 + u64::from(s + 1) * 0x10_0000)),
                subresource: SubresourceFootprint::all_subresources(),
                alloc_first_mip: 0,
                is_uav: false,
                conservative_alias_all: false,
            },
        );
    }
    let main_z_srv = SlotFootprint {
        texture_handle: main_z.texture_handle,
        resource_key: main_z.resource_key,
        alias_address: main_z.alias_address,
        byte_range: main_z.byte_range,
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    let main_z_uav = SlotFootprint { is_uav: true, ..main_z_srv };
    heap.slots.insert(100, main_z_srv);
    heap.depth_slots.insert(100, (false, main_z_srv));
    heap.slots.insert(101, main_z_uav);
    heap.depth_slots.insert(101, (true, main_z_uav));

    let shadow_z_srv = SlotFootprint {
        texture_handle: shadow_z.texture_handle,
        resource_key: shadow_z.resource_key,
        alias_address: shadow_z.alias_address,
        byte_range: shadow_z.byte_range,
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    let shadow_z_uav = SlotFootprint { is_uav: true, ..shadow_z_srv };
    heap.slots.insert(102, shadow_z_srv);
    heap.depth_slots.insert(102, (false, shadow_z_srv));
    heap.slots.insert(103, shadow_z_uav);
    heap.depth_slots.insert(103, (true, shadow_z_uav));

    heap.slots.insert(
        110,
        SlotFootprint {
            texture_handle: gbuf_rts[0].texture_handle,
            resource_key: gbuf_rts[0].resource_key,
            alias_address: gbuf_rts[0].alias_address,
            byte_range: gbuf_rts[0].byte_range,
            subresource: SubresourceFootprint::all_subresources(),
            alloc_first_mip: 0,
            is_uav: false,
            conservative_alias_all: false,
        },
    );
    let placed_z_alias = SlotFootprint {
        texture_handle: 0xDEAD,
        resource_key: 0xDEAD,
        alias_address: Some(0x2040_0000),
        byte_range: Some((0x2040_0000, 0x2080_0000)),
        subresource: SubresourceFootprint::all_subresources(),
        alloc_first_mip: 0,
        is_uav: false,
        conservative_alias_all: false,
    };
    heap.slots.insert(111, placed_z_alias);

    let mut ops = Vec::new();
    let uav_barrier = || OracleOp::Barrier {
        any: false,
        named_resources: vec![0x9999], // unrelated buffer UAV
        named_byte_ranges: vec![],
    };

    // --- Stage 1: GBuffer 6xMRT + D32S8 (16 SameAttachments splits: 12 safe, 4 genuine hazards) ---
    for idx in 0..17u32 {
        let is_z_hazard = idx == 6; // genuine depth-SRV sample!
        let is_color_hazard = idx == 10; // genuine color-as-SRV feedback!
        let is_placed_alias = idx == 13; // genuine placed byte-range alias of main_z!
        let is_unresolved = idx == 15; // per-lane dynamic index -> stays conservative!
        let read_slots = if is_z_hazard {
            vec![1, 2, 100]
        } else if is_color_hazard {
            vec![3, 110]
        } else if is_placed_alias {
            vec![4, 111]
        } else {
            vec![(idx % 32), (idx % 32) + 1]
        };
        let exact_resolved = (!is_unresolved).then(|| ResolvedDrawImageSlots {
            reads: read_slots.clone(),
            writes: vec![],
            cbv_resolved_count: read_slots.len() as u32,
        });
        ops.push(OracleOp::Draw(Box::new(OracleDraw {
            attachments: gbuf_rts.clone(),
            depth_attachment: Some(main_z),
            attachment_bytes: gbuf_bytes,
            writes_depth: idx % 2 == 0, // alternating depth-write & depth-test-only draws!
            writes_color: true,
            writes_buffer_uav: idx % 3 == 0,
            writes_image_uav: false,
            reads_indirect_args: false,
            uav_boundary: false,
            baseline_reads_unknown: true,
            baseline_writes_unknown: false,
            true_read_slots: read_slots,
            true_write_slots: vec![],
            exact_resolved,
        })));
        if idx < 16 {
            ops.push(uav_barrier());
        }
    }

    // Add 10 adjacent GBuffer draws with CBV-indexed non-depth image_stores (`RenderDepthConflict` candidates)
    for idx in 0..10u32 {
        let writes = vec![50 + (idx % 4)]; // non-depth color UAV slots
        let reads = vec![10 + (idx % 8), 50 + (idx % 4)];
        ops.push(OracleOp::Draw(Box::new(OracleDraw {
            attachments: gbuf_rts.clone(),
            depth_attachment: Some(main_z),
            attachment_bytes: gbuf_bytes,
            writes_depth: true,
            writes_color: true,
            writes_buffer_uav: false,
            writes_image_uav: false,
            reads_indirect_args: false,
            uav_boundary: false,
            baseline_reads_unknown: true,
            baseline_writes_unknown: true,
            true_read_slots: reads.clone(),
            true_write_slots: writes.clone(),
            exact_resolved: Some(ResolvedDrawImageSlots {
                reads,
                writes,
                cbv_resolved_count: 2,
            }),
        })));
    }

    ops.push(OracleOp::ClearOrResolve {
        resource_key: main_z.resource_key,
        byte_range: main_z.byte_range,
    });

    // --- Stage 2: Shadow Cascades (8 SameAttachments splits, all safe depth writers w/ alpha-test diffuse CBV) ---
    for idx in 0..9u32 {
        let reads = vec![20 + (idx % 16)];
        ops.push(OracleOp::Draw(Box::new(OracleDraw {
            attachments: vec![],
            depth_attachment: Some(shadow_z),
            attachment_bytes: shadow_bytes,
            writes_depth: true,
            writes_color: false,
            writes_buffer_uav: false,
            writes_image_uav: false,
            reads_indirect_args: false,
            uav_boundary: false,
            baseline_reads_unknown: true,
            baseline_writes_unknown: false,
            true_read_slots: reads.clone(),
            true_write_slots: vec![],
            exact_resolved: Some(ResolvedDrawImageSlots {
                reads,
                writes: vec![],
                cbv_resolved_count: 1,
            }),
        })));
        if idx < 8 {
            ops.push(uav_barrier());
        }
    }

    ops.push(OracleOp::OtherOp);

    // --- Stage 3: Deferred Lighting (10 SameAttachments splits: 8 safe, 2 genuine depth-SRV + write hazards) ---
    for idx in 0..11u32 {
        let writes_z = idx == 4 || idx == 8;
        let samples_z = idx == 5 || idx == 9;
        let reads = if samples_z { vec![5, 100] } else { vec![5, 6] };
        ops.push(OracleOp::Draw(Box::new(OracleDraw {
            attachments: light_rts.clone(),
            depth_attachment: Some(main_z),
            attachment_bytes: light_bytes,
            writes_depth: writes_z,
            writes_color: true,
            writes_buffer_uav: idx % 4 == 0,
            writes_image_uav: false,
            reads_indirect_args: false,
            uav_boundary: false,
            baseline_reads_unknown: true,
            baseline_writes_unknown: false,
            true_read_slots: reads.clone(),
            true_write_slots: vec![],
            exact_resolved: Some(ResolvedDrawImageSlots {
                reads,
                writes: vec![],
                cbv_resolved_count: 2,
            }),
        })));
        if idx < 10 {
            ops.push(uav_barrier());
        }
    }

    ops.push(OracleOp::OtherOp);

    // --- Stage 4: Hair & Transparents (10 SameAttachments splits: 8 safe, 2 genuine hazards) ---
    for idx in 0..11u32 {
        let is_refraction_z = idx == 4;
        let is_named_att_barrier = idx == 7;
        let reads = if is_refraction_z { vec![7, 100] } else { vec![7, 8] };
        ops.push(OracleOp::Draw(Box::new(OracleDraw {
            attachments: hair_rts.clone(),
            depth_attachment: Some(main_z),
            attachment_bytes: hair_bytes,
            writes_depth: idx < 4,
            writes_color: true,
            writes_buffer_uav: false,
            writes_image_uav: false,
            reads_indirect_args: false,
            uav_boundary: false,
            baseline_reads_unknown: true,
            baseline_writes_unknown: false,
            true_read_slots: reads.clone(),
            true_write_slots: vec![],
            exact_resolved: Some(ResolvedDrawImageSlots {
                reads,
                writes: vec![],
                cbv_resolved_count: 2,
            }),
        })));
        if idx < 10 {
            if is_named_att_barrier {
                ops.push(OracleOp::Barrier {
                    any: false,
                    named_resources: vec![hair_rts[0].resource_key],
                    named_byte_ranges: vec![],
                });
            } else {
                ops.push(uav_barrier());
            }
        }
    }

    (heap, ops)
}

#[test]
fn gtavi_frame_tbdr_benchmark_and_oracle_verification() {
    let (heap, ops) = build_realistic_gtavi_frame();
    let stats = evaluate_frame(&heap, &ops, true);

    let baseline_rate = if stats.oracle_safe_pairs > 0 {
        100.0 * stats.baseline_merged_pairs as f64 / stats.oracle_safe_pairs as f64
    } else {
        0.0
    };
    let exact_rate = if stats.oracle_safe_pairs > 0 {
        100.0 * stats.exact_merged_pairs as f64 / stats.oracle_safe_pairs as f64
    } else {
        0.0
    };

    eprintln!(
        "[W12-313 GTA VI Frame Benchmark] total_same_att_pairs={} oracle_safe={} ({:.1} MB) \
         baseline_merged={} ({:.1}%, {:.1} MB) exact_merged={} ({:.1}%, {:.1} MB saved) \
         blocked_real_hazards={} false_merges={} depth_conflicts: {} -> {}",
        stats.total_same_att_pairs,
        stats.oracle_safe_pairs,
        stats.oracle_safe_mb,
        stats.baseline_merged_pairs,
        baseline_rate,
        stats.baseline_saved_mb,
        stats.exact_merged_pairs,
        exact_rate,
        stats.exact_saved_mb,
        stats.exact_blocked_real_hazards,
        stats.false_merges,
        stats.depth_conflicts_baseline,
        stats.depth_conflicts_exact,
    );

    assert_eq!(stats.false_merges, 0, "MUST have ZERO false merges!");
    assert!(
        exact_rate > 85.0,
        "expected >85% safe SameAttachments merge rate, got {exact_rate:.1}%"
    );
    assert!(
        exact_rate > baseline_rate + 50.0,
        "expected massive improvement over baseline ({baseline_rate:.1}% -> {exact_rate:.1}%)"
    );
    assert!(
        stats.exact_saved_mb > 1000.0,
        "expected >1,000 MB/frame mergeable_mb saved on GTA VI GBuffer+Lighting+Shadow+Hair frame, got {:.1} MB",
        stats.exact_saved_mb
    );
    assert!(stats.exact_blocked_real_hazards >= 5, "must block all real depth/color/placed/barrier hazards");
    assert!(
        stats.depth_conflicts_baseline > 0 && stats.depth_conflicts_exact == 0,
        "expected RenderDepthConflict elimination: {} -> {}",
        stats.depth_conflicts_baseline,
        stats.depth_conflicts_exact
    );
}

// ---------------------------------------------------------------------------
// 3. Exhaustive Randomized Property-Based Verifier (>= 2,500 scenarios)
// ---------------------------------------------------------------------------

struct Rng64(u64);

impl Rng64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: u64) -> u64 {
        if upper == 0 { 0 } else { self.next() % upper }
    }

    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.range(den) < num
    }
}

#[test]
fn randomized_2500_scenarios_zero_false_merges_against_ground_truth_oracle() {
    const SCENARIOS: usize = 2500;
    let mut rng = Rng64(0x5712_3130_CAFE_BABE);

    let mut total_pairs = 0u64;
    let mut total_oracle_safe = 0u64;
    let mut total_baseline_merged = 0u64;
    let mut total_exact_merged = 0u64;
    let mut total_exact_saved_mb = 0.0f64;
    let mut total_blocked_real = 0u64;
    let mut total_false_merges = 0u64;

    for scenario in 0..SCENARIOS {
        let num_rts = 1 + rng.range(6) as usize;
        let has_depth = rng.chance(9, 10);
        let depth_has_stencil = rng.chance(3, 4);
        let allow_buffer_writers = rng.chance(3, 4);

        let rts: Vec<AttachmentFootprint> = (0..num_rts)
            .map(|k| {
                let base = 0x1000_0000u64 + (k as u64) * 0x0100_0000;
                AttachmentFootprint {
                    texture_handle: 0x1000 + k as u64,
                    resource_key: 0x100 + k,
                    alias_address: Some(base as usize),
                    byte_range: Some((base, base + 0x0080_0000)),
                    subresource: SubresourceFootprint::single(rng.range(2) as u32, rng.range(2) as u32, 0b01),
                    alloc_first_mip: 0,
                    is_depth: false,
                }
            })
            .collect();

        let depth_att = has_depth.then(|| AttachmentFootprint {
            texture_handle: 0xD000,
            resource_key: 0xD00,
            alias_address: Some(0x2000_0000),
            byte_range: Some((0x2000_0000, 0x2080_0000)),
            subresource: SubresourceFootprint::single(
                rng.range(2) as u32,
                rng.range(2) as u32,
                if depth_has_stencil { 0b11 } else { 0b01 },
            ),
            alloc_first_mip: 0,
            is_depth: true,
        });

        let att_bytes = (num_rts as u64 * 8 + u64::from(has_depth) * 5) * 1706 * 960;

        // Build randomized view heap with unrelated textures, depth SRV/UAV, color SRV/UAV,
        // different-mip views, placed-address aliases, and overlapping byte-range aliases.
        let mut heap = OracleHeap::default();
        for s in 0..24u32 {
            let base = 0x4000_0000u64 + u64::from(s) * 0x0010_0000;
            heap.slots.insert(
                s,
                SlotFootprint {
                    texture_handle: 0x5000 + u64::from(s),
                    resource_key: 0x5000 + s as usize,
                    alias_address: Some(base as usize),
                    byte_range: Some((base, base + 0x0008_0000)),
                    subresource: SubresourceFootprint::all_subresources(),
                    alloc_first_mip: 0,
                    is_uav: s >= 20,
                    conservative_alias_all: false,
                },
            );
        }
        if let Some(z) = depth_att {
            // Slot 30: exact depth SRV of attachment
            let z_srv = SlotFootprint {
                texture_handle: z.texture_handle,
                resource_key: z.resource_key,
                alias_address: z.alias_address,
                byte_range: z.byte_range,
                subresource: z.subresource,
                alloc_first_mip: 0,
                is_uav: false,
                conservative_alias_all: false,
            };
            // Slot 31: shadow depth UAV of attachment
            let z_uav = SlotFootprint { is_uav: true, ..z_srv };
            // Slot 32: different mip of same depth texture (NO alias_address/byte_range overlap -> disjoint!)
            let z_other_mip = SlotFootprint {
                texture_handle: z.texture_handle,
                resource_key: z.resource_key,
                alias_address: None,
                byte_range: None,
                subresource: SubresourceFootprint::single(z.subresource.first_mip + 1, z.subresource.first_slice, 0b01),
                alloc_first_mip: 0,
                is_uav: false,
                conservative_alias_all: false,
            };
            // Slot 33: placed byte-range alias overlapping z!
            let z_range_alias = SlotFootprint {
                texture_handle: 0x7777,
                resource_key: 0x7777,
                alias_address: Some(0x2040_0000),
                byte_range: Some((0x2040_0000, 0x2090_0000)),
                subresource: SubresourceFootprint::all_subresources(),
                alloc_first_mip: 0,
                is_uav: false,
                conservative_alias_all: false,
            };
            // Slot 34: unrelated depth texture (shadow map)
            let other_z = SlotFootprint {
                texture_handle: 0xD999,
                resource_key: 0xD999,
                alias_address: Some(0x2900_0000),
                byte_range: Some((0x2900_0000, 0x2940_0000)),
                subresource: SubresourceFootprint::single(0, 0, 0b01),
                alloc_first_mip: 0,
                is_uav: false,
                conservative_alias_all: false,
            };
            heap.slots.insert(30, z_srv);
            heap.depth_slots.insert(30, (false, z_srv));
            heap.slots.insert(31, z_uav);
            heap.depth_slots.insert(31, (true, z_uav));
            heap.slots.insert(32, z_other_mip);
            heap.depth_slots.insert(32, (false, z_other_mip));
            heap.slots.insert(33, z_range_alias);
            heap.slots.insert(34, other_z);
            heap.depth_slots.insert(34, (false, other_z));
        }
        // Slot 40: SRV of color RT0; Slot 41: UAV of color RT0; Slot 42: placed alias of RT0!
        let rt0 = rts[0];
        heap.slots.insert(
            40,
            SlotFootprint {
                texture_handle: rt0.texture_handle,
                resource_key: rt0.resource_key,
                alias_address: rt0.alias_address,
                byte_range: rt0.byte_range,
                subresource: SubresourceFootprint::all_subresources(),
                alloc_first_mip: 0,
                is_uav: false,
                conservative_alias_all: false,
            },
        );
        heap.slots.insert(
            41,
            SlotFootprint {
                texture_handle: rt0.texture_handle,
                resource_key: rt0.resource_key,
                alias_address: rt0.alias_address,
                byte_range: rt0.byte_range,
                subresource: SubresourceFootprint::all_subresources(),
                alloc_first_mip: 0,
                is_uav: true,
                conservative_alias_all: false,
            },
        );
        heap.slots.insert(
            42,
            SlotFootprint {
                texture_handle: 0x6666,
                resource_key: 0x6666,
                alias_address: rt0.alias_address,
                byte_range: None,
                subresource: SubresourceFootprint::all_subresources(),
                alloc_first_mip: 0,
                is_uav: false,
                conservative_alias_all: false,
            },
        );

        let num_draws = 4 + rng.range(7) as usize;
        let mut ops = Vec::with_capacity(num_draws * 2);
        for d_idx in 0..num_draws {
            let mut true_reads = vec![rng.range(20) as u32, rng.range(20) as u32];
            let mut true_writes = Vec::new();
            // Inject real hazards probabilistically (~20% of draws)
            let roll = rng.range(100);
            if has_depth && roll < 6 {
                true_reads.push(30); // genuine depth-SRV!
            } else if has_depth && roll < 9 {
                true_reads.push(33); // placed byte-range alias of depth!
            } else if has_depth && roll < 12 {
                true_reads.push(32); // disjoint mip of depth!
            } else if has_depth && roll < 15 {
                true_reads.push(34); // unrelated depth texture!
            } else if roll < 18 {
                true_reads.push(40); // genuine color-as-SRV feedback!
            } else if roll < 20 {
                true_reads.push(42); // placed alias of color RT0!
            } else if roll < 22 {
                true_reads.push(41);
                true_writes.push(41); // color-as-UAV!
            } else if has_depth && roll < 24 {
                true_reads.push(31);
                true_writes.push(31); // shadow depth UAV write!
            }
            true_reads.sort_unstable();
            true_reads.dedup();
            true_writes.sort_unstable();
            true_writes.dedup();

            // ~90% of draws are resolvable CBV-indexed; ~10% are genuinely unresolvable (per-lane / tainted CBV)
            let resolvable = rng.chance(9, 10);
            let exact_resolved = resolvable.then(|| ResolvedDrawImageSlots {
                reads: true_reads.clone(),
                writes: true_writes.clone(),
                cbv_resolved_count: true_reads.len() as u32,
            });
            let writes_image_uav = !true_writes.is_empty() && rng.chance(1, 2);
            let writes_buffer_uav = rng.chance(1, 3);
            let reads_indirect = rng.chance(1, 8);
            let uav_boundary = rng.chance(1, 25);

            ops.push(OracleOp::Draw(Box::new(OracleDraw {
                attachments: rts.clone(),
                depth_attachment: depth_att,
                attachment_bytes: att_bytes,
                writes_depth: has_depth && rng.chance(2, 3),
                writes_color: true,
                writes_buffer_uav,
                writes_image_uav,
                reads_indirect_args: reads_indirect,
                uav_boundary,
                baseline_reads_unknown: true,
                baseline_writes_unknown: !true_writes.is_empty() && rng.chance(1, 2),
                true_read_slots: true_reads,
                true_write_slots: true_writes,
                exact_resolved,
            })));

            if d_idx + 1 < num_draws {
                let b_roll = rng.range(100);
                if b_roll < 72 {
                    ops.push(OracleOp::Barrier {
                        any: false,
                        named_resources: vec![0x9999],
                        named_byte_ranges: vec![],
                    });
                } else if b_roll < 80 {
                    ops.push(OracleOp::Barrier {
                        any: true,
                        named_resources: vec![],
                        named_byte_ranges: vec![],
                    });
                } else if b_roll < 88 {
                    let named = if has_depth && rng.chance(1, 2) {
                        depth_att.unwrap().resource_key
                    } else {
                        rts[0].resource_key
                    };
                    ops.push(OracleOp::Barrier {
                        any: false,
                        named_resources: vec![named],
                        named_byte_ranges: vec![],
                    });
                } else if b_roll < 93 {
                    ops.push(OracleOp::ClearOrResolve {
                        resource_key: rts[0].resource_key,
                        byte_range: rts[0].byte_range,
                    });
                }
                // else: adjacent draw (no barrier) -> tests RenderDepthConflict!
            }
        }

        let s = evaluate_frame(&heap, &ops, allow_buffer_writers);
        assert_eq!(
            s.false_merges, 0,
            "scenario {scenario} produced {} false merges!",
            s.false_merges
        );
        total_pairs += s.total_same_att_pairs;
        total_oracle_safe += s.oracle_safe_pairs;
        total_baseline_merged += s.baseline_merged_pairs;
        total_exact_merged += s.exact_merged_pairs;
        total_exact_saved_mb += s.exact_saved_mb;
        total_blocked_real += s.exact_blocked_real_hazards;
        total_false_merges += s.false_merges;
    }

    let base_pct = 100.0 * total_baseline_merged as f64 / total_oracle_safe.max(1) as f64;
    let exact_pct = 100.0 * total_exact_merged as f64 / total_oracle_safe.max(1) as f64;

    eprintln!(
        "[W12-313 Randomized Verifier: {SCENARIOS} scenarios] pairs={total_pairs} oracle_safe={total_oracle_safe} \
         baseline_merged={total_baseline_merged} ({base_pct:.1}%) \
         exact_merged={total_exact_merged} ({exact_pct:.1}%) \
         total_saved_mb={total_exact_saved_mb:.1} blocked_real_hazards={total_blocked_real} \
         false_merges={total_false_merges}"
    );

    assert_eq!(total_false_merges, 0, "MUST have 0 false merges across all {SCENARIOS} scenarios!");
    assert!(
        exact_pct > 75.0,
        "expected >75% safe SameAttachments merge rate across {SCENARIOS} scenarios, got {exact_pct:.1}%"
    );
    assert!(
        base_pct < 30.0,
        "baseline should merge far less due to unknown_heap_has_z, got {base_pct:.1}%"
    );
}

// ---------------------------------------------------------------------------
// 4. CPU Decision-Cost Correctness Smoke Test + Ignored Microbenchmark
// ---------------------------------------------------------------------------

#[test]
fn cpu_decision_batch_correctness_smoke() {
    let (heap, _base_ops) = build_realistic_gtavi_frame();
    let depth_att = AttachmentFootprint {
        texture_handle: 0xD000,
        resource_key: 0xD00,
        alias_address: Some(0x2000_0000),
        byte_range: Some((0x2000_0000, 0x20A0_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b11),
        alloc_first_mip: 0,
        is_depth: true,
    };
    let color_atts: [AttachmentFootprint; 6] = core::array::from_fn(|k| AttachmentFootprint {
        texture_handle: 0x1000 + k as u64,
        resource_key: 0x100 + k,
        alias_address: Some(0x1000_0000 + k * 0x0100_0000),
        byte_range: Some((0x1000_0000 + k as u64 * 0x0100_0000, 0x1000_0000 + (k as u64 + 1) * 0x0100_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_depth: false,
    });
    let resolved_draws: Vec<ResolvedDrawImageSlots> = (0..400u32)
        .map(|i| ResolvedDrawImageSlots {
            reads: vec![i % 32, (i + 1) % 32, (i + 2) % 32, (i + 3) % 32],
            writes: vec![],
            cbv_resolved_count: 4,
        })
        .collect();
    let mut slot_fps = [SlotFootprint::default(); 64];
    for (s, fp) in slot_fps.iter_mut().enumerate() {
        *fp = *heap.slots.get(&(s as u32)).unwrap();
    }
    let mut total_disproved = 0u64;
    for resolved in &resolved_draws {
        let v = decide_exact_sample(
            Mode::On,
            true,
            true,
            Some(resolved),
            None,
            Some(&[]),
            None,
            |s| slot_fps.get(s as usize).is_some_and(|fp| slot_aliases_attachment(&depth_att, fp)),
            |s| slot_fps.get(s as usize).is_some_and(|fp| color_atts.iter().any(|a| slot_aliases_attachment(a, fp))),
        );
        total_disproved += u64::from(v.disproved_depth_sample);
    }
    assert_eq!(total_disproved, 400);
}

#[test]
#[ignore = "timing benchmark measuring both stage build/resolve and decide_exact_sample"]
fn bench_tbdr_exact_build_and_decide_cost() {
    let (heap, base_ops) = build_realistic_gtavi_frame();
    let depth_att = AttachmentFootprint {
        texture_handle: 0xD000,
        resource_key: 0xD00,
        alias_address: Some(0x2000_0000),
        byte_range: Some((0x2000_0000, 0x20A0_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b11),
        alloc_first_mip: 0,
        is_depth: true,
    };
    let color_atts: [AttachmentFootprint; 6] = core::array::from_fn(|k| AttachmentFootprint {
        texture_handle: 0x1000 + k as u64,
        resource_key: 0x100 + k,
        alias_address: Some(0x1000_0000 + k * 0x0100_0000),
        byte_range: Some((0x1000_0000 + k as u64 * 0x0100_0000, 0x1000_0000 + (k as u64 + 1) * 0x0100_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_depth: false,
    });

    // Synthetic stage refs matching a 4-CBV-indexed bindless draw (mirrors SubmissionExactDrawSlots::build).
    let stage_refs = ExactImageRefs {
        refs: (0..4u32)
            .map(|k| ImageSlotRef::CbvIndexed {
                dst_root: RootType::ResourceHeap,
                dst_slot: 0,
                dst_byte_offset: 0,
                cbv_root: RootType::Table,
                cbv_slot: 1,
                cbv_byte_offset: 0x140,
                cbv_lowering: ScalarLoadLowering::Cbuffer,
                cb_offset: (k * 4) as i32,
                cb_lane: 0,
                cb_load_dwords: 1,
                cb_soffset: CbvSoffset::RootConstant {
                    const_slot: 4,
                    const_dword: 1,
                    expr: ScalarExpr { len: 1, ops: [ScalarOp::Add(4), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0)] },
                },
                expr: ScalarExpr { len: 1, ops: [ScalarOp::Shl(5), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0)] },
                is_write: false,
            })
            .collect(),
        has_cbv_refs: true,
        has_writes: false,
    };
    let prov = valid_cbv_prov(0x1000_0000);
    let mut slot_fps = [SlotFootprint::default(); 64];
    for (s, fp) in slot_fps.iter_mut().enumerate() {
        *fp = *heap.slots.get(&(s as u32)).unwrap();
    }

    const FRAMES: u32 = 200;
    let mut build_us_total = 0.0f64;
    let mut decide_us_total = 0.0f64;
    let mut total_disproved = 0u64;
    let mut out_reads = Vec::with_capacity(8);
    let mut out_writes = Vec::with_capacity(4);
    for _ in 0..FRAMES {
        let mut resolved_draws = Vec::with_capacity(400);
        let t_build = Instant::now();
        for i in 0..400u32 {
            out_reads.clear();
            out_writes.clear();
            let cbv_count = resolve_stage_refs(
                &stage_refs,
                None,
                |root, slot, dword| match (root, slot, dword) {
                    (RootType::Table, 1, 0) => Some(0x200),
                    (RootType::Constants, 4, 1) => Some(0x10),
                    _ => None,
                },
                |_| Some(prov),
                |_, _, _| None,
                |va| Some(((va - 0x1000_0000) as u32 / 4 + i) % 32),
                &mut out_reads,
                &mut out_writes,
            )
            .expect("resolve succeeds");
            out_reads.sort_unstable();
            out_reads.dedup();
            resolved_draws.push(ResolvedDrawImageSlots {
                reads: out_reads.clone(),
                writes: out_writes.clone(),
                cbv_resolved_count: cbv_count,
            });
        }
        build_us_total += t_build.elapsed().as_secs_f64() * 1e6;

        let t_decide = Instant::now();
        for resolved in &resolved_draws {
            let v = decide_exact_sample(
                Mode::On,
                true,
                true,
                Some(resolved),
                None,
                Some(&[]),
                None,
                |s| slot_fps.get(s as usize).is_some_and(|fp| slot_aliases_attachment(&depth_att, fp)),
                |s| slot_fps.get(s as usize).is_some_and(|fp| color_atts.iter().any(|a| slot_aliases_attachment(a, fp))),
            );
            total_disproved += u64::from(v.disproved_depth_sample);
        }
        decide_us_total += t_decide.elapsed().as_secs_f64() * 1e6;
        black_box(&base_ops);
    }

    eprintln!(
        "[W12-313 CPU Benchmark] 400 draws/frame x {FRAMES} frames: build={:.2} us/frame, decide={:.2} us/frame, total={:.2} us/frame (disproved={total_disproved})",
        build_us_total / f64::from(FRAMES),
        decide_us_total / f64::from(FRAMES),
        (build_us_total + decide_us_total) / f64::from(FRAMES),
    );
    assert_eq!(total_disproved, 400 * u64::from(FRAMES));
}

fn sopk(op: u32, sdst: u8, simm16: i16) -> u32 {
    0xB000_0000 | (op << 23) | (u32::from(sdst) << 16) | u32::from(simm16 as u16)
}

#[test]
fn rdna2_soffset_tracing_and_fail_closed_cases() {
    // Layout: s8 = ResourceHeap(0), s9 = Table(1), s10..s11 = Constants(4)[0..2]
    let layout = vec![
        root_param(RootType::ResourceHeap, 0, 8),
        root_param(RootType::Table, 1, 9),
        RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 10,
            slot: 4,
        },
    ];

    // 1. Register soffset = s_add_i32(Constants(4)[1], 12) + s_or_b32(..., 0)
    //    (the single most common GTA VI pattern: >60,000 sites!)
    let mut words = vec![
        s_mov_b32(0, 8),
        s_mov_b32(1, 128),
        s_mov_b32(2, 9),
        s_mov_b32(3, 128),
    ];
    words.extend(smem(0x02, 4, 2, 0x7d, 0x140)); // load CBV desc into s[4:7]
    words.push(sop2(0x02, 20, 11, 128 + 12));     // s_add_i32 s20, s11 (Constants(4)[1]), 12
    words.push(sop2(0x10, 21, 20, 128));          // s_or_b32 s21, s20, 0
    words.extend(smem(0x08, 12, 4, 21, 0));       // s_buffer_load_dword s12, s[4:7], s21 offset:0
    words.push(sop2(0x1e, 14, 12, 128 + 5));      // s_lshl_b32 s14, s12, 5
    words.extend(smem(0x03, 16, 0, 14, 0));       // load image desc into s[16:23]
    words.extend(image_load_2d(4));
    words.push(S_ENDPGM);

    let prog = make_ps_program(&words, layout.clone());
    let refs = extract_exact_image_refs(&prog).expect("root-param+add+or soffset extracts");
    assert!(refs.has_cbv_refs);
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut observed_cbv = Vec::new();
    resolve_stage_refs_with_obs(
        &refs,
        None,
        |root, slot, dword| match (root, slot, dword) {
            (RootType::Table, 1, 0) => Some(0x200),
            (RootType::Constants, 4, 1) => Some(0x20),
            _ => None,
        },
        |_| Some(valid_cbv_prov(0x1000_0000)),
        |_, _, _, _| None,
        |va| {
            // Constants(4)[1] = 0x20, + 12 = 0x2C
            assert_eq!(va, 0x1000_002C);
            Some(91)
        },
        &mut reads,
        &mut writes,
        |slot, prov, cb_byte, word| observed_cbv.push((slot, prov.va, cb_byte, word)),
    )
    .expect("root-param soffset resolves");
    assert_eq!(reads, vec![91]);
    assert_eq!(observed_cbv, vec![((0x200 + 0x140) >> 5, 0x1000_0000, 0x2C, 91)]);

    // 2. Single-hop immutable CBV soffset:
    //    s20 = s_buffer_load_dword(cbv0, off=28, soff=0)
    //    s21 = s_add_i32(s20, 4)
    //    s12 = s_buffer_load_dword(cbv0, off=0, soff=s21)
    let mut hop_words = vec![
        s_mov_b32(0, 8),
        s_mov_b32(1, 128),
        s_mov_b32(2, 9),
        s_mov_b32(3, 128),
    ];
    hop_words.extend(smem(0x02, 4, 2, 0x7d, 0x140));
    hop_words.extend(smem(0x08, 20, 4, 0x7d, 28)); // inner CBV load at byte 28
    hop_words.push(sop2(0x02, 21, 20, 128 + 4));   // s_add_i32 s21, s20, 4
    hop_words.extend(smem(0x08, 12, 4, 21, 0));    // outer CBV load at byte [cb[28] + 4]
    hop_words.push(sop2(0x1e, 14, 12, 128 + 5));   // s_lshl_b32 s14, s12, 5
    hop_words.extend(smem(0x03, 16, 0, 14, 0));
    hop_words.extend(image_load_2d(4));
    hop_words.push(S_ENDPGM);

    let hop_prog = make_ps_program(&hop_words, layout.clone());
    let hop_refs = extract_exact_image_refs(&hop_prog).expect("single-hop CBV soffset extracts");
    reads.clear();
    writes.clear();
    observed_cbv.clear();
    resolve_stage_refs_with_obs(
        &hop_refs,
        None,
        |root, slot, _| (root == RootType::Table && slot == 1).then_some(0x200),
        |_| Some(valid_cbv_prov(0x3000_0000)),
        |_, _, _, _| None,
        |va| match va {
            0x3000_001C => Some(0x40), // cb[28] = 0x40 -> +4 = 0x44
            0x3000_0044 => Some(55),   // cb[0x44] = slot 55
            other => panic!("unexpected CBV read va {other:#x}"),
        },
        &mut reads,
        &mut writes,
        |slot, prov, cb_byte, word| observed_cbv.push((slot, prov.va, cb_byte, word)),
    )
    .expect("single-hop CBV soffset resolves");
    assert_eq!(reads, vec![55]);
    // Shadow observer MUST see BOTH the hop-1 soffset CBV read AND the hop-2 index CBV read!
    assert_eq!(observed_cbv.len(), 2);
    assert_eq!(observed_cbv[0].2, 28);
    assert_eq!(observed_cbv[0].3, 0x40);
    assert_eq!(observed_cbv[1].2, 0x44);
    assert_eq!(observed_cbv[1].3, 55);

    // 3. s_mulk_i32 + s_add_i32 soffset extracts cleanly
    let mut mulk_words = vec![
        s_mov_b32(0, 8),
        s_mov_b32(1, 128),
        s_mov_b32(2, 9),
        s_mov_b32(3, 128),
    ];
    mulk_words.extend(smem(0x02, 4, 2, 0x7d, 0x140));
    mulk_words.push(s_mov_b32(20, 11));           // s20 = Constants(4)[1]
    mulk_words.push(sopk(0x10, 20, 16));          // s_mulk_i32 s20, 16
    mulk_words.push(sop2(0x02, 21, 20, 128 + 4)); // s_add_i32 s21, s20, 4
    mulk_words.extend(smem(0x08, 12, 4, 21, 0));
    mulk_words.push(sop2(0x1e, 14, 12, 128 + 5));
    mulk_words.extend(smem(0x03, 16, 0, 14, 0));
    mulk_words.extend(image_load_2d(4));
    mulk_words.push(S_ENDPGM);

    let mulk_prog = make_ps_program(&mulk_words, layout.clone());
    let mulk_refs = extract_exact_image_refs(&mulk_prog).expect("s_mulk_i32 soffset extracts");
    reads.clear();
    writes.clear();
    resolve_stage_refs(
        &mulk_refs,
        None,
        |root, slot, dword| match (root, slot, dword) {
            (RootType::Table, 1, 0) => Some(0x200),
            (RootType::Constants, 4, 1) => Some(3),
            _ => None,
        },
        |_| Some(valid_cbv_prov(0x4000_0000)),
        |_, _, _| None,
        |va| {
            // 3 * 16 + 4 = 52 = 0x34
            assert_eq!(va, 0x4000_0034);
            Some(88)
        },
        &mut reads,
        &mut writes,
    )
    .expect("s_mulk_i32 soffset resolves");
    assert_eq!(reads, vec![88]);

    // 4. Fail-closed on s_cselect_b32 (SOP2 op 0x0A) in soffset!
    let mut csel_words = vec![
        s_mov_b32(0, 8),
        s_mov_b32(1, 128),
        s_mov_b32(2, 9),
        s_mov_b32(3, 128),
    ];
    csel_words.extend(smem(0x02, 4, 2, 0x7d, 0x140));
    csel_words.push(sop2(0x0a, 21, 11, 128 + 4)); // s_cselect_b32 s21, s11, 4
    csel_words.extend(smem(0x08, 12, 4, 21, 0));
    csel_words.push(sop2(0x1e, 14, 12, 128 + 5));
    csel_words.extend(smem(0x03, 16, 0, 14, 0));
    csel_words.extend(image_load_2d(4));
    csel_words.push(S_ENDPGM);

    let csel_prog = make_ps_program(&csel_words, layout);
    assert_eq!(
        extract_exact_image_refs(&csel_prog),
        Err(UnresolvedWhy::NonCbvDynamic),
        "s_cselect_b32 soffset MUST fail closed!"
    );
}

#[test]
fn decide_exact_sample_preserves_v3_legal_excuse() {
    // Under mode `=3` (AttachmentLegal), baseline already proved `!base_samples_depth`
    // because the depth plane is written by a writable DSV (legally unreadable).
    // Even if exact slots contain slot 10 (the depth texture), `=1` MUST preserve
    // `samples_depth = false` so `=1` never merges strictly fewer passes than `=0`.
    let resolved_z = ResolvedDrawImageSlots {
        reads: vec![2, 10],
        writes: vec![],
        cbv_resolved_count: 1,
    };
    let v = decide_exact_sample(
        Mode::On,
        false, // baseline =3 legally excused depth sample!
        true,
        Some(&resolved_z),
        None,
        Some(&[]),
        None,
        |s| s == 10,
        |_| false,
    );
    assert!(!v.samples_depth, "must preserve baseline !base_samples_depth");
    assert!(!v.samples_color);
    assert!(!v.mismatch);
}

#[test]
fn negative_imm16_sign_extends_in_movk_and_addk() {
    // 1. Constant chain: s_movk_i32 s10, -32; s_addk_i32 s10, 96 -> byte offset 64 (slot 2).
    //    Without sign-extension of i16, 0xFFE0 + 96 would resolve to slot 2050.
    let mut words = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
        s_movk_i32(10, -32),
        s_addk_i32(10, 96),
    ];
    words.extend(smem(0x03, 16, 0, 10, 0)); // s_load_dwordx8 s[16:23], s[0:1], s10 + 0
    words.extend(image_load_2d(4));         // image_load s[16:23]
    words.push(S_ENDPGM);
    let prog = make_ps_program(&words, vec![root_param(RootType::ResourceHeap, 0, 8)]);
    let refs = extract_exact_image_refs(&prog).expect("negative s_movk_i32 + s_addk_i32 extracts");
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    resolve_stage_refs(
        &refs,
        None,
        |_, _, _| None,
        |_| None::<ScalarBufferProvenance>,
        |_, _, _| None,
        |_| None,
        &mut reads,
        &mut writes,
    )
    .expect("resolves constant negative imm16");
    assert_eq!(reads, vec![2], "(-32i16 as i32) + 96 == 64 -> slot 2");
    assert!(writes.is_empty());

    // 2. Dynamic CBV chain: cbv_word=10 -> (10 << 5) + (-64i16) = 320 - 64 = 256 -> slot 8.
    let mut words2 = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
        s_mov_b32(2, 9),   // s2 = s9 (Table(1))
        s_mov_b32(3, 128), // s3 = 0
    ];
    words2.extend(smem(0x02, 4, 2, 0x7d, 0x20));  // s_load_dwordx4 s[4:7], s[2:3], 0x20 (CBV at slot 1)
    words2.extend(smem(0x08, 12, 4, 0x7d, 0));    // s_buffer_load_dword s12, s[4:7], 0
    words2.push(sop2(0x1e, 10, 12, 128 + 5));     // s_lshl_b32 s10, s12, 5
    words2.push(s_addk_i32(10, -64));             // s_addk_i32 s10, -64
    words2.extend(smem(0x03, 16, 0, 10, 0));      // s_load_dwordx8 s[16:23], s[0:1], s10 + 0
    words2.extend(image_load_2d(4));              // image_load s[16:23]
    words2.push(S_ENDPGM);
    let layout2 = vec![
        root_param(RootType::ResourceHeap, 0, 8),
        root_param(RootType::Table, 1, 9),
    ];
    let prog2 = make_ps_program(&words2, layout2);
    let refs2 = extract_exact_image_refs(&prog2).expect("CBV + negative s_addk_i32 extracts");
    let mut reads2 = Vec::new();
    let mut writes2 = Vec::new();
    let cbv_va = 0x5000_0000u64;
    resolve_stage_refs(
        &refs2,
        None,
        |root, slot, _| (root == RootType::Table && slot == 1).then_some(0),
        |slot| (slot == 1).then(|| valid_cbv_prov(cbv_va)),
        |_, _, _| None,
        |va| (va == cbv_va).then_some(10),
        &mut reads2,
        &mut writes2,
    )
    .expect("resolves CBV + negative s_addk_i32");
    assert_eq!(reads2, vec![8], "(10 << 5) + (-64i16) == 256 -> slot 8");
    assert!(writes2.is_empty());
}

#[test]
#[ignore = "reads real GTA VI shaders.rpf corpus (VICTORY_TEST_SHADERS_RPF)"]
fn real_gtavi_shaders_rpf_corpus_probe() {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use victory_shader::{Container, emit};

    let path = std::env::var("VICTORY_TEST_SHADERS_RPF")
        .or_else(|_| std::env::var("VICTORY_TBDR_EXACT_CORPUS"))
        .unwrap_or_else(|_| "/work/gpu-next/data/shaders.rpf".to_string());
    let data = std::fs::read(&path).expect("read shaders.rpf");

    // Minimal SGD5 scanner (no external deps needed in victory-gpu Linux host build).
    const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
    let mut programs: Vec<NativeProgram> = Vec::new();
    let mut seen = HashSet::new();
    let mut pos = 0usize;
    while pos + 16 <= data.len() {
        let Some(rel) = data[pos..].windows(4).position(|w| w == MARKER) else {
            break;
        };
        let at = pos + rel;
        pos = at + 4;
        if at < 6 || at + 12 > data.len() {
            continue;
        }
        let n = u32::from_le_bytes(data[at - 4..at].try_into().unwrap()) as usize;
        let n2 = u32::from_le_bytes(data[at + 4..at + 8].try_into().unwrap()) as usize;
        let unpacked_size = u32::from_le_bytes(data[at + 8..at + 12].try_into().unwrap()) as usize;
        if n != n2 || n < 12 || at + n > data.len() || unpacked_size > (64 << 20) {
            continue;
        }
        let packed = &data[at + 12..at + n];
        let mut state = zlib_rs::Inflate::new(false, 15);
        let mut out = vec![0u8; unpacked_size];
        let Ok(status) = state.decompress(packed, &mut out, zlib_rs::InflateFlush::Finish) else {
            continue;
        };
        if status != zlib_rs::Status::StreamEnd || state.total_out() as usize != unpacked_size {
            continue;
        }
        let Some(len) = out.get(0x18..0x1c).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else {
            continue;
        };
        let Some(bytes) = out.get(..len) else { continue };
        let Ok(c) = Container::parse(bytes) else { continue };
        let Ok(native) = emit::container_program(&c) else { continue };
        if native.stage == HwStage::Cs {
            continue;
        }
        if !seen.insert(blake3::hash(bytes)) {
            continue;
        }
        programs.push(native);
    }

    let total_gfx = programs.len();
    // Stages: 0 = Ps, 1 = Ms, 2 = Vs, 3 = Other
    let stage_total: [AtomicUsize; 4] = Default::default();
    let stage_unknown: [AtomicUsize; 4] = Default::default();
    let stage_resolved: [AtomicUsize; 4] = Default::default();
    let panics = AtomicUsize::new(0);
    let why_counts: [AtomicUsize; WHY_COUNT] = Default::default();

    let threads = 8usize;
    let chunk_size = total_gfx.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for chunk in programs.chunks(chunk_size) {
            let stage_total = &stage_total;
            let stage_unknown = &stage_unknown;
            let stage_resolved = &stage_resolved;
            let panics = &panics;
            let why_counts = &why_counts;
            s.spawn(move || {
                for prog in chunk {
                    let si = match prog.stage {
                        HwStage::Ps => 0,
                        HwStage::Ms => 1,
                        HwStage::Vs => 2,
                        _ => 3,
                    };
                    stage_total[si].fetch_add(1, Ordering::Relaxed);
                    let bindings = super::super::metal_depth_sync::image_bindings(std::slice::from_ref(prog));
                    let mut slots = DepthImageSlots::empty();
                    slots.add(&bindings, |_, _| 0);
                    let is_unknown = slots.reads.is_none() || slots.writes.is_none();
                    if !is_unknown {
                        continue;
                    }
                    stage_unknown[si].fetch_add(1, Ordering::Relaxed);
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| extract_exact_image_refs(prog))) {
                        Ok(Ok(_)) => {
                            stage_resolved[si].fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(Err(why)) => {
                            why_counts[why as usize].fetch_add(1, Ordering::Relaxed);
                        }
                        Err(_) => {
                            panics.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });

    let names = ["PS", "MS", "VS", "Other"];
    let mut unk_sum = 0usize;
    let mut res_sum = 0usize;
    eprintln!("=== Real GTA VI shaders.rpf Corpus Probe ({total_gfx} unique non-CS graphics shaders) ===");
    for i in 0..4 {
        let tot = stage_total[i].load(Ordering::Relaxed);
        let unk = stage_unknown[i].load(Ordering::Relaxed);
        let res = stage_resolved[i].load(Ordering::Relaxed);
        if tot == 0 {
            continue;
        }
        unk_sum += unk;
        res_sum += res;
        let pct = 100.0 * res as f64 / unk.max(1) as f64;
        eprintln!("  {:5}: total={tot:5}, unknown={unk:5}, resolved={res:5} ({pct:.1}%)", names[i]);
    }
    let total_pct = 100.0 * res_sum as f64 / unk_sum.max(1) as f64;
    let total_panics = panics.load(Ordering::Relaxed);
    eprintln!("  TOTAL: total={total_gfx:5}, unknown={unk_sum:5}, resolved={res_sum:5} ({total_pct:.1}%), panics={total_panics}");
    eprint!("  Unresolved why:");
    for (i, key) in WHY_KEYS.iter().enumerate() {
        let c = why_counts[i].load(Ordering::Relaxed);
        if c != 0 {
            eprint!(" {key}={c}");
        }
    }
    eprintln!();
    assert_eq!(total_panics, 0, "MUST have 0 panics across all {total_gfx} real shaders");
    // Exact pure-uniform soundness ceiling across shaders.rpf is 7,682 / 12,567 (61.1%);
    // the remaining 4,885 (38.9%) genuinely contain loop phis, v_readfirstlane/s_ff1, or
    // per-lane VGPRs and MUST fail closed. Verify >= 60.0% (>= 98% of the soundness ceiling).
    assert!(
        total_pct >= 60.0,
        "expected >= 60.0% unknown graphics shaders resolved (>= 98% of 61.1% soundness ceiling), got {total_pct:.1}%"
    );
}

#[test]
fn real_gtavi_pure_pool_cbv_and_srv_probe_layout_resolves_and_verifies_shadow_readback() {
    use super::super::metal_ccs_hazards::{HeapKeys, live_slot_key};
    use crate::descriptor::View;

    // 1. Reproduce the exact `cbv_no_probe` root cause #1:
    //    Under default Apple Silicon U2 `VICTORY_METAL_PURE_INDEX=Full` (`gpu_pool = true`),
    //    every pure-pool buffer slot (CBV or SRV, including CBV_WRITE_THROUGH) stores its
    //    descriptor record key ONLY in `pool_ranges` (not `gpu_slots` or `guest_slots`).
    //    `probe.heap_descriptor` (`pool_keys = false`) returned `None` on 100% of them;
    //    `probe.view_slot` (`pool_keys = true`) resolves the live key!
    let pool_key = [7u32, 0x2000_0001u32];
    let make_keys = || HeapKeys {
        texture: || None,
        gpu: || None,
        pool: || Some(pool_key),
        guest: || None,
    };
    assert_eq!(
        live_slot_key(0x9000_0000, || true, false, make_keys()),
        None,
        "pool_keys=false (probe.heap_descriptor) misses 100% of pure-pool CBV/SRV slots under Index::Full"
    );
    assert_eq!(
        live_slot_key(0x9000_0000, || true, true, make_keys()),
        Some(pool_key),
        "pool_keys=true (probe.view_slot) resolves pure-pool CBV/SRV slots under Index::Full"
    );

    // 2. Reproduce root cause #2:
    //    94.0% (24,159 / 25,708) of GTA VI `CbvIndexed` refs read a read-only StructuredBuffer /
    //    ByteAddressBuffer SRV (`Table/slot=0`, `View::Shader` or `View::Placed(false)`),
    //    not just `View::Constant` (`Table/slot=1`).
    let cb_va = 0x2_0000_1000u64;
    assert_eq!(
        extract_scalar_buffer_range(&View::Constant(cb_va, 256), None, true),
        Some((cb_va, 256, true, false))
    );
    assert_eq!(extract_scalar_buffer_range(&View::Constant(cb_va, 0), None, true), None);

    // StructuredBuffer SRV (`D3D12_SRV_DIMENSION_BUFFER=1`, FirstElement=16, NumElements=4096, Stride=64 => 256 KiB).
    let srv_va = 0x2_1000_0000u64;
    let mut struct_srv_desc = [0u32; 10];
    struct_srv_desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
    struct_srv_desc[4] = 16; // FirstElement lo
    struct_srv_desc[6] = 4096; // NumElements
    struct_srv_desc[7] = 64; // StructureByteStride
    let struct_srv = View::Shader(1, Some(struct_srv_desc));
    assert_eq!(
        extract_scalar_buffer_range(&struct_srv, Some((srv_va, 1 << 20)), true),
        Some((srv_va + 16 * 64, 4096 * 64, false, true))
    );
    // Texture SRV (`named = None`) MUST be rejected.
    assert_eq!(extract_scalar_buffer_range(&struct_srv, None, true), None);

    // Raw ByteAddressBuffer SRV (`Flags = 1`, FirstElement=4, NumElements=1024 => 4 KiB).
    let mut raw_srv_desc = [0u32; 10];
    raw_srv_desc[1] = 1;
    raw_srv_desc[4] = 4;
    raw_srv_desc[6] = 1024;
    raw_srv_desc[8] = 1; // D3D12_BUFFER_SRV_FLAG_RAW
    let raw_srv = View::Shader(2, Some(raw_srv_desc));
    assert_eq!(
        extract_scalar_buffer_range(&raw_srv, Some((srv_va, 1 << 20)), true),
        Some((srv_va + 16, 4096, false, true))
    );

    // Placed read-only StructuredBuffer SRV (`View::Placed(false, ..)`):
    // with `res_desc[0] == 1` (BUFFER), `has_nonzero_stride == true`.
    let placed_va = 0x2_2000_0000u64;
    let mut placed_res_desc = [0u32; 14];
    placed_res_desc[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
    let mut placed_srv_desc = [0u32; 16];
    placed_srv_desc[1] = 1;
    placed_srv_desc[4] = 2;
    placed_srv_desc[6] = 2048;
    placed_srv_desc[7] = 64;
    placed_srv_desc[10] = placed_va as u32;
    placed_srv_desc[11] = (placed_va >> 32) as u32;
    assert_eq!(
        extract_scalar_buffer_range(&View::Placed(false, placed_res_desc, placed_srv_desc), None, true),
        Some((placed_va + 128, 2048 * 64, false, true))
    );
    // With `res_desc[0] != 1`, `descriptor/host.rs::view_elements` yields `None` (stride 0 -> `cbuffer_dword`).
    assert_eq!(
        extract_scalar_buffer_range(&View::Placed(false, [0; 14], placed_srv_desc), None, true),
        Some((placed_va + 128, 2048 * 64, false, false))
    );

    // Typed buffer SRV (DXGI_FORMAT_R32_FLOAT = 41, stride = 0, flags = 0) MUST fail closed.
    let mut typed_srv_desc = [0u32; 10];
    typed_srv_desc[0] = 41;
    typed_srv_desc[1] = 1;
    typed_srv_desc[6] = 256;
    assert_eq!(
        extract_scalar_buffer_range(&View::Shader(3, Some(typed_srv_desc)), Some((srv_va, 4096)), true),
        None
    );

    // UAVs (`View::Unordered`, `View::Placed(true, ..)`) and samplers MUST fail closed.
    let mut uav_desc = [0u32; 10];
    uav_desc[1] = 1;
    uav_desc[4] = 256;
    uav_desc[5] = 16;
    assert_eq!(
        extract_scalar_buffer_range(&View::Unordered(4, 0, Some(uav_desc)), Some((srv_va, 4096)), true),
        None
    );
    let mut placed_uav_desc = [0u32; 16];
    placed_uav_desc[1] = 1;
    placed_uav_desc[4] = 256;
    placed_uav_desc[5] = 16;
    placed_uav_desc[10] = placed_va as u32;
    placed_uav_desc[11] = (placed_va >> 32) as u32;
    assert_eq!(
        extract_scalar_buffer_range(&View::Placed(true, [0; 14], placed_uav_desc), None, true),
        None
    );
    assert_eq!(extract_scalar_buffer_range(&View::Sampler([0; 13]), None, true), None);

    // `is_plain_buffer_entry` accepts plain buffer entries and rejects typed/texture/null entries.
    assert!(is_plain_buffer_entry(0x8000_0000, 0, 262_144));
    assert!(!is_plain_buffer_entry(0, 0, 262_144));
    assert!(!is_plain_buffer_entry(0x8000_0000, 99, 262_144));
    assert!(!is_plain_buffer_entry(0x8000_0000, 0, 262_144 | TYPED_BUFFER_FLAG));

    // 3. End-to-end GTA VI `Table/slot=0` 256 KiB StructuredBuffer SRV + `ResourceHeap` bindless read:
    //    resolves exact slot AND emits ShadowReadback observation!
    let mut words = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
        s_mov_b32(2, 9),   // s2 = s9 (Table(0) SRV table)
        s_mov_b32(3, 128), // s3 = 0
    ];
    words.extend(smem(0x02, 4, 2, 0x7d, 0x40));  // s_load_dwordx4 s[4:7], s[2:3], 0x40 (SRV desc)
    words.extend(smem(0x08, 12, 4, 0x7d, 0x12000)); // s_buffer_load_dword s12, s[4:7], 0x12000 (>64 KiB!)
    words.push(sop2(0x1e, 10, 12, 128 + 5));     // s_lshl_b32 s10, s12, 5
    words.extend(smem(0x03, 16, 0, 10, 0));      // s_load_dwordx8 s[16:23], s[0:1], s10
    words.extend(image_load_2d(4));
    words.push(S_ENDPGM);
    let layout = vec![
        root_param(RootType::ResourceHeap, 0, 8),
        root_param(RootType::Table, 0, 9),
    ];
    let mut prog = make_ps_program(&words, layout);
    prog.used.push(victory_shader::native::UsedResource {
        kind: victory_shader::native::ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 64,
        dwords: 4,
        user_data: 9,
        slot: 0,
    });
    let refs = extract_exact_image_refs(&prog).expect("GTA VI SRV-indexed bindless read extracts");

    let srv_prov = ScalarBufferProvenance {
        va: srv_va + 1024,
        size: 256 << 10, // 256 KiB > MAX_CBV_BYTES (64 KiB)
        entry_len: 256 << 10,
        entry_gpu_va: 0x9000_0400,
        buffer_handle: 0xABCD,
        buffer_gpu_va: 0x9000_0000,
        buffer_offset: 0x400,
        buffer_len: 1 << 20,
        span_live: true,
        is_constant: false,
        has_nonzero_stride: true,
    };

    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut shadow_obs = Vec::new();
    let resolved = resolve_stage_refs_with_obs(
        &refs,
        None,
        |root, slot, _| (root == RootType::Table && slot == 0).then_some(0x200),
        |heap_idx| {
            assert_eq!(heap_idx, (0x200 + 0x40) >> 5);
            Some(srv_prov)
        },
        |_, _, _, _| None,
        |va| {
            assert_eq!(va, srv_prov.va + 0x12000);
            Some(77)
        },
        &mut reads,
        &mut writes,
        |slot, prov, cb_byte, word| shadow_obs.push((slot, prov.buffer_offset + u64::from(cb_byte), prov.va, cb_byte, word)),
    )
    .expect("plain read-only 256 KiB SRV resolves cleanly");
    assert_eq!(resolved, 1);
    assert_eq!(reads, vec![77]);
    assert!(writes.is_empty());
    assert_eq!(
        shadow_obs,
        vec![((0x200 + 0x40) >> 5, 0x400 + 0x12000, srv_prov.va, 0x12000, 77)],
        "ShadowReadback observation MUST capture exact GPU buffer offset + expected CPU word"
    );

    // Same 256 KiB buffer marked `is_constant = true` MUST fail closed (`CbvOob`, > 64 KiB CBV cap).
    let oversized_cbv = ScalarBufferProvenance { is_constant: true, ..srv_prov };
    assert_eq!(
        resolve_stage_refs(
            &refs,
            None,
            |root, slot, _| (root == RootType::Table && slot == 0).then_some(0x200),
            |_| Some(oversized_cbv),
            |_, _, _| None,
            |_| Some(77),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(UnresolvedWhy::CbvOob)
    );

    // GPU-tainted SRV MUST fail closed (`CbvGpuTainted`).
    let mut tracker = GpuWriteTracker::default();
    tracker.record_submission_range(srv_prov.va + 0x12000, Some(64));
    assert_eq!(
        resolve_stage_refs(
            &refs,
            None,
            |root, slot, _| (root == RootType::Table && slot == 0).then_some(0x200),
            |_| Some(srv_prov),
            |va, len, h| tracker.overlaps(va, len, h).then_some(UnresolvedWhy::CbvGpuTainted),
            |_| Some(77),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(UnresolvedWhy::CbvGpuTainted)
    );
}

#[test]
fn two_hop_cbv_soffset_extracts_resolves_and_observes_all_three_hops() {
    // 2-hop soffset chain (3 total s_buffer_load_dword reads):
    //   s20 = s_buffer_load_dword(buf, off=0x10, soff=0)         // hop 0 -> 0x20
    //   s21 = s_buffer_load_dword(buf, off=0x04, soff=s20)       // hop 1 (0x24) -> 0x40
    //   s12 = s_buffer_load_dword(buf, off=0x08, soff=s21)       // hop 2 (0x48) -> slot 83
    //   s14 = s_lshl_b32(s12, 5) -> image_load(ResourceHeap[s14])
    let mut words = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
        s_mov_b32(2, 9),   // s2 = s9 (Table(0))
        s_mov_b32(3, 128), // s3 = 0
    ];
    words.extend(smem(0x02, 4, 2, 0x7d, 0x80));  // s_load_dwordx4 s[4:7], s[2:3], 0x80
    words.extend(smem(0x08, 20, 4, 0x7d, 0x10)); // hop 0
    words.extend(smem(0x08, 21, 4, 20, 0x04));   // hop 1
    words.extend(smem(0x08, 12, 4, 21, 0x08));   // hop 2
    words.push(sop2(0x1e, 14, 12, 128 + 5));     // s_lshl_b32 s14, s12, 5
    words.extend(smem(0x03, 16, 0, 14, 0));      // s_load_dwordx8 s[16:23], s[0:1], s14
    words.extend(image_load_2d(4));
    words.push(S_ENDPGM);

    let layout = vec![
        root_param(RootType::ResourceHeap, 0, 8),
        root_param(RootType::Table, 0, 9),
    ];
    let prog = make_ps_program(&words, layout);
    let refs = extract_exact_image_refs(&prog).expect("2-hop soffset chain extracts cleanly");
    assert!(refs.has_cbv_refs);

    let base_va = 0x5000_0000u64;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let mut observed = Vec::new();
    let cbv_count = resolve_stage_refs_with_obs(
        &refs,
        None,
        |root, slot, _| (root == RootType::Table && slot == 0).then_some(0x100),
        |_| Some(valid_cbv_prov(base_va)),
        |_, _, _, _| None,
        |va| match va {
            0x5000_0010 => Some(0x20),
            0x5000_0024 => Some(0x40),
            0x5000_0048 => Some(83),
            other => panic!("unexpected read va {other:#x}"),
        },
        &mut reads,
        &mut writes,
        |slot, prov, cb_byte, word| observed.push((slot, prov.va, cb_byte, word)),
    )
    .expect("2-hop soffset chain resolves");
    assert_eq!(cbv_count, 1);
    assert_eq!(reads, vec![83]);
    assert!(writes.is_empty());
    let expected_slot = (0x100 + 0x80) >> 5;
    assert_eq!(
        observed,
        vec![
            (expected_slot, base_va, 0x10, 0x20),
            (expected_slot, base_va, 0x24, 0x40),
            (expected_slot, base_va, 0x48, 83),
        ],
        "ShadowReadback MUST observe all 3 hops in execution order"
    );

    // Tainting ANY hop (hop 0, hop 1, or hop 2) MUST fail closed with `CbvGpuTainted`.
    for taint_va in [0x5000_0010u64, 0x5000_0024u64, 0x5000_0048u64] {
        let mut tracker = GpuWriteTracker::default();
        tracker.record_submission_range(taint_va, Some(4));
        assert_eq!(
            resolve_stage_refs(
                &refs,
                None,
                |root, slot, _| (root == RootType::Table && slot == 0).then_some(0x100),
                |_| Some(valid_cbv_prov(base_va)),
                |va, len, h| tracker.overlaps(va, len, h).then_some(UnresolvedWhy::CbvGpuTainted),
                |va| match va {
                    0x5000_0010 => Some(0x20),
                    0x5000_0024 => Some(0x40),
                    0x5000_0048 => Some(83),
                    _ => None,
                },
                &mut Vec::new(),
                &mut Vec::new(),
            ),
            Err(UnresolvedWhy::CbvGpuTainted),
            "taint at hop VA {taint_va:#x} MUST fail closed"
        );
    }
}

#[test]
fn build_cross_check_mismatch_rate_limiting_follows_powers_of_two() {
    // Verify the exact `should_log` cadence used by `note_build_cross_check_mismatch`:
    // logs on 1st, 2nd, 4th, 8th, 16th mismatch and suppresses intermediate counts.
    let logged: Vec<u64> = (0..16u64)
        .filter(|&before| should_log(before, before + 1))
        .map(|before| before + 1)
        .collect();
    assert_eq!(logged, vec![1, 2, 4, 8, 16]);
}

#[test]
fn p0_1_untracked_live_texture_descriptor_fails_closed() {
    // Matches `victory_metal::ir::DescriptorEntry::texture(42, 0.0, 0)`:
    // `gpu_va = 0`, `texture_view_id = 42`, `metadata = 0`.
    #[cfg(windows)]
    let (gpu_va, texture_view_id, metadata) = {
        let e = victory_metal::ir::DescriptorEntry::texture(42, 0.0, 0);
        (e.gpu_va, e.texture_view_id, e.metadata)
    };
    #[cfg(not(windows))]
    let (gpu_va, texture_view_id, metadata) = (0u64, 42u64, 0u64);

    assert_eq!(gpu_va, 0);
    assert_eq!(metadata, 0);
    assert_eq!(texture_view_id, 42);

    let fp = slot_footprint_untracked(gpu_va, texture_view_id, metadata);
    assert!(
        fp.conservative_alias_all,
        "live untracked DescriptorEntry::texture(42, 0.0, 0) MUST fail closed (conservative_alias_all == true)"
    );

    let att = AttachmentFootprint {
        texture_handle: 0xD320,
        resource_key: 0x100,
        alias_address: Some(0x5000_0000),
        byte_range: Some((0x5000_0000, 0x5080_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_depth: true,
    };
    assert!(slot_aliases_attachment(&att, &fp));

    // Genuine DescriptorEntry::NULL (0, 0, 0) aliases nothing.
    let null_fp = slot_footprint_untracked(0, 0, 0);
    assert!(!null_fp.conservative_alias_all);
    assert!(!slot_aliases_attachment(&att, &null_fp));

    // Non-zero gpu_va or non-zero metadata also fail closed.
    assert!(slot_footprint_untracked(0x1000, 0, 0).conservative_alias_all);
    assert!(slot_footprint_untracked(0, 0, 1).conservative_alias_all);
}

#[test]
fn p0_2_placed_shader_and_uav_views_catch_color_and_non_depth_depth_aliases() {
    // 1. Placed color alias: RT0 (`res_A`, e.g. RGB9E5) vs `View::Shader(res_B, _)` /
    //    `View::Unordered(res_B, _, _)` (`res_A != res_B`, e.g. R32_UINT) sharing guest memory.
    let color_rt0 = AttachmentFootprint {
        texture_handle: 0xC100,
        resource_key: 0xAAA1,
        alias_address: Some(0x6000_0000),
        byte_range: Some((0x6000_0000, 0x6080_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_depth: false,
    };
    // Same alias_address, distinct ID3D12Resource* (`0xAAA2 != 0xAAA1`).
    let placed_color_same_addr = slot_footprint_from_resource(
        0xAAA2,
        ResourceFootprintInfo {
            alias_address: Some(0x6000_0000),
            byte_range: Some((0x6000_0000, 0x6080_0000)),
            texture_handle: 0xC200,
            may_alias_memory: true,
        },
        false,
        true,
    );
    assert!(!placed_color_same_addr.conservative_alias_all);
    assert!(
        slot_aliases_attachment(&color_rt0, &placed_color_same_addr),
        "placed color alias at same alias_address MUST alias RT0"
    );

    // Distinct alias_address (`0x6040_0000`) but overlapping placed heap byte_range.
    let placed_color_offset_uav = slot_footprint_from_resource(
        0xAAA3,
        ResourceFootprintInfo {
            alias_address: Some(0x6040_0000),
            byte_range: Some((0x6040_0000, 0x60A0_0000)),
            texture_handle: 0xC300,
            may_alias_memory: true,
        },
        true,
        true,
    );
    assert!(
        slot_aliases_attachment(&color_rt0, &placed_color_offset_uav),
        "placed UAV alias overlapping RT0 byte_range MUST alias RT0"
    );

    // 2. Non-depth-format placed depth alias: D32_FLOAT DSV (`res_A = 0xDDD1`) vs
    //    R32_UINT SRV (`res_B = 0xDDD2`, NOT in `depth_heaps`!) overlapping DSV memory.
    let depth_dsv = AttachmentFootprint {
        texture_handle: 0xD320,
        resource_key: 0xDDD1,
        alias_address: Some(0x7000_0000),
        byte_range: Some((0x7000_0000, 0x7080_0000)),
        subresource: SubresourceFootprint::single(0, 0, 0b01),
        alloc_first_mip: 0,
        is_depth: true,
    };
    let placed_r32u_depth_alias = slot_footprint_from_resource(
        0xDDD2,
        ResourceFootprintInfo {
            alias_address: Some(0x7000_0000),
            byte_range: Some((0x7000_0000, 0x7080_0000)),
            texture_handle: 0xD329,
            may_alias_memory: true,
        },
        false,
        true,
    );
    assert!(
        slot_aliases_attachment(&depth_dsv, &placed_r32u_depth_alias),
        "non-depth-format R32_UINT placed alias of D32_FLOAT DSV MUST alias depth attachment"
    );

    // Non-zero-offset placed R32_UINT alias overlapping the second half of D32_FLOAT DSV.
    let placed_r32u_offset_alias = slot_footprint_from_resource(
        0xDDD3,
        ResourceFootprintInfo {
            alias_address: Some(0x7040_0000),
            byte_range: Some((0x7040_0000, 0x7090_0000)),
            texture_handle: 0,
            may_alias_memory: true,
        },
        false,
        true,
    );
    assert!(
        slot_aliases_attachment(&depth_dsv, &placed_r32u_offset_alias),
        "offset-overlapping non-depth-format placed alias MUST alias depth attachment"
    );

    // 3. Placed/address-backed resource whose byte span cannot be determined MUST fail closed.
    let placed_unknown_span = slot_footprint_from_resource(
        0xEEE1,
        ResourceFootprintInfo {
            alias_address: Some(0x9000_0000),
            byte_range: None,
            texture_handle: 0,
            may_alias_memory: true,
        },
        false,
        true,
    );
    assert!(placed_unknown_span.conservative_alias_all);
    assert!(slot_aliases_attachment(&color_rt0, &placed_unknown_span));
    assert!(slot_aliases_attachment(&depth_dsv, &placed_unknown_span));

    // 4. Dedicated committed disjoint texture MUST remain disjoint.
    let disjoint_committed = slot_footprint_from_resource(
        0xFFF1,
        ResourceFootprintInfo {
            alias_address: Some(0x8000_0000),
            byte_range: Some((0x8000_0000, 0x8040_0000)),
            texture_handle: 0xF100,
            may_alias_memory: false,
        },
        false,
        true,
    );
    assert!(!disjoint_committed.conservative_alias_all);
    assert!(!slot_aliases_attachment(&color_rt0, &disjoint_committed));
    assert!(!slot_aliases_attachment(&depth_dsv, &disjoint_committed));
}

#[test]
fn p0_3_dual_va_title_range_alias_write_then_read_fails_closed() {
    // Physical section P mapped at TWO distinct guest VAs (`va_1` and `va_2`):
    // GPU or deferred CPU write via `va_1` MUST taint CBV/SRV reads via `va_2`!
    const PAGE: u64 = 0x10000;
    let section_base = 0x0000_7F00_0000_0000u64;
    let va_1 = 0x0000_0002_0000_0000u64;
    let va_2 = 0x0000_0003_0000_0000u64;
    let va_other = 0x0000_0004_0000_0000u64;
    let section_other = 0x0000_7F00_1000_0000u64;

    // Simulates `title_memory::Registry::alias_spans` for dual-VA physical mapping:
    // both `va_1` and `va_2` map `[section_base, section_base + 2*PAGE)`; `va_other` maps `section_other`.
    let resolve_aliases = |va: u64, len: u64| -> Option<Vec<(u64, u64)>> {
        let end = va.checked_add(len)?;
        let views = [
            (va_1, va_1 + 2 * PAGE, section_base),
            (va_2, va_2 + 2 * PAGE, section_base),
            (va_other, va_other + PAGE, section_other),
        ];
        let mut out = Vec::new();
        for (start, v_end, alias) in views {
            let lo = va.max(start);
            let hi = end.min(v_end);
            if hi > lo {
                out.push((alias + (lo - start), hi - lo));
            }
        }
        Some(out)
    };

    // 1. Per-submission GPU write (CopyBuffer / WriteBuffer) to `va_1 + 0x10` MUST taint `va_2 + 0x10`.
    let mut tracker = GpuWriteTracker::default();
    let w1_aliases = resolve_aliases(va_1 + 0x10, 64);
    tracker.record_submission_range_with_aliases(va_1 + 0x10, Some(64), w1_aliases.as_deref());

    let r2_aliases = resolve_aliases(va_2 + 0x10, 4);
    assert!(
        tracker.overlaps_with_aliases(va_2 + 0x10, 4, 0x1111, r2_aliases.as_deref()),
        "write via va_1 MUST taint read via dual-VA alias va_2"
    );
    // Disjoint physical section (`va_other`) MUST NOT be tainted.
    let r_other_aliases = resolve_aliases(va_other + 0x10, 4);
    assert!(
        !tracker.overlaps_with_aliases(va_other + 0x10, 4, 0x2222, r_other_aliases.as_deref()),
        "unrelated physical section MUST stay clean"
    );

    // End-to-end: `resolve_stage_refs` reading CBV mapped at `va_2` MUST fail closed (`CbvGpuTainted`).
    let stage_refs = ExactImageRefs {
        refs: vec![ImageSlotRef::CbvIndexed {
            dst_root: RootType::ResourceHeap,
            dst_slot: 0,
            dst_byte_offset: 0,
            cbv_root: RootType::Table,
            cbv_slot: 0,
            cbv_byte_offset: 0,
            cbv_lowering: ScalarLoadLowering::Cbuffer,
            cb_offset: 0x10,
            cb_lane: 0,
            cb_load_dwords: 1,
            cb_soffset: CbvSoffset::Const(0),
            expr: ScalarExpr {
                len: 1,
                ops: [ScalarOp::Shl(5), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0), ScalarOp::Shl(0)],
            },
            is_write: false,
        }],
        has_cbv_refs: true,
        has_writes: false,
    };
    let cbv_va2 = valid_cbv_prov(va_2);
    assert_eq!(
        resolve_stage_refs(
            &stage_refs,
            None,
            |root, slot, _| (root == RootType::Table && slot == 0).then_some(0),
            |_| Some(cbv_va2),
            |va, len, h| {
                let aliases = resolve_aliases(va, len);
                tracker
                    .overlaps_with_aliases(va, len, h, aliases.as_deref())
                    .then_some(UnresolvedWhy::CbvGpuTainted)
            },
            |_| Some(99),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(UnresolvedWhy::CbvGpuTainted),
        "dual-VA TitleRange::Alias write via va_1 then CBV read via va_2 MUST fail closed"
    );

    // Per-submission taint retires after flight completion; persistent UAV/deferred-CPU taint never retires.
    tracker.seal_submission(7);
    tracker.complete_flight(7);
    assert!(!tracker.overlaps_with_aliases(va_2 + 0x10, 4, 0x1111, r2_aliases.as_deref()));

    let uav_aliases = resolve_aliases(va_1 + PAGE + 0x20, 32);
    tracker.record_range_with_aliases(va_1 + PAGE + 0x20, Some(32), uav_aliases.as_deref());
    tracker.complete_flight(999);
    let r2_page1 = resolve_aliases(va_2 + PAGE + 0x20, 4);
    assert!(
        tracker.overlaps_with_aliases(va_2 + PAGE + 0x20, 4, 0x1111, r2_page1.as_deref()),
        "persistent dual-VA UAV/deferred-CPU taint MUST survive flight completion"
    );

    // Overflow / span-cap failure (`aliases == None`) MUST fail closed.
    assert!(tracker.overlaps_with_aliases(va_other + 0x10, 4, 0x2222, None));
}

#[test]
fn p1_1_cbuffer_lowering_enforces_row_end_and_64k_cap_even_for_srv_views() {
    use crate::descriptor::View;

    let base_va = 0x6_0000_0000u64;
    // 40-byte buffer reading `cb_byte = 32` (`cb_load_end = 36 <= 40`, but `row_end = 48 > 40`!).
    // Under `cbufferLoadLegacy` (`FAST_BOUNDS=1` / `CONST_WINDOW_BOUNDED=1`), row 2 (`32..48`)
    // is partial (< 16B remaining) and returns 0 on GPU instead of guest RAM!

    // Case (a): `RootType::ResourceHeap` + `View::Shader(_, None)` -> `stride == 0` -> `cbuffer_dword`!
    let view_no_desc = View::Shader(10, None);
    let (va, bytes, is_constant, has_nonzero_stride) =
        extract_scalar_buffer_range(&view_no_desc, Some((base_va, 40)), true)
            .expect("View::Shader(_, None) extracts range");
    assert_eq!((va, bytes, is_constant, has_nonzero_stride), (base_va, 40, false, false));

    let prov_no_desc = ScalarBufferProvenance {
        va,
        size: bytes,
        entry_len: bytes,
        entry_gpu_va: 0xA000_0000,
        buffer_handle: 0x5555,
        buffer_gpu_va: 0xA000_0000,
        buffer_offset: 0,
        buffer_len: 4096,
        span_live: true,
        is_constant,
        has_nonzero_stride,
    };

    // Build real shader: `ResourceHeap` static slot 4 -> `s_buffer_load_dword` at `cb_byte = 32`.
    let mut rh_words = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
    ];
    rh_words.extend(smem(0x02, 4, 0, 0x7d, 0x80)); // s_load_dwordx4 s[4:7], s[0:1], 0x80 (slot 4)
    rh_words.extend(smem(0x08, 12, 4, 0x7d, 32));  // s_buffer_load_dword s12, s[4:7], 32
    rh_words.push(sop2(0x1e, 10, 12, 128 + 5));    // s_lshl_b32 s10, s12, 5
    rh_words.extend(smem(0x03, 16, 0, 10, 0));     // s_load_dwordx8 s[16:23], s[0:1], s10
    rh_words.extend(image_load_2d(4));
    rh_words.push(S_ENDPGM);
    let rh_prog = make_ps_program(&rh_words, vec![root_param(RootType::ResourceHeap, 0, 8)]);
    let rh_refs = extract_exact_image_refs(&rh_prog).expect("ResourceHeap scalar load extracts");
    match &rh_refs.refs[0] {
        ImageSlotRef::CbvIndexed { cbv_lowering, .. } => {
            assert_eq!(*cbv_lowering, ScalarLoadLowering::ResourceHeap);
        }
        other => panic!("expected CbvIndexed, got {other:?}"),
    }
    assert_eq!(
        resolve_stage_refs(
            &rh_refs,
            None,
            |_, _, _| None,
            |_| Some(prov_no_desc),
            |_, _, _| None,
            |_| Some(55),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(UnresolvedWhy::CbvOob),
        "40B View::Shader(_, None) under ResourceHeap reading cb_byte=32 MUST fail closed (row_end=48 > 40)"
    );

    // Case (a2): `View::Placed(false, res_desc, desc)` with `res_desc[0] != 1 && desc[1] == 1` -> `stride == 0`.
    let mut placed_desc = [0u32; 16];
    placed_desc[1] = 1; // DIMENSION_BUFFER
    placed_desc[6] = 10; // 10 dwords = 40 bytes
    placed_desc[8] = 1; // FLAG_RAW
    placed_desc[10] = base_va as u32;
    placed_desc[11] = (base_va >> 32) as u32;
    let (_, p_bytes, p_const, p_stride) =
        extract_scalar_buffer_range(&View::Placed(false, [0; 14], placed_desc), None, true)
            .expect("placed buffer with non-buffer res_desc extracts range");
    assert_eq!((p_bytes, p_const, p_stride), (40, false, false));
    assert_eq!(
        resolve_stage_refs(
            &rh_refs,
            None,
            |_, _, _| None,
            |_| Some(ScalarBufferProvenance { is_constant: p_const, has_nonzero_stride: p_stride, ..prov_no_desc }),
            |_, _, _| None,
            |_| Some(55),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(UnresolvedWhy::CbvOob),
        "40B View::Placed(false, non_buf_res_desc, buf_desc) under ResourceHeap MUST fail closed"
    );

    // Case (b): `RootType::Table` where `used_kind` is `ResourceType::Cbv` (or `None`), even when
    // the runtime descriptor is a raw SRV with `has_nonzero_stride == true`!
    let mut raw_srv_desc = [0u32; 10];
    raw_srv_desc[1] = 1;
    raw_srv_desc[6] = 10; // 40 bytes
    raw_srv_desc[8] = 1; // FLAG_RAW
    let (_, s_bytes, s_const, s_stride) =
        extract_scalar_buffer_range(&View::Shader(11, Some(raw_srv_desc)), Some((base_va, 40)), true)
            .expect("raw SRV extracts range");
    assert_eq!((s_bytes, s_const, s_stride), (40, false, true));
    let prov_raw_srv = ScalarBufferProvenance {
        is_constant: s_const,
        has_nonzero_stride: s_stride,
        ..prov_no_desc
    };

    let mut tbl_words = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
        s_mov_b32(2, 9),   // s2 = s9 (Table(0))
        s_mov_b32(3, 128), // s3 = 0
    ];
    tbl_words.extend(smem(0x02, 4, 2, 0x7d, 0x40)); // s_load_dwordx4 s[4:7], s[2:3], 0x40
    tbl_words.extend(smem(0x08, 12, 4, 0x7d, 32));  // s_buffer_load_dword s12, s[4:7], 32
    tbl_words.push(sop2(0x1e, 10, 12, 128 + 5));    // s_lshl_b32 s10, s12, 5
    tbl_words.extend(smem(0x03, 16, 0, 10, 0));     // s_load_dwordx8 s[16:23], s[0:1], s10
    tbl_words.extend(image_load_2d(4));
    tbl_words.push(S_ENDPGM);
    let tbl_layout = vec![
        root_param(RootType::ResourceHeap, 0, 8),
        root_param(RootType::Table, 0, 9),
    ];

    // Table with `used_kind == Cbv` -> `ScalarLoadLowering::Cbuffer` -> MUST fail closed on 40B buffer!
    let mut tbl_cbv_prog = make_ps_program(&tbl_words, tbl_layout.clone());
    tbl_cbv_prog.used.push(victory_shader::native::UsedResource {
        kind: victory_shader::native::ResourceType::Cbv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 9,
        slot: 0,
    });
    let tbl_cbv_refs = extract_exact_image_refs(&tbl_cbv_prog).expect("Table(Cbv) extracts");
    match &tbl_cbv_refs.refs[0] {
        ImageSlotRef::CbvIndexed { cbv_lowering, .. } => {
            assert_eq!(*cbv_lowering, ScalarLoadLowering::Cbuffer);
        }
        other => panic!("expected CbvIndexed, got {other:?}"),
    }
    assert_eq!(
        resolve_stage_refs(
            &tbl_cbv_refs,
            None,
            |root, slot, _| (root == RootType::Table && slot == 0).then_some(0x200),
            |_| Some(prov_raw_srv),
            |_, _, _| None,
            |_| Some(55),
            &mut Vec::new(),
            &mut Vec::new(),
        ),
        Err(UnresolvedWhy::CbvOob),
        "40B raw SRV bound into RootType::Table(Cbv) reading cb_byte=32 MUST fail closed"
    );

    // Positive controls: proven `rawBufferLoad` (`Table(Srv)` AND `ResourceHeap` with nonzero stride) SUCCEED!
    let mut tbl_srv_prog = make_ps_program(&tbl_words, tbl_layout);
    tbl_srv_prog.used.push(victory_shader::native::UsedResource {
        kind: victory_shader::native::ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 9,
        slot: 0,
    });
    let tbl_srv_refs = extract_exact_image_refs(&tbl_srv_prog).expect("Table(Srv) extracts");
    let mut reads = Vec::new();
    resolve_stage_refs(
        &tbl_srv_refs,
        None,
        |root, slot, _| (root == RootType::Table && slot == 0).then_some(0x200),
        |_| Some(prov_raw_srv),
        |_, _, _| None,
        |_| Some(55),
        &mut reads,
        &mut Vec::new(),
    )
    .expect("proven Table(Srv) rawBufferLoad resolves 40B buffer at cb_byte=32");
    assert_eq!(reads, vec![55]);

    reads.clear();
    resolve_stage_refs(
        &rh_refs,
        None,
        |_, _, _| None,
        |_| Some(prov_raw_srv),
        |_, _, _| None,
        |_| Some(66),
        &mut reads,
        &mut Vec::new(),
    )
    .expect("proven ResourceHeap rawBufferLoad (nonzero stride) resolves 40B buffer at cb_byte=32");
    assert_eq!(reads, vec![66]);
}

#[test]
fn p1_2_repeated_draw_arc_poisons_all_occurrences_and_suppression_never_leaks() {
    use std::sync::Arc;

    // Simulate `ExecuteCommandLists([CL1, CL1])`: the exact same `Arc` draw command appears
    // at `op_idx = 1` AND `op_idx = 5`, plus a unique draw at `op_idx = 2`.
    let repeated_draw = Arc::new(101u32);
    let unique_draw = Arc::new(202u32);
    let repeated_ptr = Arc::as_ptr(&repeated_draw) as usize;
    let unique_ptr = Arc::as_ptr(&unique_draw) as usize;

    let op_ptrs = [
        None,               // op 0: barrier
        Some(repeated_ptr), // op 1: CL1 draw occurrence #1 (suppose it resolved Ok)
        Some(unique_ptr),   // op 2: unique draw
        None,               // op 3: barrier
        None,               // op 4: copy
        Some(repeated_ptr), // op 5: CL1 draw occurrence #2 (suppose it failed Err or mismatched)
    ];
    let mut table: ExactDrawTable<Vec<u32>> = ExactDrawTable::new(op_ptrs.len(), op_ptrs.into_iter());

    // Repeated draw pointer is immediately poisoned across ALL occurrences.
    assert!(table.is_poisoned_ptr(repeated_ptr));
    assert!(!table.is_poisoned_ptr(unique_ptr));
    assert!(
        !table.insert(1, repeated_ptr, vec![7, 8]),
        "inserting occurrence #1 of a repeated Arc draw MUST fail closed"
    );
    assert!(table.entry_at(1).is_none());
    assert!(table.entry_at(5).is_none());
    assert!(table.entry_for_ptr(repeated_ptr).is_none());
    assert!(table.op_index_for_ptr(repeated_ptr).is_none());

    // Unique draw resolves cleanly, then `suppress(2)` clears BOTH index and pointer lookups.
    assert!(table.insert(2, unique_ptr, vec![9]));
    assert_eq!(table.entry_at(2), Some(&vec![9]));
    assert_eq!(table.entry_for_ptr(unique_ptr), Some(&vec![9]));
    assert_eq!(table.op_index_for_ptr(unique_ptr), Some(2));
    table.suppress(2);
    assert!(table.entry_at(2).is_none());
    assert!(table.entry_for_ptr(unique_ptr).is_none());
    assert!(table.op_index_for_ptr(unique_ptr).is_none());

    // Even if two occurrences were inserted dynamically without upfront duplicate seeding,
    // inserting the second occurrence poisons BOTH occurrences cleanly.
    let mut dyn_table: ExactDrawTable<Vec<u32>> = ExactDrawTable::new(6, std::iter::repeat_n(None, 6));
    assert!(dyn_table.insert(1, repeated_ptr, vec![7]));
    assert_eq!(dyn_table.entry_at(1), Some(&vec![7]));
    assert!(!dyn_table.insert(5, repeated_ptr, vec![8]));
    assert!(dyn_table.entry_at(1).is_none());
    assert!(dyn_table.entry_at(5).is_none());
    assert!(dyn_table.entry_for_ptr(repeated_ptr).is_none());
}

#[test]
fn p0_1_gpu_va_ranges_catch_unmap_remap_race_without_tainting_shared_pool() {
    use super::super::metal_depth_uav_scope::GpuWriteTracker;

    // Shared Metal pool buffer backing two disjoint physical sections S and U.
    const POOL_HANDLE: u64 = 0xDEAD_BEEF;
    const POOL_GPU_BASE: u64 = 0x9000_0000;
    const SECTION_S_OFF: u64 = 0x1000;
    const SECTION_U_OFF: u64 = 0x8000;
    let va_1 = 0x2_0000_0000u64; // mapped to S at record time, UNMAPPED before submit_ops!
    let va_2 = 0x3_0000_0000u64; // mapped to S at submit time (draw CBV reads here)
    let va_u = 0x4_0000_0000u64; // mapped to unrelated section U in the SAME pool buffer!

    // Phase 1 sees CopyBuffer/WriteBuffer targeting `va_1 + 0x10` (64B) with recorded
    // `dst: Buffer = POOL_HANDLE, dst_offset = SECTION_S_OFF + 0x10`.
    // Because `va_1` was already unmapped before `submit_ops`, `title_memory_alias_spans(va_1)`
    // returns empty `Some(&[])`, so `alias_ranges` CANNOT see section S!
    // Exact `gpu_va_ranges` records `[POOL_GPU_BASE + SECTION_S_OFF + 0x10, +64)` without
    // tainting `POOL_HANDLE`.
    let mut tracker = GpuWriteTracker::default();
    tracker.record_submission_range_with_aliases(va_1 + 0x10, Some(64), Some(&[]));
    tracker.record_submission_gpu_va_range(POOL_GPU_BASE + SECTION_S_OFF + 0x10, 64);

    let stage_refs = ExactImageRefs {
        refs: vec![ImageSlotRef::CbvIndexed {
            dst_root: RootType::ResourceHeap,
            dst_slot: 0,
            dst_byte_offset: 0,
            cbv_root: RootType::Table,
            cbv_slot: 0,
            cbv_byte_offset: 0,
            cbv_lowering: ScalarLoadLowering::Cbuffer,
            cb_offset: 0x10,
            cb_lane: 0,
            cb_load_dwords: 1,
            cb_soffset: CbvSoffset::Const(0),
            expr: ScalarExpr {
                len: 1,
                ops: [
                    ScalarOp::Shl(5),
                    ScalarOp::Shl(0),
                    ScalarOp::Shl(0),
                    ScalarOp::Shl(0),
                    ScalarOp::Shl(0),
                    ScalarOp::Shl(0),
                ],
            },
            is_write: false,
        }],
        has_cbv_refs: true,
        has_writes: false,
    };

    // Draw reads CBV mapped at `va_2 -> S` (`entry_gpu_va = POOL_GPU_BASE + SECTION_S_OFF`).
    let prov_va2 = ScalarBufferProvenance {
        va: va_2,
        size: 0x1000,
        entry_len: 0x1000,
        entry_gpu_va: POOL_GPU_BASE + SECTION_S_OFF,
        buffer_handle: POOL_HANDLE,
        buffer_gpu_va: POOL_GPU_BASE,
        buffer_offset: SECTION_S_OFF,
        buffer_len: 0x20000,
        span_live: true,
        is_constant: true,
        has_nonzero_stride: false,
    };
    assert_eq!(
        resolve_stage_refs_with_obs(
            &stage_refs,
            None,
            |root, slot, _| (root == RootType::Table && slot == 0).then_some(0),
            |_| Some(prov_va2),
            |va, len, h, gpu_va| {
                tracker
                    .overlaps_full(va, len, h, gpu_va, Some(&[]), false)
                    .then_some(UnresolvedWhy::CbvGpuTainted)
            },
            |_| Some(42),
            &mut Vec::new(),
            &mut Vec::new(),
            |_, _, _, _| {},
        ),
        Err(UnresolvedWhy::CbvGpuTainted),
        "gpu_va_ranges MUST catch CopyBuffer/WriteBuffer unmap/remap race on va_2 -> S"
    );

    // Unrelated CBV at `va_u -> U` sharing the SAME `POOL_HANDLE` MUST stay clean!
    let prov_u = ScalarBufferProvenance {
        va: va_u,
        entry_gpu_va: POOL_GPU_BASE + SECTION_U_OFF,
        buffer_offset: SECTION_U_OFF,
        ..prov_va2
    };
    let mut reads = Vec::new();
    resolve_stage_refs_with_obs(
        &stage_refs,
        None,
        |root, slot, _| (root == RootType::Table && slot == 0).then_some(0),
        |_| Some(prov_u),
        |va, len, h, gpu_va| {
            tracker
                .overlaps_full(va, len, h, gpu_va, Some(&[]), false)
                .then_some(UnresolvedWhy::CbvGpuTainted)
        },
        |_| Some(77),
        &mut reads,
        &mut Vec::new(),
        |_, _, _, _| {},
    )
    .expect("unrelated CBV in same shared pool buffer MUST NOT be poisoned");
    assert_eq!(reads, vec![77]);

    // Per-submission gpu_va_ranges retire cleanly on flight completion, while persistent
    // UAV gpu_va_ranges survive flight completion.
    tracker.seal_submission(10);
    tracker.complete_flight(10);
    assert!(
        !tracker.overlaps_with_gpu_va(va_2 + 0x10, 4, POOL_HANDLE, POOL_GPU_BASE + SECTION_S_OFF + 0x10),
        "per-submission gpu_va_range MUST retire after flight completion"
    );
    tracker.record_gpu_va_range(POOL_GPU_BASE + SECTION_S_OFF + 0x10, 64);
    tracker.complete_flight(999);
    assert!(
        tracker.overlaps_with_gpu_va(va_2 + 0x10, 4, POOL_HANDLE, POOL_GPU_BASE + SECTION_S_OFF + 0x10),
        "persistent UAV gpu_va_range MUST survive flight completion"
    );
}

#[test]
fn p0_2_cbv_wt_slot_taints_uav_views_including_after_alias_remap() {
    use super::super::metal_cbv_wt as cbv_wt;
    use super::super::metal_depth_uav_scope::GpuWriteTracker;
    use super::super::metal_views::{Request, buffer_request};
    use crate::descriptor::View;

    let va_uav = 0x5_0000_0000u64;
    let va_cbv = 0x6_0000_0000u64;
    let section_new = 1u64 << 41;
    let gpu_new = 0xA000_0000u64;

    // Raw buffer UAV (`View::Unordered`) accepted by `cbv_wt::Offer::Table`.
    let mut raw_uav_desc = [0u32; 10];
    raw_uav_desc[0] = 0; // DXGI_FORMAT_UNKNOWN (raw/structured)
    raw_uav_desc[1] = 1; // D3D12_UAV_DIMENSION_BUFFER
    raw_uav_desc[4] = 64; // NumElements (64 dwords = 256 bytes)
    raw_uav_desc[5] = 0; // StructureByteStride = 0
    raw_uav_desc[8] = 1; // D3D12_BUFFER_UAV_FLAG_RAW
    let uav_view = View::Unordered(0x1234, 0, Some(raw_uav_desc));
    assert!(
        cbv_wt::takes_view(cbv_wt::Offer::Table, &uav_view, Some((va_uav, 256))),
        "Offer::Table MUST take View::Unordered buffer views"
    );
    assert!(cbv_wt::is_uav_view(&uav_view));
    assert!(cbv_wt::is_uav_view(&View::Placed(true, [0; 14], [0; 16])));
    assert!(!cbv_wt::is_uav_view(&View::Placed(false, [0; 14], [0; 16])));

    // Non-UAV views (`View::Constant` and `View::Shader`) MUST NOT trigger UAV taint.
    let cbv_view = View::Constant(va_cbv, 256);
    let mut raw_srv_desc = [0u32; 10];
    raw_srv_desc[0] = 0;
    raw_srv_desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
    raw_srv_desc[5] = 64;
    raw_srv_desc[7] = 1; // RAW
    let srv_view = View::Shader(0x5678, Some(raw_srv_desc));
    assert!(!cbv_wt::is_uav_view(&cbv_view));
    assert!(!cbv_wt::is_uav_view(&srv_view));

    // Simulate `cbv_wt_slot` resolving `uav_view` AFTER an alias remap where `va_uav`
    // was remapped to `section_new` (also mapped at `va_cbv`, backed by `gpu_new`).
    let mut tracker = GpuWriteTracker::default();
    let (req, _) = buffer_request(&uav_view, Some((va_uav, 256)), false);
    let Ok(Request::Range { va, bytes }) = req else {
        panic!("expected raw UAV buffer range, got {req:?}");
    };
    assert_eq!((va, bytes), (va_uav, 256));
    if cbv_wt::is_uav_view(&uav_view) {
        tracker.record_range_with_aliases(va, Some(bytes), Some(&[(section_new, bytes)]));
        tracker.record_gpu_va_range(gpu_new, bytes);
    }

    // Persistent taint survives flight completion and catches dual-VA CBV read at `va_cbv`
    // via BOTH physical alias span AND exact GPU VA!
    tracker.complete_flight(999);
    assert!(
        tracker.overlaps_full(va_cbv + 0x10, 4, 0, 0, Some(&[(section_new + 0x10, 4)]), true),
        "cbv_wt_slot UAV taint MUST catch dual-VA alias after remap"
    );
    assert!(
        tracker.overlaps_full(va_cbv + 0x10, 4, 0, gpu_new + 0x10, Some(&[]), false),
        "cbv_wt_slot UAV taint MUST catch exact Metal GPU VA overlap"
    );
}

#[test]
fn p1_5_lane_phi_with_none_and_loaded_fails_closed_without_bypassing_cbv_bounds() {
    use victory_shader::resource::Source;

    // Real GFX10 program loading a ResourceHeap descriptor into s[4:7], then doing
    // `s_buffer_load_dword s12, s[4:7], 32` (at byte 32 -> 16B row_end = 48).
    let mut words = vec![
        s_mov_b32(0, 8),   // s0 = s8 (ResourceHeap)
        s_mov_b32(1, 128), // s1 = 0
    ];
    words.extend(smem(0x02, 4, 0, 0x7d, 0));  // s_load_dwordx4 s[4:7], s[0:1], 0
    words.extend(smem(0x08, 12, 4, 0x7d, 32)); // s_buffer_load_dword s12, s[4:7], 32
    words.push(S_ENDPGM);

    let layout = vec![root_param(RootType::ResourceHeap, 0, 8)];
    let prog = make_ps_program(&words, layout);
    let prog_ir = ir::build(&prog.code, prog.wave64, prog.vgprs).expect("build synthetic IR");
    let lanes = structure::structure(&prog_ir).expect("structure synthetic IR");
    let base_resources =
        resource::track(&prog_ir, &prog.layout, prog.stage, Some(&lanes)).expect("track resources");

    // Locate the `s_buffer_load_dword` instruction and its output SSA value (`s12`).
    let (bi, ii, buf_load_val) = prog_ir
        .blocks
        .iter()
        .enumerate()
        .find_map(|(bi, b)| {
            b.insts.iter().enumerate().find_map(|(ii, inst)| {
                (inst.name() == "s_buffer_load_dword")
                    .then(|| inst.writes.first().map(|&(_, v)| (bi, ii, v)))
                    .flatten()
            })
        })
        .expect("find s_buffer_load_dword");
    let desc_idx = base_resources
        .descriptors
        .iter()
        .position(|d| d.site == (bi, ii))
        .expect("find descriptor for s_buffer_load_dword");
    let orig_loaded = base_resources.descriptors[desc_idx].source.clone();
    let Source::Loaded { load, first } = orig_loaded else {
        panic!("expected direct Source::Loaded, got {orig_loaded:?}");
    };

    // 1. Direct Source::Loaded on ResourceHeap yields ScalarLoadLowering::ResourceHeap.
    assert!(matches!(
        trace_dynamic_origin(&prog_ir, &prog.layout, &prog.used, &base_resources, buf_load_val, 2),
        Ok(DynamicOrigin::Cbv {
            cbv_lowering: ScalarLoadLowering::ResourceHeap,
            ..
        })
    ));

    // 2. Non-direct descriptor sources (especially `Source::LanePhi { args: [None, Some(Loaded)] }`,
    //    whose `.leaves()` previously returned `[Loaded]` with len 1!) MUST fail closed
    //    so they NEVER bypass 16B `row_end` or `MAX_CBV_BYTES`!
    for wrapped_source in [
        Source::LanePhi {
            block: 0,
            args: vec![None, Some(Source::Loaded { load, first })],
        },
        Source::Phi {
            block: 0,
            args: vec![Source::Loaded { load, first }],
        },
        Source::Select {
            scc: buf_load_val,
            args: vec![Source::Loaded { load, first }],
        },
        Source::Lanes {
            mask: buf_load_val,
            args: vec![Source::Loaded { load, first }],
        },
    ] {
        let mut resources = base_resources.clone();
        resources.descriptors[desc_idx].source = wrapped_source.clone();
        assert!(
            matches!(
                trace_dynamic_origin(&prog_ir, &prog.layout, &prog.used, &resources, buf_load_val, 2),
                Err(UnresolvedWhy::NonCbvDynamic)
            ),
            "non-direct descriptor source {wrapped_source:?} MUST fail closed"
        );
    }

    // 3. Direct Source::Fetched on ResourceHeap stays `ScalarLoadLowering::Cbuffer` (never raw load!).
    let mut fetched_resources = base_resources.clone();
    fetched_resources.descriptors[desc_idx].source = Source::Fetched { load, first };
    assert!(matches!(
        trace_dynamic_origin(&prog_ir, &prog.layout, &prog.used, &fetched_resources, buf_load_val, 2),
        Ok(DynamicOrigin::Cbv {
            cbv_lowering: ScalarLoadLowering::Cbuffer,
            ..
        })
    ));
}
