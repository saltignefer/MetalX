//! The program as a whole: building the emitter, the block walk, inputs and exports.

use super::*;

impl<'a> Lower<'a> {
    /// A lowering of `x` that asks `lanes` (made over `x.st`) for its lane facts.
    pub(super) fn with_lanes(
        x: &'a Parts<'a>,
        bad: &'a FxHashMap<Value, Why>,
        mode: LowerMode,
        lanes: Lanes<'a>,
    ) -> Self {
        let scheduled = matches!(mode, LowerMode::Scheduled);
        let packed = matches!(mode, LowerMode::Packed(_));
        let p = x.p;
        let mut phi_at = FxHashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let pops = matches!(&x.native.io, StageIo::Ps { db_shader_control, .. }
            if db_shader_control & (1 << 19) != 0)
            || s.pixel && insts().any(|inst| {
                let src = match &inst.fields {
                    Fields::Sop { src, .. } => src,
                    Fields::Valu(valu) => &valu.src,
                    _ => return false,
                };
                src.contains(&Operand::Const(239))
            });
        if let StageIo::Ps { db_shader_control, .. } = &x.native.io
            && !super::super::pixel_mask()
            && super::super::early_depth_of(*db_shader_control, &s.outputs, super::super::early_depth())
                == super::super::EarlyDepth::Given
        {
            s.flags |= flags::EARLY_DEPTH_STENCIL;
        }
        s.guest_wave64 = x.native.wave64;
        let writes_uavs = insts().any(|i| {
            (matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                || (scheduled || packed) && matches!(i.fields, Fields::Flat { .. }))
                && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)> = None;
        let mut loop_atomics = FxHashSet::default();
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange = None;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        let mut ticket = None;
        let mut first_alone = FxHashSet::default();
        if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = cs.lds_bytes() / 4;
            let group = cs.threads.iter().product::<u32>();
            let vector_first_lane = |i: &Inst| {
                i.name() == "v_readfirstlane_b32"
                    && matches!(&i.fields, Fields::Valu(v) if matches!(v.src.first(), Some(Operand::Vector { .. })))
            };
            // Paired lanes keep the console wave whole: nothing is split.
            let paired = PAIRED.get();
            let split_first_lane = x.native.wave64 && group > 32 && insts().any(vector_first_lane);
            if split_first_lane && host_max_wave() == 32 && !paired {
                first_alone = first_lane::read_alone(x);
                first_alone.extend(first_lane::index_waterfalls(x));
            }
            let crosses_first_lane = split_first_lane && insts().any(|i| {
                vector_first_lane(i)
                    && i.writes.first().is_some_and(|&(_, result)| {
                        !first_alone.contains(&result) && !x.res.waterfall.reads.contains(&result)
                    })
            });
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            let pieces = from_pieces(x.native);
            console_lanes = insts().any(|i| {
                let n = i.name();
                n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_mbcnt")
                    || matches!(
                        n,
                        "v_readlane_b32" | "v_writelane_b32" | "v_permlane16_b32" | "v_permlanex16_b32"
                    )
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
                    // (only for a program made from pieces: the console
                    // compiler's programs are decided as they were before)
                    || pieces && selects_by_number(x.st, i)
            }) || lanes.constant_masks()
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty()
                || !x.st.wave_scc.is_empty()
                || crosses_first_lane
                || paired;
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let one_wave = group <= wave;
            let split_host = wave == 64 && host_max_wave() == 32 && !paired;
            let needs_lds_width = s.lds_dwords > 0 && (one_wave || split_host);
            // DPP rows, ds_swizzle and the half-local permutations can use
            // independent Wave32s. Cross-half exchanges and ordered LDS
            // need barriers. For several console waves, only the
            // scheduler can place those barriers outside their branches.
            if packed {
                console_lanes = true;
            } else if scheduled {
                debug_assert!(x.native.wave64 && group != 0);
                console_lanes = true;
                wave = 32;
                split_lds = s.lds_dwords != 0;
                exchange = Exchange::new(&mut s.lds_dwords, group, true, vec![true; p.blocks.len()], x.native)
                    .map(|e| e.banked(&mut s.lds_dwords, group, x.native));
            } else if split_host && (console_lanes || needs_lds_width) {
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || reads_mask_as_data(x.st, i)
                }) || lanes.constant_masks()
                    || x.st.wide.len() != x.st.host_wide.len()
                    || !x.st.wave_scc.is_empty()
                    || crosses_first_lane;
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else if one_wave || super::super::multi_wave::split(p, x.st, &cs, x.native, x.res, lanes.all_lane_blocks(), crosses) {
                    if needs_lds_width && group > 32 && super::super::lds::loop_atomics_on() {
                        loop_atomics = super::super::lds::loop_atomic_blocks(p);
                    }
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    let lds = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute") || i.name() == "ds_nop")
                    };
                    if let Some(all) = lanes.all_lane_blocks().map(<[bool]>::to_vec) {
                        let ok = p.blocks.iter().enumerate().all(|(b, blk)| {
                            blk.insts.iter().all(|inst| {
                                !lds(inst) || all.get(b).copied().unwrap_or(false)
                            })
                        });
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok {
                            // Opt-in static alias/lane-privacy analysis (`VICTORY_LDS_ANALYZE=1`);
                            // off by default so `lds_meetings` keeps existing output identical.
                            let meet = if super::super::lds::enabled() {
                                super::super::lds::analyze(p, x.st, x.io, x.res, cs, &all, &loop_atomics).ok()
                            } else {
                                lds_meetings(p, x.st, &all, &loop_atomics)
                            };
                            if let Some(meet) = meet {
                                lds_meet = Some((all.clone(), meet));
                                lds_ok = true;
                            }
                        }
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false) && blk.insts.iter().any(lds) {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok && can_relabel_wave32(&cs) {
                            let has_lds = s.lds_dwords > 0;
                            if crosses {
                                exchange = Exchange::new(&mut s.lds_dwords, group, false, all, x.native)
                                    .map(|e| e.banked(&mut s.lds_dwords, group, x.native));
                            }
                            if !crosses || exchange.is_some() {
                                wave = 32;
                                split_lds = has_lds && group > 32;
                            }
                        }
                    }
                }
                // `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lanes.constant_masks() {
                        why.push("lane-constant mask");
                    }
                    if !x.st.wave_scc.is_empty() {
                        why.push("wave-wide SCC branch");
                    }
                    if x.st.wide.len() != x.st.host_wide.len() {
                        why.push("wave-wide branch");
                    }
                    if crosses_first_lane {
                        why.push("first-lane read across halves");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        match lanes.all_lane_blocks().map(<[bool]>::to_vec) {
                            None => why.push("an indirect exit"),
                            Some(all) => {
                                let ok = if super::super::lds::enabled() {
                                    super::super::lds::analyze(p, x.st, x.io, x.res, cs, &all, &loop_atomics).is_ok()
                                } else {
                                    lds_meetings(p, x.st, &all, &loop_atomics).is_some()
                                };
                                if !ok {
                                    why.push("an LDS read and write in one lane-branch region");
                                }
                            }
                        }
                    }
                    why.sort_unstable();
                    eprintln!("WAVE64-WHY group={group} lds={} [{}]", s.lds_dwords > 0, why.join(", "));
                }
            }
            if !packed && wave == 32 && x.native.wave64 && s.lds_dwords < THREADGROUP_LDS_LIMIT_DWORDS {
                // console threads go to host waves in the order the waves take them (`wave_base`)
                halves = Some(s.lds_dwords);
                s.lds_dwords += 1;
            } else if wave == 32
                && console_lanes
                && group > wave
                && (cs.threads[1] > 1 || cs.threads[2] > 1)
                && s.lds_dwords < THREADGROUP_LDS_LIMIT_DWORDS
                && super::super::group_sync() != 0
                && thread_ticket_on()
            {
                // A tiled group's host waves can start in the same wave-aligned flat ID range.
                ticket = Some(s.lds_dwords);
                s.lds_dwords += 1;
            }
            if console_lanes || needs_lds_width {
                s.wave_size = Some(wave);
            }
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them when a latch has only back edges
        // (a lane still in the loop at the iteration limit leaves through
        // `abort_block`).
        let fence_only: FxHashSet<usize> = if insts().any(|i| i.name() == "s_barrier") {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = x
                .st
                .exits
                .iter()
                .enumerate()
                .any(|(b, e)| match *e {
                    LaneExit::Jump(t) => back(b, t),
                    LaneExit::Branch { taken, not_taken, .. } => back(b, taken) && back(b, not_taken),
                    _ => false,
                });
            let all = lanes.all_lane_blocks();
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            FxHashSet::default()
        };
        let mut no_barrier = FxHashSet::default();
        let mut mesh_exchange = None;
        let mut mesh_same = FxHashSet::default();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.mesh = Some(super::super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let slots = 4 * ms.threads.div_ceil(64);
            if x.native.wave64
                && ms.threads > 32
                && host_max_wave() == 32
                && s.lds_dwords + slots <= THREADGROUP_LDS_LIMIT_DWORDS
            {
                mesh_same = mesh_alike::reads(p, x.st, lanes.all_lane_blocks(), |b| runs_once(p, b, &index));
                let once: Vec<_> = p.blocks.iter().enumerate().map(|(b, block)| {
                    block.insts.iter().enumerate().any(|(n, i)| {
                        mesh_alike::first_lane_read(i) && !mesh_alike::alike(&mesh_same, x.st.guards[b][n].is_some(), i)
                    }) && runs_once(p, b, &index)
                }).collect();
                if once.contains(&true) {
                    mesh_exchange = Some((s.lds_dwords, once));
                    s.lds_dwords += slots;
                }
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        s.lds_floor = lds_past::floor(x.native);
        let mut lower = Lower {
            s,
            link_vertex_attributes: false,
            x,
            lanes,
            bad,
            lane_fail: FxHashMap::default(),
            vals: FxHashMap::default(),
            floats: FxHashMap::default(),
            partial_halves: FxHashMap::default(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            bools: FxHashMap::default(),
            lane_bits: FxHashMap::default(),
            dispatched: None,
            phi_at,
            mask_phis: FxHashMap::default(),
            page_there: None,
            // Every way to `memory`: scalar and global accesses by
            // address, and the ray-tracing node test.
            memory_accesses: x.res.scalar.iter().any(|(_, a)| a.param == MEMORY) || !x.res.bvh.is_empty(),
            memory_unplanned: false,
            looks: Vec::new(),
            idom: None,
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: FxHashSet::default(),
            packed_phis: FxHashSet::default(),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            half_views: BTreeSet::new(),
            halves_only: BTreeSet::new(),
            windows: Vec::new(),
            window_mode: super::super::const_window::program_mode(
                x.p.blocks.iter().flat_map(|b| &b.insts).map(|i| i.name()),
            ),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: FxHashMap<Site, &Interp> = x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                if std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            handles: FxHashMap::default(),
            strides: FxHashMap::default(),
            view_words: Vec::new(),
            image_tiers: None,
            edges: FxHashMap::default(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            live_in: std::cell::OnceCell::new(),
            done_at: std::cell::OnceCell::new(),
            users: std::cell::OnceCell::new(),
            descriptor_uses: std::cell::OnceCell::new(),
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            src0: None,
            console_lanes,
            split_lds,
            lds_started: false,
            scheduled: scheduled.then(FxHashSet::default),
            xcl_lds: Vec::new(),
            xcl_exchanges: Vec::new(),
            packed: None,
            lds_meet,
            loop_atomics,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_idiom: LOCAL_IDIOM.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: match &exchange {
                Some(e) if !e.small && !LOCAL_WAVES.get() => lane_uniform(p, x.st, &e.all),
                _ => mesh_same,
            },
            first_alone,
            own_index: super::super::own_index_waterfall::reads(p),
            own_bits: match &exchange {
                Some(e) if !e.small && !scheduled && !LOCAL_WAVES.get() && own_bits_on() => {
                    super::super::own_bits::find(p, x.st, std::env::var_os("VICTORY_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            diet: barrier_diet::DietState::new(x, &exchange, scheduled),
            exchange,
            clane: None,
            pair: None,
            halves,
            ticket,
            wave_base: None,
            flat: None,
            no_barrier,
            mesh_exchange,
            fence_only,
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: FxHashMap::default(),
            balloting: FxHashSet::default(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            def_index: {
                let mut at = FxHashMap::default();
                for block in &p.blocks {
                    for (index, inst) in block.insts.iter().enumerate() {
                        for &(_, value) in &inst.writes {
                            at.entry(value).or_insert(index);
                        }
                    }
                }
                at
            },
            cur_ir: 0,
            sections: FxHashMap::default(),
            section_out: FxHashSet::default(),
            mode16: round16::Mode::Default,
            native_f16: native_f16_on() && !p.blocks.iter().flat_map(|block| &block.insts).any(|inst| {
                match (inst.name(), &inst.fields) {
                    ("s_denorm_mode", _) => true,
                    ("s_setreg_b32" | "s_setreg_imm32_b32", Fields::Sop { imm: Some(h), .. }) => {
                        let (id, off, size) = (h & 0x3f, h >> 6 & 0x1f, (h >> 11 & 0x1f) + 1);
                        id == 1 && off < 8 && off + size > 6
                    }
                    _ => false,
                }
            }),
            code_table: None,
            loop_headers: FxHashSet::default(),
            counters: FxHashMap::default(),
            back_edge_budget: None,
            pops,
            float_facts: None,
            abort: None,
            rt: None,
            rt_report: super::super::RtLift::default(),
        };
        if let LowerMode::Packed(group) = mode {
            lower.p_setup(group);
        }
        lower
    }

    /// First dword of the constant table. Computed loads address constants
    /// after the instructions unless a fixed access names an earlier byte.
    fn code_table_start(&self) -> Option<u32> {
        let code_end = self
            .x
            .p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .map(|i| (i.machine.offset + 4 * i.machine.words.len()) as u32)
            .max()
            .unwrap_or(0);
        let mut first = None;
        let mut reads_instructions = false;
        for address in self
            .x
            .res
            .scalar
            .iter()
            .map(|(_, address)| address)
            .chain(self.x.res.descriptors.iter().flat_map(|d| {
                d.source.leaves().into_iter().filter_map(|leaf| match leaf {
                    Source::Built { address, .. } => Some(address),
                    _ => None,
                })
            }))
            .filter(|address| address.param == CODE)
        {
            let offset = address.offset & !3;
            first = Some(first.map_or(offset, |first: u32| first.min(offset)));
            reads_instructions |= address.dynamic.is_none() && offset < code_end;
        }
        first.map(|first| {
            if reads_instructions {
                first
            } else {
                first.max(code_end)
            }
        })
    }

    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    pub(super) fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let first = self.code_table_start().ok_or("a code table")?;
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// The host supplies zero for a whole-group dispatch.
    fn runs_at_entry(&mut self) -> V {
        let entry = self.s.entry;
        let width = self.s.threads.expect("compute thread count")[0];
        let limit = self.host_word(RootType::Other(super::super::shader::USER_DISPATCH_THREADS_X), 0, width);
        let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
            unreachable!()
        };
        let Val::I32(thread) = self.thread_id(0) else {
            unreachable!()
        };
        let width = self.s.m.i32(width);
        let first = self.s.m.bin(entry, Bin::Mul, group, width);
        let zero = self.s.m.i32(0);
        let all = self.s.m.cmp(entry, pred::EQ, limit, zero);
        let before = self.s.m.cmp(entry, pred::IULT, first, limit);
        let left = self.s.m.bin(entry, Bin::Sub, limit, first);
        let inside = self.s.m.cmp(entry, pred::IULT, thread, left);
        let inside = self.s.m.bin(entry, Bin::And, before, inside);
        self.s.m.bin(entry, Bin::Or, all, inside)
    }

    pub(super) fn run(mut self, counted: bool) -> Result<Lowered, Stop> {
        let p = self.x.p;
        let round_modes = round16::block_entries(p);
        let paired = PAIRED.get();
        // (paired lanes: the blocks each console instruction's own control flow spans)
        let mut lane_regions = Vec::new();
        // The ray query and its state, in the entry block before any of
        // the program's code (`VICTORY_RT_LIFT`; nothing without it).
        if super::super::rt_lift() != super::super::RtMode::Off {
            self.rt_setup();
        }
        self.discard_masked_pixels().map_err(|what| Stop::Fail(ShaderError::Unsupported { offset: 0, what }))?;
        if self.x.st.limited {
            self.dispatched = Some(self.runs_at_entry());
            if self.packed.is_some() {
                self.p_swap();
                self.dispatched = Some(self.runs_at_entry());
                self.p_swap();
            }
        } else if counted {
            // Before anything else, so that wave counts, reads of the first
            // lane and stores know only the lanes that run.
            let original = self.s.entry;
            let runs = self.runs_at_entry();
            let (body, done) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(original, Term::CondBr(runs, body, done));
            self.s.m.terminate(done, Term::Ret);
            self.s.entry = body;
        }
        self.halves_only = self.places_read_as_halves();
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 && self.scheduled.is_none() {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Loop headers count iterations (`LOOP_LIMIT`), unless Part 3A proves a pixel loop
        // strictly terminates within the pixel loop limit with no unprovable inner loops.
        let mut headers = Vec::new();
        for &b in &order {
            let header = p.blocks[b]
                .preds
                .iter()
                .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
            if header {
                self.loop_headers.insert(b);
                headers.push(b);
            }
        }
        let elided = if self.s.pixel && self.scheduled.is_none() && super::super::ps_opt_v1() && !headers.is_empty() {
            let effective_limit = match super::super::loop_limit() {
                LOOP_LIMIT => 1 << 7,
                named => named,
            };
            let reachable: Vec<bool> = self.block.iter().map(Option::is_some).collect();
            loop_bound::proven_bounded_headers(p, self.x.st, &self.rpo, &reachable, &headers, effective_limit)
        } else {
            FxHashSet::default()
        };
        for &b in &headers {
            if !elided.contains(&b) {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        if !self.counters.is_empty() {
            let budget = self.s.m.alloca(0, self.s.t.i32);
            let zero = self.s.m.i32(0);
            self.s.m.store(0, budget, zero);
            self.back_edge_budget = Some(budget);
        }
        self.cur = self.s.entry;
        self.find_sections();
        self.inputs()?;
        self.p_inputs();
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
                self.diet_phi(b, i, phi.value);
                self.p_phi(b, i, val);
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].0) {
                self.lds_meeting();
            }
            self.mode16 = round_modes.as_ref().map_or(round16::Mode::Default, |modes| modes[b]);
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                let before = self.cur;
                if paired && matches!(p.blocks[b].insts[i].fields, Fields::Ds { .. }) && p.blocks[b].insts[i].name() != "ds_nop" {
                    // One host lane issues both halves of an LDS access: the previous
                    // access is finished before a lane reads a word its partner wrote.
                    let fence = self.s.m.i32(8);
                    self.s.op(before, "barrier", Attr::NoDuplicate, self.s.t.void, 80, &[fence]);
                }
                self.p_inst(b, i)?;
                if round_modes.is_some() {
                    self.mode16 = round16::after(&p.blocks[b].insts[i], self.mode16);
                }
                if paired && before != self.cur {
                    lane_regions.push((before, self.cur));
                }
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        self.p_section_inst(b, j, i);
                        if round_modes.is_some() {
                            self.mode16 = round16::after(&p.blocks[b].insts[j], self.mode16);
                        }
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].1) {
                self.lds_meeting();
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        self.fill_phis()?;
        self.diet_fill_phis()?;
        if self.memory_unplanned {
            return Err(unsupported(0, "title memory by address with unclamped title views"));
        }
        self.p_fill_phis()?;
        if EXACT_LOOP.get()
            && self.s.m.declares("dx.op.barrier")
            && (self.abort.is_some() || self.s.m.ret_around_group_sync(self.s.entry))
        {
            return Err(unsupported(0, EXACT_LIMIT_BARRIER));
        }
        if self.scheduled.is_some() {
            self.finish_wave_schedule(self.block[order[0]].expect("entry block"))?;
        } else {
            self.bank_exchanges(&Default::default())?;
        }
        if paired {
            super::super::bitcode::paired::run(&mut self.s, &lane_regions, &self.tail)
                .map_err(|why| unsupported(0, why))?;
        }
        // (the next form is tried: a pipeline Metal refuses would drop every dispatch)
        let threadgroup = self.s.m.threadgroup_bytes();
        #[cfg(test)]
        TEST_MOST_THREADGROUP_BYTES.set(TEST_MOST_THREADGROUP_BYTES.get().max(threadgroup));
        if threadgroup > THREADGROUP_BYTES_LIMIT {
            return Err(unsupported(0, THREADGROUP_PAST_HOST));
        }
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_srvs = self.s.root_srvs.iter().map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let half_views = std::mem::take(&mut self.half_views).into_iter().collect();
        let constant_windows = std::mem::take(&mut self.windows);
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        let rt = self.rt_finish();
        #[cfg(test)]
        let (wave_ops, early_depth, nonuniform_handles, lds_dwords) = (
            self.s.flags & flags::WAVE_OPS != 0,
            self.s.flags & flags::EARLY_DEPTH_STENCIL != 0,
            self.s.nonuniform_handles,
            self.s.lds_dwords,
        );
        #[cfg(test)]
        let (dxil, module) = self.s.finish_with_module();
        #[cfg(not(test))]
        let dxil = self.s.finish();
        Ok(Lowered {
            wave_size,
            rt,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            half_views,
            constant_windows,
            #[cfg(test)]
            nonuniform_handles,
            #[cfg(test)]
            wave_ops,
            #[cfg(test)]
            early_depth,
            #[cfg(test)]
            module,
            #[cfg(test)]
            lds_dwords,
            dxil,
            user_data,
            samplers: self.samplers,
        })
    }

    fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    pub(super) fn has_done_export(&self, b: usize) -> bool {
        self.next_done(b, None, self.x.p.blocks[b].insts.len()).is_some()
    }

    /// The first DONE export of block `b` past instruction `after` and before `end`.
    fn next_done(&self, b: usize, after: Option<usize>, end: usize) -> Option<usize> {
        let at = self.done_at.get_or_init(|| {
            done_exports::by_block(self.x.p.blocks.len(), self.exports.iter().map(|(&s, e)| (s, e.done)))
        });
        done_exports::next(at, b, after, end)
    }

    /// Whether falling back from slim 2-dword exchange scratch to 64-dword per-lane scratch fits
    /// alongside the program's LDS (and keeps the multi-wave dispatcher fitting if slim did).
    pub(super) fn per_lane_exchange_fits(&self, group: u32, waves: u32) -> bool {
        let slim_dispatches = waves > 1 && scheduled_dispatch_fits(self.x.native);
        let cs_lds = match self.x.native.io {
            StageIo::Cs(cs) => cs.lds_bytes() / 4,
            _ => 0,
        };
        let held = cs_lds.max(lds_past::floor(self.x.native));
        exchange::with_slim_tg(false, || {
            held + group.next_multiple_of(64) < THREADGROUP_LDS_LIMIT_DWORDS
                && (!slim_dispatches || scheduled_dispatch_fits(self.x.native))
        })
    }

    pub(super) fn inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: FxHashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        // Pixel hardware SGPRs follow the eight ABI slots and the user data.
        let ps_user = self.x.native.layout.iter()
            .map(|r| u32::from(r.user_data) + r.sgprs)
            .max().unwrap_or(0).clamp(8, 104) as u8;
        for &(reg, v) in &self.x.p.inputs {
            let val = match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue, // loaded on first use
                // Most programs only interpolate with them: loaded on first
                // use as a value (`get`).
                Reg::V(_) if matches!(io_inputs.get(&v), Some(Input::Barycentric { .. })) => {
                    continue;
                }
                Reg::S(n) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    None if self.pops && n == ps_user => Val::I32(self.s.m.i32(0)),
                    // Overlap clear, this wave 1 and collision wave 0. Equal
                    // IDs would underflow the wait-loop comparison.
                    None if self.pops && n == ps_user + 1 => Val::I32(self.s.m.i32(1 << 16)),
                    // Above the SGPRs the hardware initializes, a register
                    // holds what the last wave left, so no program depends
                    // on it: a read the paths only seem to allow (a branch
                    // past the write, taken only with one past the read)
                    // reads zero, as VGPRs do.
                    None if n <= 105 && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        Val::I32(self.s.m.i32(0))
                    }
                    // A scalar parked in a VGPR lane (`ir::unspill`), read where the
                    // paths only seem to allow it before any save: the lane of a VGPR
                    // nobody wrote, and VGPRs nobody set read as zero.
                    None if n >= crate::ir::PARKED => Val::I32(self.s.m.i32(0)),
                    // VCC is undefined at wave launch; any read of it on entry
                    // is one no correct program depends on, so it reads as
                    // zero, as the SGPRs above. Only for a program made from
                    // pieces.
                    None if self.made_from_pieces()
                        && (n == crate::ir::VCC || n == crate::ir::VCC + 1) =>
                    {
                        Val::I32(self.s.m.i32(0))
                    }
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::V(_) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Registers no one set read as zero (the validator
                    // refuses reads of undef).
                    None => Val::I32(self.s.m.i32(0)),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    pub(super) fn input(&mut self, input: Input) -> Val {
        let (kind, col) = match input {
            Input::VertexId => (1, 0),
            Input::InstanceId => (2, 0),
            Input::Position(c) => (3, c),
            Input::FixedPosition => {
                let (Val::I32(x), Val::I32(y)) =
                    (self.input(Input::Position(0)), self.input(Input::Position(1)))
                else {
                    return Val::Missing("a pixel system input the signature lacks");
                };
                let (at, i32t, f32t) = (self.s.entry, self.s.t.i32, self.s.t.f32);
                let x = self.s.m.cast(at, Cast::Bitcast, x, f32t);
                let y = self.s.m.cast(at, Cast::Bitcast, y, f32t);
                let x = self.s.m.cast(at, Cast::FpToUi, x, i32t);
                let y = self.s.m.cast(at, Cast::FpToUi, y, i32t);
                let shift = self.s.m.i32(16);
                let high = self.s.m.bin(at, Bin::Shl, y, shift);
                return Val::I32(self.s.m.bin(at, Bin::Or, x, high));
            }
            Input::Attribute { row, channel } => {
                return match self.find_input(row, channel) {
                    Some((id, col)) => self.load_input(id, col),
                    None => Val::Missing("a vertex input the signature lacks"),
                };
            }
            Input::Barycentric { kind, index } => return self.barycentric(kind, index),
            Input::PrimitiveId => return Val::Missing("the primitive id"),
            // The console code tests it against 0 (`v_cmp_ne_u32`), as the
            // host's value can be.
            Input::FrontFace => (13, 0),
            Input::ThreadIdInGroup(c) => return self.thread_id(c),
            Input::GroupId(c) => {
                let id = self.compute_id("groupId.i32", 94, c);
                if !self.one_dimensional() {
                    return id;
                }
                let Val::I32(id) = id else { unreachable!() };
                let base = self.host_word(RootType::Other(super::super::shader::USER_GROUP_BASE), 0, 0);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Add, id, base));
            }
            Input::GroupInfo => return Val::Missing("the thread-group info SGPR"),
            Input::MeshGroup => {
                let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else {
                    unreachable!()
                };
                let n = self.s.m.i32(self.x.mesh_stride);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Mul, g, n));
            }
            Input::MergedWaveInfo => {
                // shortcut: only the wave index (bits 24-27) is set; the
                // console's other bits (lane counts) are read by no program.
                let f = self.mesh_thread();
                let shift = self.s.m.i32(self.wave().trailing_zeros());
                let w = self.s.m.bin(self.s.entry, Bin::LShr, f, shift);
                let k24 = self.s.m.i32(24);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Shl, w, k24));
            }
            _ => return Val::Missing("a pixel system input"),
        };
        let free = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let id = match self.s.inputs.iter().position(|e| e.kind == kind) {
            Some(id) => {
                if kind != 3 {
                    self.s.inputs[id].row.get_or_insert(free);
                }
                id
            }
            None if kind >= 3 => return Val::Missing("a pixel system input the signature lacks"),
            None => {
                // The console signature leaves out vertex and instance ids; PC
                // gives them a row after the others.
                let row = self
                    .s
                    .inputs
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: ["", "SV_VertexID", "SV_InstanceID"][kind as usize].into(),
                    index: 0,
                    kind,
                    comp: 5,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 1,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        self.load_input(id, col)
    }

    /// A component of a compute thread or group id, read in the entry block.
    /// Whether the program is a compute program that reads its group's
    /// number in x alone, with room for a dword of the host's among its user data
    /// (the host's root signature holds 64 dwords, views included).
    fn one_dimensional(&self) -> bool {
        const MOST: u32 = 20;
        let reads = |c| self.x.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
        let words = self.x.native.layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0);
        matches!(self.x.native.io, StageIo::Cs(_)) && reads(0) && !reads(1) && !reads(2) && words <= MOST && !crate::spill::is_spilled(self.x.native)
    }

    /// A later DONE export in the same block discards every lane that
    /// could have missed this store if DONE's EXEC implies the store's EXEC.
    fn discarded_at_done(&self, b: usize, i: usize) -> bool {
        let guards = &self.x.st.guards[b];
        self.next_done(b, Some(i), guards.len()).is_some_and(|j| {
            !self.x.st.bools.meet(&[
                (guards[j].unwrap_or(Bool::TRUE), true),
                (guards[i].unwrap_or(Bool::TRUE), false),
            ])
        })
    }

    pub(super) fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let e = *self
            .exports
            .get(&(b, i))
            .ok_or("an export I/O raising did not see")?;
        // A compressed export holds two 16-bit values in each of its two
        // dwords: channel c in half c % 2 of dword c / 2. It is taken apart
        // for a render target the signature declares as 16-bit floats (a
        // program whose exports are final, made from loose pieces, with the
        // `FP16_ABGR` export format) or as 16-bit integers (`UINT16_ABGR`,
        // `SINT16_ABGR`); what the halves are under any other format is not
        // known here.
        let packed = match e.target {
            // (only for a program made from pieces: a title's container
            // keeps the refusal)
            Target::Color(n) if e.compressed && self.made_from_pieces() => {
                let declared = self.s.outputs.iter().any(|o| {
                    o.kind == 16 && o.row == Some(u32::from(n)) && o.half && matches!(o.comp, 4 | 5 | 9)
                });
                if !declared {
                    return Err("a compressed export");
                }
                true
            }
            _ if e.compressed => return Err("a compressed export"),
            _ => false,
        };
        let guard = self.guard(b, i)?;
        let mesh = self.s.mesh.is_some();
        let c = self.cur;
        if let Some(g) = guard
            && !mesh
        {
            if self.s.pixel && e.done {
                let t = self.s.m.bool(true);
                let kill = self.s.m.bin(c, Bin::Xor, g, t);
                self.s
                    .op(c, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
            } else if !self.s.pixel || !self.discarded_at_done(b, i) {
                return Err("a conditional export");
            }
        }
        if mesh && e.target == Target::Primitive {
            return self.emit_indices(e, guard);
        }
        let param_row = |usage: Usage, row: u8| match usage {
            // The 2020 compiler leaves a mesh program's first entry zeroed
            // (usage "position"): its row is the one no other entry names.
            Usage::Other(0) if mesh => self.unnamed_row(),
            _ => Some(row),
        };
        // (output element, channel) per exported channel; per-primitive
        // outputs are elements of `prims`.
        let mut stores = Vec::new();
        let primitive = matches!(e.target, Target::PrimitiveParam { .. });
        let outputs = if primitive {
            &self.s.prims
        } else {
            &self.s.outputs
        };
        let by_kind = |kind: u8| outputs.iter().position(|o| o.kind == kind);
        // 16-bit vertex outputs: the halves each dword carries, as (output
        // element, channel, high half) per channel.
        let halves = match e.target {
            Target::Param { usage, row } => {
                param_row(usage, row).and_then(|r| self.half_outputs.get(&r).map(|&h| (r, h)))
            }
            _ => None,
        };
        if let Some((row, (pack2, _))) = halves {
            let packs: Vec<(u8, Option<u8>)> = self
                .half_outputs
                .iter()
                .filter(|(_, h)| h.0)
                .map(|(&r, h)| (r, h.1))
                .collect();
            for ch in 0..4u8 {
                let Some(value) = e.values[usize::from(ch)] else {
                    continue;
                };
                for high in [false, true] {
                    let h = 2 * ch + u8::from(high);
                    let src = if pack2 {
                        packed_half(&self.x.outputs, &packs, row, h)
                    } else {
                        (!high).then_some((row, ch))
                    };
                    let found = src.and_then(|(r, c)| {
                        outputs.iter().position(|o| {
                            o.row == Some(u32::from(r)) && c >= o.col && c < o.col + o.cols
                        })
                    });
                    if let Some(id) = found {
                        let col = src.expect("found").1 - outputs[id].col;
                        stores.push((id, col, value, Some(high)));
                    }
                }
            }
        }
        for ch in 0..4u8 {
            let Some(value) = e.values[usize::from(ch)] else {
                continue;
            };
            if halves.is_some() {
                break;
            }
            if packed {
                // (the element is all four channels of its register)
                if let Target::Color(n) = e.target
                    && let Some(id) = outputs.iter().position(|o| {
                        o.kind == 16 && o.row == Some(u32::from(n)) && ch >= o.col && ch < o.col + o.cols
                    })
                {
                    stores.push((id, ch - outputs[id].col, value, Some(ch % 2 == 1)));
                }
                continue;
            }
            let found = match e.target {
                Target::Color(n) => outputs
                    .iter()
                    .position(|o| o.kind == 16 && o.row == Some(u32::from(n)))
                    .map(|id| (id, ch)),
                Target::Position(0) => by_kind(3).map(|id| (id, ch)),
                Target::Depth => match ch {
                    0 => by_kind(17)
                        .or(by_kind(18))
                        .or(by_kind(19))
                        .map(|id| (id, 0)),
                    1 => by_kind(20).map(|id| (id, 0)),
                    2 => by_kind(14).map(|id| (id, 0)),
                    _ => None,
                },
                Target::Param { usage, row } | Target::PrimitiveParam { usage, row } => {
                    let row = param_row(usage, row);
                    outputs
                        .iter()
                        .position(|o| {
                            row.is_some_and(|r| o.row == Some(u32::from(r)))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                        .map(|id| (id, ch - outputs[id].col))
                }
                Target::Null | Target::Unread => None,
                Target::Position(n @ 1..=2) => {
                    // shortcut: without the misc vector (point size, render
                    // target or viewport index) pos1 and pos2 carry the clip
                    // then cull distances, in semantic order.
                    if outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                        return Err("render-target or viewport index exports");
                    }
                    // The console export keeps its original channel numbers
                    // when the linked host signature omits idle distances.
                    let k = usize::from(n - 1) * 4 + usize::from(ch);
                    mesh::distance_channel(&self.x.outputs, outputs, k)
                }
                // (pos3 exists only behind a misc vector in pos1, whose point
                // size, layer and viewport D3D12 does not take from a
                // vertex program the way the hardware does)
                Target::Position(_) if self.made_from_pieces() => {
                    return Err(
                        "pos3 (PA_CL_VS_OUT_CNTL USE_VTX_POINT_SIZE / VS_OUT_MISC_VEC_ENA: a misc vector in pos1)",
                    );
                }
                Target::Position(_) => return Err("clip, cull or point-size exports"),
                Target::Primitive => return Err("a primitive export"),
            };
            if let Some((id, col)) = found {
                stores.push((id, col, value, None));
            }
        }
        fn elements<'l>(l: &'l mut Lower, primitive: bool) -> &'l mut Vec<SigElement> {
            if primitive {
                &mut l.s.prims
            } else {
                &mut l.s.outputs
            }
        }
        if stores
            .iter()
            .any(|s| s.3.is_none() && elements(self, primitive)[s.0].half)
        {
            return Err("a 16-bit output the stage data does not mark");
        }
        // A mesh lane writes its own vertex or primitive, where it exports.
        let at = if mesh {
            let flat = self.mesh_thread();
            let limit = if let Some(m) = self.s.mesh {
                if primitive {
                    m.max_primitives
                } else {
                    m.max_vertices
                }
            } else {
                0
            };
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            let mesh_guard = if limit > 0 && threads > limit {
                let lim = self.s.m.i32(limit);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, lim);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            };
            self.begin_guarded(mesh_guard)
        } else {
            None
        };
        let (name, opcode) = match (mesh, primitive) {
            (false, _) => ("storeOutput", 5),
            (true, false) => ("storeVertexOutput", 171),
            (true, true) => ("storePrimitiveOutput", 172),
        };
        // Every value first, then the stores, an element's channels side by
        // side. A host that turns the channel stores of one element into one
        // vector write puts it where the first of them is (Apple's DXIL
        // converter, behind D3DMetal): a channel computed between two stores
        // would be used there before it exists, which that converter does
        // not notice and the GPU's compiler crashes on. Compilers emit the
        // stores of an element together, so hosts are only tested with that.
        let mut ready = Vec::with_capacity(stores.len());
        for (id, col, value, half) in stores {
            let mut x = self.i32_of(value)?;
            let comp = elements(self, primitive)[id].comp;
            if let Some(high) = half
                && packed
                && matches!(comp, 4 | 5)
            {
                // A half of a compressed export under a 16-bit integer
                // format, declared a 32-bit integer on the host: zero
                // extended where unsigned (comp 5), sign extended where
                // signed (comp 4).
                let c = self.cur;
                let k16 = self.s.m.i32(16);
                x = match (comp, high) {
                    (5, true) => self.s.m.bin(c, Bin::LShr, x, k16),
                    (5, false) => {
                        let mask = self.s.m.i32(0xffff);
                        self.s.m.bin(c, Bin::And, x, mask)
                    }
                    (_, true) => self.s.m.bin(c, Bin::AShr, x, k16),
                    (_, false) => {
                        let up = self.s.m.bin(c, Bin::Shl, x, k16);
                        self.s.m.bin(c, Bin::AShr, up, k16)
                    }
                };
            } else if let Some(high) = half {
                // An f16 half, declared a 32-bit float on the host.
                let c = self.cur;
                if high {
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let f32t = self.s.t.f32;
                let f = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                x = self.as_int(f);
            }
            let el = &mut elements(self, primitive)[id];
            el.usage |= 1 << col;
            let comp = el.comp;
            let (suffix, mut x) = match comp {
                9 if half.is_some() => (".f32", self.as_float(x)),
                9 => {
                    let f = match self.floats.get(&value) {
                        Some(&f) => f,
                        None => self.as_float(x),
                    };
                    (".f32", f)
                }
                _ => (".i32", x),
            };
            if comp == 9 && self.s.pixel && matches!(e.target, Target::Color(_)) {
                let guarded = super::super::nan_guard();
                if guarded {
                    x = self.s.m.finite_or_zero_f32(self.cur, x, super::super::nan_guard_holds_inf());
                }
                if super::super::hdr_clamp() {
                    let no_nan = self.hdr_no_nan(guarded, half.is_none().then_some(value));
                    x = self.clamp_hdr(x, no_nan);
                }
            }
            ready.push((id, col, suffix, x));
        }
        let thread = (mesh && !ready.is_empty()).then(|| self.mesh_thread());
        // Stable: two stores of one channel keep their order.
        ready.sort_by_key(|&(id, col, ..)| (id, col));
        for (id, col, suffix, x) in ready {
            let mut args = vec![
                self.s.m.i32(id as u32),
                self.s.m.i32(0),
                self.s.m.i8(col),
                x,
            ];
            args.extend(thread);
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                &format!("{name}{suffix}"),
                Attr::NoUnwind,
                void,
                opcode,
                &args,
            );
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Mesh: `exp prim` as the lane's primitive. Each corner takes ten
    /// bits: a 9-bit vertex index and, above it, its edge flag (bits 9, 19
    /// and 29), which only the console's edge-flag rasterisation reads and
    /// which is no part of the index. Bit 31 culls it (all indices 0: no
    /// area).
    fn emit_indices(&mut self, e: &Export, guard: Option<V>) -> Result<(), Why> {
        let v = e.values[0].ok_or("a primitive export without its indices")?;
        let x = self.i32_of(v)?;
        let flat = self.mesh_thread();
        let guard = if let Some(mesh) = self.s.mesh {
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            if threads > mesh.max_primitives {
                let p = self.s.m.i32(mesh.max_primitives);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, p);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            }
        } else {
            guard
        };
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let z = self.s.m.i32(0);
        let mut culled = self.s.m.cmp(c, pred::SLT, x, z);
        // A primitive that names a vertex past the declared count, or one
        // no lane writes (lane n writes vertex n alone), is culled too: the
        // host would read a vertex nothing set, at any position.
        let written = self.s.mesh.map(|m| {
            m.max_vertices
                .min(self.s.threads.map_or(u32::MAX, |t| t[0]))
        });
        let mut indices = [z; 3];
        for (k, slot) in indices.iter_mut().enumerate() {
            let (shift, mask) = (self.s.m.i32(10 * k as u32), self.s.m.i32(0x1FF));
            let i = self.s.m.bin(c, Bin::LShr, x, shift);
            let i = self.s.m.bin(c, Bin::And, i, mask);
            if let Some(n) = written {
                let n = self.s.m.i32(n);
                let past = self.s.m.cmp(c, pred::IUGE, i, n);
                culled = self.s.m.bin(c, Bin::Or, culled, past);
            }
            *slot = i;
        }
        let mut args = vec![flat];
        for i in indices {
            args.push(self.s.m.select(c, culled, z, i));
        }
        let void = self.s.t.void;
        self.s
            .op(c, "emitIndices", Attr::NoUnwind, void, 169, &args);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The per-vertex arbitrary row no mesh output entry names but one
    /// (the 2020 compiler's zeroed entry).
    fn unnamed_row(&self) -> Option<u8> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return None;
        };
        let named = |r: u32| {
            ms.outputs
                .iter()
                .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r)
        };
        let free: std::collections::BTreeSet<u32> = self
            .x
            .outputs
            .iter()
            .filter(|o| o.kind == 0)
            .filter_map(|o| o.row)
            .filter(|&r| !named(r))
            .collect();
        match free.into_iter().collect::<Vec<_>>()[..] {
            [r] => u8::try_from(r).ok(),
            _ => None,
        }
    }
}
