//! User data, scalar loads and descriptors: which view a descriptor names and its handle.

use super::*;

impl<'a> Lower<'a> {
    /// A user-data dword: a root parameter's value.
    pub(super) fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => return Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => {}
            _ => return Val::Missing("a root descriptor"),
        }
        let index = u32::from(rp.user_data) + dword - self.user_first();
        self.user_reads.insert(
            index,
            UserData {
                index,
                slot: rp.slot,
                root: rp.root,
                dword,
            },
        );
        Val::I32(self.user_at(index))
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    pub(super) fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        let known = self
            .user_reads
            .values()
            .find(|u| u.root == root && u.slot == slot && u.dword == dword)
            .map(|u| u.index);
        let index = match known {
            Some(index) => index,
            None => {
                let first = self.user_first();
                let layout = &self.x.native.layout;
                let mut index = layout
                    .iter()
                    .map(|e| u32::from(e.user_data) + e.sgprs)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(first);
                while self.user_reads.contains_key(&index) {
                    index += 1;
                }
                self.user_reads.insert(
                    index,
                    UserData {
                        index,
                        slot,
                        root,
                        dword,
                    },
                );
                index
            }
        };
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    fn user_at(&mut self, index: u32) -> V {
        self.s.user_data = self.s.user_data.max(index + 1);
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let row = self.s.m.i32(index / 4);
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, index % 4)
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    fn computed_with(&self, v: Value, depth: u32) -> bool {
        let blocks = &self.x.p.blocks;
        let readers = self.readers.get_or_init(|| {
            let mut m: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
            for (b, block) in blocks.iter().enumerate() {
                for (k, i) in block.insts.iter().enumerate() {
                    for r in &i.reads {
                        let at = m.entry(r.1).or_default();
                        if at.last() != Some(&(b, k)) {
                            at.push((b, k));
                        }
                    }
                }
            }
            m
        });
        readers.get(&v).into_iter().flatten().any(|&(b, k)| {
            let i = &blocks[b].insts[k];
            let name = i.name();
            let moves = matches!(
                name,
                "s_mov_b32"
                    | "s_mov_b64"
                    | "v_mov_b32"
                    | "v_readfirstlane_b32"
                    | "v_readlane_b32"
                    | "v_writelane_b32"
                    | "v_cndmask_b32"
            );
            match &i.fields {
                Fields::Sop { .. } | Fields::Valu(_) if moves => {
                    depth > 0 && i.writes.iter().any(|w| self.computed_with(w.1, depth - 1))
                }
                Fields::Sop { .. } | Fields::Valu(_) => {
                    !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
                }
                _ => false,
            }
        })
    }

    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry: at a fixed table offset as the host tells it when it
    /// binds (`shader.rs` `USER_VIEW_ADDRESS`), at a heap index the program
    /// computes from the host's table of view addresses
    /// (`SLOT_VIEW_ADDRESSES`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if a.offset % 32 != 0 {
            return None;
        }
        if rp.root == RootType::ResourceHeap || (rp.root == RootType::Table && a.dynamic.is_some()) {
            return self.view_address_at(site);
        }
        if rp.root != RootType::Table {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// [`Self::view_address`] of a descriptor at a computed heap index: the
    /// index clamped to the host's [`USER_VIEW_COUNT`] entry, which is 0.
    ///
    /// [`USER_VIEW_COUNT`]: super::super::shader::USER_VIEW_COUNT
    fn view_address_at(&mut self, site: Site) -> Option<(V, V)> {
        use super::super::shader::{SLOT_VIEW_ADDRESSES, USER_VIEW_COUNT};
        let index = self.heap_index(site, 0, false).ok()?;
        let c = self.cur;
        let count = self.host_word(RootType::Other(USER_VIEW_COUNT), 0, 0);
        let index = self.s.op(c, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[index, count]);
        self.s.m.tag(index, Tag::Clamp);
        let three = self.s.m.i32(3);
        let at = self.s.m.bin(c, Bin::Shl, index, three);
        let h = self.s.root_srv_handle(SLOT_VIEW_ADDRESSES);
        let (iu, both, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(3), self.s.m.i32(4));
        let r = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 139, &[h, at, iu, both, align]);
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        Some((self.as_int(lo), self.as_int(hi)))
    }

    /// A console scalar load observes one value for its whole wave, even
    /// when another wave writes to the same memory during the dispatch.
    pub(super) fn scalar_memory(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        self.smem(inst, site)?;
        if self.scheduled.is_none() && self.packed.is_none() {
            return Ok(());
        }
        let mutable = self.scalar.get(&site).is_some_and(|a| a.param == MEMORY)
            || inst.name().starts_with("s_buffer_load")
                && self.descriptors.get(&(site, false))
                    .is_some_and(|src| self.used_kind(src).is_none_or(|r| r.kind != ResourceType::Cbv));
        if mutable && !self.lean_stable_scalar(site) {
            for &(_, value) in &inst.writes {
                if let Some(&Val::I32(v)) = self.vals.get(&value) {
                    let (first, _) = self.first_lane(v, None);
                    let value_on_wave = if self.packed.is_some() {
                        first
                    } else {
                        self.exchange_halves(self.cur, first).0
                    };
                    self.vals.insert(value, Val::I32(value_on_wave));
                }
            }
        }
        Ok(())
    }

    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Fields::Smem {
            data,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if let Some(a) = self.scalar.get(&site).copied().filter(|a| a.param == CODE) {
            return self.code_smem(inst, a);
        }
        if self.scalar.get(&site).is_some_and(|a| a.param == MEMORY) {
            return self.memory_smem(inst);
        }
        if self.scalar.get(&site).is_some_and(|a| self.vertex_table(a.param)) {
            // A vertex buffer's descriptor: the fetches through it read the
            // host's input layout (`vertex_fetch`), and its dwords (an
            // address, a stride, a size) have no value here.
            for &(_, v) in &inst.writes {
                self.vals.insert(v, Val::Missing("a vertex buffer's descriptor read as data"));
            }
            return Ok(());
        }
        let Some(rest) = name.strip_prefix("s_buffer_load_dword") else {
            return self.descriptor_data(inst, site);
        };
        let count = match rest {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return Err("a scalar buffer load"),
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err("a scalar buffer load");
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked descriptor")?;
        let kind = self.used_kind(src);
        let c = self.cur;
        let (base, extra) = self.built_offset(src)?;
        let offset = &((*offset as u32).wrapping_add(base) as i32);
        let mut addr = self.s.m.i32(*offset as u32);
        if let Some(x) = extra {
            addr = self.s.m.bin(c, Bin::Add, addr, x);
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        if matches!(src, Source::Built { address, .. } if address.param == CODE) {
            // A descriptor built around a table in the code.
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                let x = self.code_dword(a)?;
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        let constant = match addr {
            V::Const(_)
                if matches!(soffset, Operand::Scalar { code: NULL, .. }) && extra.is_none() =>
            {
                Some(*offset as u32)
            }
            _ => None,
        };
        let values = self.scalar_buffer_dwords(site, src, kind, c, addr, constant, count)?;
        for (k, x) in values.into_iter().enumerate() {
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// A descriptor load (`s_load_dword*` from a table or heap) whose dwords
    /// the code also reads as numbers: the console compiler computes sizes
    /// from descriptor bits (an image's width, height, depth, levels; a
    /// buffer's record count) instead of querying them. Those fields are
    /// rebuilt from the host view's dimensions in the GFX10 layout (image
    /// dword 1 bits 30-31 and dword 2 bits 0-13 width - 1, dword 2 bits
    /// 14-29 height - 1, dword 3 identity swizzle, last level at 16, type at
    /// 28, dword 4 depth or layers - 1; buffer dword 2 the record count).
    // shortcut: the base level reads 0 (the host view starts at its own
    // level 0, so sizes the code shifts by it come out right) and the other
    // dwords (addresses, formats, tiling) have no host value: reading them
    // stops the program.
    fn descriptor_data(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        const OTHER: Why = "a descriptor's address or format read as data";
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar memory read as data");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory read as data"),
        };
        // How the program uses the descriptor tells the view's kind: an image or buffer
        // instruction before a scalar buffer load, which reads any buffer.
        let x = self.x;
        let uses = |of: Site| {
            x.res
                .descriptors
                .iter()
                .filter(|d| d.role == Role::Resource)
                .filter_map(move |d| {
                    d.source.leaves().into_iter().find_map(|l| match *l {
                        Source::Loaded { load, first } if load == of => Some((d.site, first)),
                        _ => None,
                    })
                })
        };
        let by_scalar_load = |u: &(Site, u8)| {
            matches!(x.p.blocks[u.0.0].insts[u.0.1].fields, Fields::Smem { .. })
        };
        let use_of = |of: Site| uses(of).find(|u| !by_scalar_load(u)).or_else(|| uses(of).next());
        // A sizing load can read the first four dwords of the same descriptor
        // an image instruction reads in full. Two waterfall loops can compute
        // that address from separate first-lane reads of the same VGPR.
        let lane_source = |v: Value| {
            let (_, _, i) = self.def_site(v)?;
            match &i.fields {
                Fields::Valu(f) if i.name() == "v_readfirstlane_b32" => match f.src.as_slice() {
                    [Operand::Vector { reg, .. }] => i.read(Reg::V(*reg)),
                    _ => None,
                },
                _ => None,
            }
        };
        let lane_index = |v: Value| {
            if let Some(source) = lane_source(v) {
                return Some((source, 0));
            }
            let (_, _, i) = self.def_site(v)?;
            let Fields::Sop { src, .. } = &i.fields else { return None };
            let [Operand::Scalar { code, .. }, shift] = src.as_slice() else { return None };
            if i.name() != "s_lshl_b32" {
                return None;
            }
            let source = lane_source(i.read(Reg::S(*code))?)?;
            Some((source, self.konst_operand(&HashMap::new(), i, shift, &mut 0)? & 31))
        };
        let address = self.scalar.get(&site).copied();
        let twin = || {
            let a = address?;
            let lane = a.dynamic.and_then(lane_index);
            x.res.scalar.iter().find_map(|&(s, other)| {
                if s == site || a.param != other.param || a.offset != other.offset
                    || !(a.dynamic == other.dynamic || lane.is_some() && lane == other.dynamic.and_then(lane_index))
                {
                    return None;
                }
                let load = &x.p.blocks[s.0].insts[s.1];
                let (at, first) = use_of(s)?;
                let image = matches!(x.p.blocks[at.0].insts[at.1].fields, Fields::Image { .. });
                (load.name() == inst.name()
                    || count == 4 && load.name() == "s_load_dwordx8" && first == 0 && image)
                    .then_some((at, first))
            })
        };
        let use_at = use_of(site).or_else(twin);
        let size_only = || {
            address.and_then(|a| x.native.layout.get(a.param))
                .is_some_and(|p| p.root == RootType::ResourceHeap)
                && resource::reads_image_size(x.p, site, code)
        };
        if use_at.is_none() && !size_only() {
            // A descriptor kept per lane in VGPRs (`Resources::lane_copied`): the code only
            // copies its dwords and compares them, lane against first lane, and every load
            // that reaches those lanes reads one address. Each dword stands in as its place
            // in the table, so the lanes compare equal as they do on the console.
            if self.x.res.lane_copied.contains(&site)
                && let Some(a) = self.scalar.get(&site).copied()
            {
                for k in 0..count {
                    let x = self.s.m.i32(a.offset / 4 + k);
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
                return Ok(());
            }
            // A sampler's descriptor has no numeric representation on the host.
            let sampler = x.res.descriptors.iter().any(|d| {
                d.role == Role::Sampler
                    && d.source.leaves().into_iter().any(
                        |l| matches!(*l, Source::Loaded { load, .. } if load == site),
                    )
            });
            if sampler {
                return Err("a sampler's descriptor read as data");
            }
            // A buffer used only for its record count gets that count from the host view.
            let src = Source::Loaded { load: site, first: 0 };
            if count == 4
                && let Some(binding) = self.used_kind(&src).filter(|u| {
                    u.dwords == 4
                        && matches!(u.kind, ResourceType::Srv | ResourceType::Uav)
                        && address.is_some_and(|a| a.offset / 4 == u.table_offset_dwords)
                })
                && self.load_reads_only_word(inst, code, 2)
            {
                let flag = if binding.kind == ResourceType::Uav { 0x1000 } else { 0 };
                let props = if binding.stride >= 4 && binding.stride.is_multiple_of(4) {
                    (12 | flag, binding.stride)
                } else {
                    (11 | flag, 0)
                };
                return self.descriptor_words(inst, site, code..code + 4, 0, props, None);
            }
            // A buffer view the code only takes the address of, to walk
            // the memory behind it (a ray-tracing structure): the address
            // from the host, the other dwords have no value.
            if count <= 4
                && let Some((lo, hi)) = self.view_address(site)
            {
                for k in 0..count {
                    let reg = Reg::S(code + k as u8);
                    match k {
                        0 => self.write(inst, reg, lo, None),
                        1 => self.write(inst, reg, hi, None),
                        _ => {
                            if let Some(v) = inst.write(reg) {
                                self.vals.insert(v, Val::Missing(OTHER));
                            }
                        }
                    }
                }
                return Ok(());
            }
            // Some image descriptors are loaded solely for their dimensions.
            // Use the image kind from another load through the same table.
            if count == 8
                && let Some(kind) = self.table_image_kind(site)
            {
                let src = Source::Loaded { load: site, first: 0 };
                let used = self.used_kind(&src);
                let uav = used.is_some_and(|u| u.kind == ResourceType::Uav);
                let props = (kind | if uav { 0x1000 } else { 0 }, 0x409);
                return self.descriptor_words(inst, site, code..code + 8, 0, props, Some(kind));
            }
            if std::env::var_os("VICTORY_DESC_WHY").is_some() {
                eprintln!(
                    "DESC-WHY {:#x} {} scalar={:?} lane_copied={}",
                    inst.machine.offset,
                    inst.name(),
                    address,
                    self.x.res.lane_copied.contains(&site)
                );
            }
            return Err("a descriptor read only as data");
        }
        let Some((at, first)) = use_at else {
            // The descriptor is selected by this load's own heap index.
            return self.descriptor_words(inst, site, code..code + 8, 0, (2, 0x409), Some(2));
        };
        let src = Source::Loaded { load: site, first };
        let used = self.used_kind(&src);
        let ui: &Inst = &self.x.p.blocks[at.0].insts[at.1];
        let un = ui.name();
        let uav = un.contains("store")
            || un.contains("atomic")
            || used.is_some_and(|u| u.kind == ResourceType::Uav);
        let u = if uav { 0x1000 } else { 0 };
        let (props, image) = match &ui.fields {
            // A ray-tracing structure in a buffer of the host: read raw.
            Fields::Image { .. } if un.starts_with("image_bvh") => ((11, 0), None),
            Fields::Image { dim, .. } => {
                let kind = match dim {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    4 => 6,
                    5 => 7,
                    _ => return Err("an image dimension (cube or MSAA)"),
                };
                ((kind | u, 0x409), Some(kind))
            }
            Fields::Buffer { idxen, format, .. } => {
                let stride = used.map_or(0, |u| u.stride);
                let props = if un.starts_with("buffer_load_format")
                    || un.starts_with("buffer_store_format")
                {
                    // Unsigned integers where the accesses move halves: the
                    // handle `half_handle` makes (twin slot and all), which
                    // `descriptor_words` then finds among the block's.
                    if let Some(place) = self.half_place(ui, &src) {
                        self.half_handle(&src, place, u)?;
                        (10 | u, halves::HALF_COMPONENT)
                    } else {
                        (10 | u, 0x409)
                    }
                } else if *idxen && format.is_none() && stride >= 4 && stride.is_multiple_of(4) {
                    (12 | u, stride)
                } else {
                    (11 | u, 0)
                };
                if used.is_some_and(|u| u.kind == ResourceType::Cbv) {
                    return Err("a constant buffer's descriptor read as data");
                }
                (props, None)
            }
            // Read by scalar buffer loads alone: the raw view `smem` reads it through.
            Fields::Smem { .. } if used.is_some_and(|u| u.kind == ResourceType::Srv) => {
                ((11, 0), None)
            }
            // A constant buffer: nothing of its descriptor is a number.
            Fields::Smem { .. } => {
                return Err("a constant buffer's descriptor read as data");
            }
            _ => return Err("a scalar memory read as data"),
        };
        self.descriptor_words(inst, site, code..code + count as u8, first, props, image)
    }

    fn load_reads_only_word(&self, load: &Inst, code: u8, word: u8) -> bool {
        let read = |v| {
            self.x.p.blocks.iter().any(|b| {
                b.phis.iter().any(|p| p.args.contains(&v))
                    || b.insts.iter().any(|i| i.reads.iter().any(|r| r.1 == v))
            })
        };
        let reg = Reg::S(code + word);
        load.write(reg).is_some_and(read)
            && load.writes.iter().all(|&(r, v)| r == reg || !read(v))
    }

    /// A width of 4k + 1 leaves dword 1's width bits clear. A format bit
    /// distinguishes it from a null view when the code only reads the width
    /// bits, tests the whole word against zero, or uses it as a descriptor.
    fn width_bits_or_null_test(&self, v: Value) -> bool {
        let mut compared = false;
        for block in &self.x.p.blocks {
            if block.phis.iter().any(|phi| phi.args.contains(&v)) {
                return false;
            }
            for i in block.insts.iter().filter(|i| i.reads.iter().any(|read| read.1 == v)) {
                if matches!(i.fields, Fields::Image { .. }) {
                    continue;
                }
                let Fields::Sop { src, .. } = &i.fields else { return false };
                let [a, b] = src.as_slice() else { return false };
                let is_word = |op: &Operand| match op {
                    Operand::Scalar { code, .. } => i.read(Reg::S(*code)) == Some(v),
                    _ => false,
                };
                let constant = |op| self.konst_operand(&HashMap::new(), i, op, &mut 0);
                match i.name() {
                    "s_bfe_u32" | "s_lshr_b32"
                        if is_word(a) && constant(b).is_some_and(|shift| shift & 31 >= 30) => {}
                    "s_cmp_eq_i32" | "s_cmp_lg_i32" | "s_cmp_eq_u32" | "s_cmp_lg_u32"
                        if is_word(a) && constant(b) == Some(0)
                            || is_word(b) && constant(a) == Some(0) => compared = true,
                    _ => return false,
                }
            }
        }
        compared
    }

    fn descriptor_words(
        &mut self,
        inst: &Inst,
        site: Site,
        registers: std::ops::Range<u8>,
        first: u8,
        props: (u32, u32),
        image: Option<u32>,
    ) -> Result<(), Why> {
        const OTHER: Why = "a descriptor's address or format read as data";
        let src = Source::Loaded { load: site, first };
        let used = self.used_kind(&src);
        let uav = props.0 & 0x1000 != 0;
        let h = self.handle(site, &src, false, props)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        // A writable view has one level. MSC returns no size for an undefined level.
        let mip = if image.is_some() {
            self.s.m.i32(0)
        } else {
            self.s.m.undef(i32t)
        };
        let d = self
            .s
            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
        let field = |l: &mut Self, k: u32| l.s.m.extract(c, d, k);
        let words: Vec<(u32, V)> = match image {
            Some(kind) => {
                let one = self.s.m.i32(1);
                let width = field(self, 0);
                let (height, depth) = match kind {
                    1 => (one, one),
                    2 => (field(self, 1), one),
                    6 => (one, field(self, 1)),
                    _ => (field(self, 1), field(self, 2)),
                };
                let levels = if uav { one } else { field(self, 3) };
                // A slot that shows nothing (a null view: a texture not there yet, a view the
                // host refused) reports no texels and no levels, and 0 - 1 filled every bit of
                // these fields: 65,536 texels each way, sixteen levels and a type of all ones.
                // The console's empty descriptor holds 0 in them, which reads as one texel and
                // one level, so each count is taken as at least 1 ([`super::super::null_view_size`]).
                let floor = super::super::null_view_size();
                let less = |l: &mut Self, x: V| {
                    let x = if floor && x != one {
                        let zero = l.s.m.i32(0);
                        let none = l.s.m.cmp(c, pred::EQ, x, zero);
                        l.s.m.select(c, none, one, x)
                    } else {
                        x
                    };
                    l.s.m.bin(c, Bin::Sub, x, one)
                };
                let (w, height, depth, levels) = (
                    less(self, width),
                    less(self, height),
                    less(self, depth),
                    less(self, levels),
                );
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (k30, k2, k14, k16, mask) = (
                    k(self, 30),
                    k(self, 2),
                    k(self, 14),
                    k(self, 16),
                    k(self, 0x3FFF),
                );
                let mut d1 = self.s.m.bin(c, Bin::Shl, w, k30);
                if inst.write(Reg::S(registers.start + first + 1))
                    .is_some_and(|v| self.width_bits_or_null_test(v))
                {
                    let zero = k(self, 0);
                    let mut null = self.s.m.cmp(c, pred::EQ, width, zero);
                    if let Some(&index) = self.s.texture_index.get(&h) {
                        let kind = self.cached_view_word(site.0, &src, index);
                        let marker = k(self, super::super::shader::VIEW_NULL_TEXTURE);
                        let masked = self.s.m.bin(c, Bin::And, kind, marker);
                        let dummy = self.s.m.cmp(c, pred::NE, masked, zero);
                        null = self.s.m.bin(c, Bin::Or, null, dummy);
                    }
                    let format = k(self, 1 << 20);
                    let view = self.s.m.bin(c, Bin::Or, d1, format);
                    d1 = self.s.m.select(c, null, zero, view);
                }
                let hi = self.s.m.bin(c, Bin::LShr, w, k2);
                let hi = self.s.m.bin(c, Bin::And, hi, mask);
                let ht = self.s.m.bin(c, Bin::Shl, height, k14);
                let d2 = self.s.m.bin(c, Bin::Or, hi, ht);
                let ty = [0, 8, 9, 0, 10, 0, 12, 13][kind as usize];
                let base = k(self, 0xFAC | ty << 28);
                let last = self.s.m.bin(c, Bin::Shl, levels, k16);
                let d3 = self.s.m.bin(c, Bin::Or, base, last);
                vec![(1, d1), (2, d2), (3, d3), (4, depth)]
            }
            None => {
                // A raw view counts bytes; the descriptor's record count is in elements.
                let n = field(self, 0);
                let stride = used.map_or(0, |u| u.stride);
                let n = if props.0 & 0xFF == 11 && stride > 1 {
                    let k = self.s.m.i32(stride);
                    self.s.m.bin(c, Bin::UDiv, n, k)
                } else {
                    n
                };
                let mut words = vec![(2, n)];
                // Its address too, where the code computes with it and the
                // host can tell it.
                let computed = (0..2u8).any(|k| {
                    inst.write(Reg::S(registers.start + first + k))
                        .is_some_and(|v| self.computed_with(v, 6))
                });
                if first == 0
                    && computed
                    && let Some((lo, hi)) = self.view_address(site)
                {
                    words.extend([(0, lo), (1, hi)]);
                }
                words
            }
        };
        for (k, reg) in registers.enumerate() {
            let rel = (k as u32).wrapping_sub(u32::from(first));
            match words.iter().find(|w| w.0 == rel) {
                Some(&(_, x)) => self.write(inst, Reg::S(reg), x, None),
                None => {
                    if let Some(v) = inst.write(Reg::S(reg)) {
                        self.vals.insert(v, Val::Missing(OTHER));
                    }
                }
            }
        }
        Ok(())
    }

    /// `s_load_dword*` from the program's constant table.
    fn code_smem(&mut self, inst: &Inst, a: Address) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar load");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar load from the code"),
        };
        let c = self.cur;
        let mut addr = self.s.m.i32(a.offset);
        if let Some(value) = a.dynamic {
            let mut d = self.i32_of(value)?;
            // A term held per lane reached the address through
            // `v_readfirstlane_b32`: the first lane's.
            let per_lane = self.def_block.get(&value).is_some_and(|&b| {
                let writes = |i: &Inst| i.writes.iter().any(|w| w.1 == value && matches!(w.0, Reg::V(_)));
                self.x.p.blocks[b].insts.iter().any(writes)
            });
            if per_lane {
                self.s.flags |= flags::WAVE_OPS;
                let i32t = self.s.t.i32;
                d = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d]);
            }
            addr = self.s.m.bin(c, Bin::Add, addr, d);
        }
        for k in 0..count {
            let off = self.s.m.i32(4 * k);
            let at = self.s.m.bin(c, Bin::Add, addr, off);
            let x = self.code_dword(at)?;
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    fn table_image_kind(&self, site: Site) -> Option<u32> {
        let param = self.scalar.get(&site)?.param;
        let table_load = |s: &Source| matches!(*s, Source::Loaded { load, .. }
            if self.scalar.get(&load).is_some_and(|a| a.param == param));
        let mut kinds = self.x.res.descriptors.iter()
            .filter(|d| d.role == Role::Resource && d.source.leaves().into_iter().any(table_load))
            .filter_map(|d| {
                let inst = &self.x.p.blocks[d.site.0].insts[d.site.1];
                match inst.fields {
                    Fields::Image { dim, .. } if !inst.name().starts_with("image_bvh") => {
                        Some(match dim {
                            0 => 1,
                            1 => 2,
                            2 => 4,
                            4 => 6,
                            5 => 7,
                            _ => 0,
                        })
                    }
                    _ => None,
                }
            });
        let kind = kinds.next()?;
        (kind != 0 && kinds.all(|k| k == kind)).then_some(kind)
    }

    /// A handle for the descriptor `src` read at `site`.
    pub(super) fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        // POPS orders UAV accesses between overlapping fragments. The
        // host's rasterizer-ordered views supply that ordering.
        let props = if self.pops && !sampler && props.0 & 0x1000 != 0 {
            (props.0 | 0x2000, props.1)
        } else {
            props
        };
        match src {
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first, sampler, props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                let index = self.heap_index(*load, *first, sampler)?;
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self.title_heap_handle(src, index, sampler, per_lane, props);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let words: [u32; 4] = words
                    .get(..4)
                    .and_then(|w| w.try_into().ok())
                    .ok_or("a sampler constant")?;
                let n = match self.samplers.iter().position(|w| *w == words) {
                    Some(n) => n,
                    None => {
                        if self.samplers.len() == u64::BITS as usize {
                            return Err("too many immediate samplers");
                        }
                        self.samplers.push(words);
                        self.samplers.len() - 1
                    }
                };
                if props.0 & 0x8000 != 0 {
                    // shortcut: one sampler used with and without comparison
                    // would need two static samplers; it becomes a comparison one.
                    self.s.cmp_samplers |= 1 << n;
                }
                Ok(self.s.sampler_handle(self.cur, n as u32))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let phi = self.descriptor_phi(*block, args, sampler, 8)?;
                Ok(self.title_heap_handle(src, phi, sampler, false, props))
            }
            Source::Select { scc, args } => {
                // The heap index of each choice, picked by SCC (uniform).
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, sampler)?;
                let clear = self.heap_index(b, fb, sampler)?;
                let index = self.s.m.select(self.cur, cond, set, clear);
                Ok(self.title_heap_handle(src, index, sampler, false, props))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let index = self.lane_heap_index(src, sampler)?;
                Ok(self.title_heap_handle(src, index, sampler, true, props))
            }
        }
    }

    /// The handle of the title's view at heap `index`, which `src` names.
    /// The index is clamped to the host's [`USER_VIEW_COUNT`] slot, past the
    /// title's own and before the memory views, in a program with title
    /// memory by address (so no title index reaches a view of title memory)
    /// and, with [`super::super::heap_index_clamp`], where the program computes it
    /// ([`Self::computed_heap_index`]; past the heap it would read past the
    /// host heap's buffer).
    ///
    /// [`USER_VIEW_COUNT`]: super::super::shader::USER_VIEW_COUNT
    fn title_heap_handle(&mut self, src: &Source, index: V, sampler: bool, nonuniform: bool, props: (u32, u32)) -> V {
        let computed = super::super::heap_index_clamp() && self.computed_heap_index(src);
        let index = if !sampler && (self.memory_accesses || computed) {
            let count = self.host_word(RootType::Other(super::super::shader::USER_VIEW_COUNT), 0, 0);
            let v = self.s.op(self.cur, "binary.i32", Attr::ReadNone, self.s.t.i32, 40, &[index, count]);
            self.s.m.tag(v, Tag::Clamp);
            v
        } else {
            index
        };
        self.s.heap_handle(self.cur, index, sampler, nonuniform, props)
    }

    /// Whether the heap index of a descriptor `src` names is one the program
    /// computes rather than a fixed place of a table: a load at an offset
    /// the code adds ([`crate::resource::Address::dynamic`], such as a slot
    /// number read from memory), a load each lane makes for itself (a
    /// waterfall's or a vector load's), or a choice among such loads.
    fn computed_heap_index(&self, src: &Source) -> bool {
        src.leaves().into_iter().any(|leaf| match leaf {
            Source::Loaded { load, .. } => {
                self.x.res.waterfall.loads.contains(load) || self.scalar.get(load).is_none_or(|a| a.dynamic.is_some())
            }
            _ => true,
        })
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep.
    fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi { block: inner, args: inner_args } if depth > 0 => {
                    self.descriptor_phi(*inner, inner_args, sampler, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// The bytes per element of the buffer view `src` names, if the program
    /// picks it from the view heap at an index it computes (root type
    /// `ResourceHeap`): read from the host's table by heap slot in the
    /// current block.
    pub(super) fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let word = self.slot_word(src)?;
        Ok(word.map(|word| {
            let bits = self.s.m.i32(super::super::shader::VIEW_STRIDE_BITS);
            self.s.m.bin(self.cur, Bin::And, word, bits)
        }))
    }

    /// Whether the typed buffer view `src` names is one of an integer format,
    /// and whether a signed one, as [`Self::slot_stride`] (`None`: a view the
    /// program does not pick from the heap).
    pub(super) fn integer_view(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let Some(word) = self.slot_word(src)? else {
            return Ok(None);
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [super::super::shader::VIEW_INTEGER, super::super::shader::VIEW_SIGNED].map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        Ok(Some((int, signed)))
    }

    /// The host's word for the buffer view `src` names: its stride and
    /// format kind ([`super::super::shader::SLOT_STRIDES`]).
    fn slot_word(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let heap = self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .is_some_and(|p| p.root == RootType::ResourceHeap);
        if !heap {
            return Ok(None);
        }
        let key = (self.cur, *load, *first);
        if let Some(&v) = self.strides.get(&key) {
            return Ok(Some(v));
        }
        let slot = self.heap_index(*load, *first, false)?;
        let slot = self.clamp_view_word_index(slot);
        let v = self.view_word(slot);
        self.strides.insert(key, v);
        Ok(Some(v))
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, at, shift))
    }
}
