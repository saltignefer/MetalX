//! Typed buffer accesses that move 16-bit halves as unsigned integers
//! ([`super::super::HostShader::half_views`]; port of fxceless/victory-fork
//! #927 by way of rorodev6/victory-nvidia-megafork 77e13a97): `d16` format
//! accesses, and format loads of whole dwords whose result the program
//! reads only one half of, as a half float.

use std::collections::BTreeSet;
use crate::fxhash::FxHashSet;

use super::super::bitcode::{Bin, V};
use super::super::shader::USER_HALF_TWIN;
use super::{Fields, Inst, Lower, Operand, Reg, Role, RootType, Source, Value, Why};
use crate::ir::{Program, Users};

/// The component type of the unsigned integer handle halves move through
/// (DXIL `ComponentType::U32`); float views use 0x409.
pub(super) const HALF_COMPONENT: u32 = 0x405;

impl<'a> Lower<'a> {
    /// Whether every use of `value`, a typed buffer load's result, reads
    /// one 16-bit half of it as a half float: a `v_fma_mix*` source with
    /// its `op_sel_hi` bit set, or `v_cvt_f32_f16`. A program that takes a
    /// format load apart like that reads a 16-bit integer view on the
    /// console (the load gives the zero-extended integer, whose bits are a
    /// half; a float view's value it would not take apart). A use is a read
    /// as an operand ([`crate::ir::operand_reads`]): a later write of the
    /// register reads the value only to keep it in the lanes EXEC leaves
    /// alone, and a phi carries it on, its own uses counting. False without
    /// a use.
    pub(super) fn read_only_as_halves(&self, value: Value) -> bool {
        read_only_as_halves(self.x.p, self.users(), value)
    }

    /// The phis and instructions that read each value of the program.
    pub(super) fn users(&self) -> &Users {
        self.users.get_or_init(|| Users::new(self.x.p))
    }

    /// Whether `inst` is a typed format load of whole dwords through a view
    /// (`buffer_load_format_*`: not d16, not a `tbuffer` load, whose format
    /// the instruction gives and which is read raw) whose every channel is
    /// read only as halves ([`Self::read_only_as_halves`]).
    pub(super) fn format_load_read_as_halves(&self, inst: &Inst) -> bool {
        let Fields::Buffer {
            data: Some(Operand::Vector { reg, .. }),
            format: None,
            ..
        } = inst.fields
        else {
            return false;
        };
        let count = match inst.name().strip_prefix("buffer_load_format_") {
            Some("x") => 1,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return false,
        };
        (0..count).all(|k| {
            inst.write(Reg::V(reg + k))
                .is_some_and(|v| self.read_only_as_halves(v))
        })
    }

    /// Whether `inst` moves halves through its view: a typed d16 access
    /// (`buffer_*_format_d16_*`), or a format load read only as halves.
    pub(super) fn moves_halves(&self, inst: &Inst) -> bool {
        let name = inst.name();
        let d16 = name.starts_with("buffer_")
            && name.contains("_format_d16_")
            && matches!(inst.fields, Fields::Buffer { format: None, .. });
        d16 || self.format_load_read_as_halves(inst)
    }

    /// The table places ([`Self::table_place`]) every access through which
    /// moves halves ([`Self::moves_halves`]). A place the program reaches
    /// otherwise too is left out (a format load of numbers beside one of
    /// halves, a raw or scalar load, a descriptor chosen by control flow),
    /// and so is every place of a table the program also picks from at run
    /// time: what the program makes of such a view is not halves alone.
    pub(super) fn places_read_as_halves(&self) -> BTreeSet<(u8, u32)> {
        let mut halves = BTreeSet::new();
        let mut other = BTreeSet::new();
        let mut picked = FxHashSet::default();
        for d in &self.x.res.descriptors {
            if d.role == Role::Sampler {
                continue;
            }
            let inst = self
                .x
                .p
                .blocks
                .get(d.site.0)
                .and_then(|b| b.insts.get(d.site.1));
            let half =
                matches!(d.source, Source::Loaded { .. }) && inst.is_some_and(|i| self.moves_halves(i));
            for leaf in d.source.leaves() {
                let Source::Loaded { load, .. } = leaf else {
                    continue;
                };
                let Some(a) = self.scalar.get(load) else {
                    continue;
                };
                if a.dynamic.is_some() {
                    if let Some(rp) = self.x.native.layout.get(a.param)
                        && rp.root == RootType::Table
                    {
                        picked.insert(rp.slot);
                    }
                } else if let Some(place) = self.table_place(leaf) {
                    if half {
                        halves.insert(place);
                    } else {
                        other.insert(place);
                    }
                }
            }
        }
        halves.retain(|p| !other.contains(p) && !picked.contains(&p.0));
        halves
    }

    /// The place through which `inst`, an access of the typed view `src`,
    /// moves halves: its table place, when every access there does
    /// ([`Self::places_read_as_halves`]) and `inst` is one of them.
    pub(super) fn half_place(&self, inst: &Inst, src: &Source) -> Option<(u8, u32)> {
        self.table_place(src)
            .filter(|p| self.halves_only.contains(p) && self.moves_halves(inst))
    }

    /// The table descriptor `src` is, as (root parameter, dword in the
    /// table), when the code loads it from a fixed place in a table: the
    /// load's own place, not the start of the range its used-resource entry
    /// describes (a range of several descriptors starts before most of
    /// them). `None` for a descriptor picked at run time, built in the code
    /// or chosen by control flow.
    pub(super) fn table_place(&self, src: &Source) -> Option<(u8, u32)> {
        let Source::Loaded { load, first } = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        (rp.root == RootType::Table && a.dynamic.is_none())
            .then(|| (rp.slot, a.offset / 4 + u32::from(*first)))
    }

    /// The unsigned handle of the typed buffer view at `place` (from
    /// [`Self::half_place`]) that `src` names: the view heap slot the table
    /// gives, plus the host's [`USER_HALF_TWIN`] word for the place, where
    /// the host keeps the view's unsigned twin. `u`: the UAV bit of the
    /// resource kind. Names the place for the host.
    pub(super) fn half_handle(&mut self, src: &Source, place: (u8, u32), u: u32) -> Result<V, Why> {
        let Source::Loaded { load, first } = *src else {
            return Err("halves through a descriptor not loaded from a table");
        };
        // As `handle`: rasterizer-ordered where POPS orders the accesses.
        let kind = if self.pops && u & 0x1000 != 0 { 10 | u | 0x2000 } else { 10 | u };
        let props = (kind, HALF_COMPONENT);
        let key = (self.cur, load, first, false, props);
        if let Some(&h) = self.handles.get(&key) {
            return Ok(h);
        }
        let index = self.heap_index(load, first, false)?;
        let twin = self.host_word(RootType::Other(USER_HALF_TWIN), place.0, place.1);
        let index = self.s.m.bin(self.cur, Bin::Add, index, twin);
        let per_lane = self.x.res.waterfall.loads.contains(&load);
        let h = self.s.heap_handle(self.cur, index, false, per_lane, props);
        self.handles.insert(key, h);
        self.half_views.insert(place);
        Ok(h)
    }
}

/// [`Lower::read_only_as_halves`] of `value` in `p`, whose users are `users`.
pub(super) fn read_only_as_halves(p: &Program, users: &Users, value: Value) -> bool {
    let mut used = false;
    let mut seen = FxHashSet::from_iter([value]);
    let mut todo = vec![value];
    while let Some(value) = todo.pop() {
        for &(b, k) in users.phis_of(value) {
            let next = p.blocks[b].phis[k].value;
            if seen.insert(next) {
                todo.push(next);
            }
        }
        for &(b, k) in users.insts_of(value) {
            match read_as_half(p, &p.blocks[b].insts[k], value) {
                Some(true) => used = true,
                Some(false) => return false,
                None => {}
            }
        }
    }
    used
}

/// How `i`, which reads `value`, uses it: not as an operand (`None`), as
/// one half of it read as a half float (`Some(true)`), or otherwise.
fn read_as_half(p: &Program, i: &Inst, value: Value) -> Option<bool> {
    let operands = crate::ir::operand_reads(p, i);
    let regs: Vec<Reg> = i
        .reads
        .iter()
        .filter(|r| r.1 == value && operands.contains(&r.0))
        .map(|r| r.0)
        .collect();
    if regs.is_empty() {
        return None;
    }
    let Fields::Valu(v) = &i.fields else {
        return Some(false);
    };
    Some(match i.name() {
        "v_cvt_f32_f16" => true,
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
            !v.src.iter().enumerate().any(|(k, op)| {
                matches!(*op, Operand::Vector { reg, .. } if regs.contains(&Reg::V(reg)))
                    && v.opsel_hi >> k & 1 == 0
            })
        }
        _ => false,
    })
}
