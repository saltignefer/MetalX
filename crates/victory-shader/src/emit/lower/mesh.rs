//! Signature layouts for linked Metal mesh and pixel shaders.

use super::{FxHashMap, FxHashSet, SigElement};
use crate::emit::mesh_size;

/// A semantic: `(UPPERCASE_NAME, index)`.
pub(crate) type Semantic = (String, u32);

/// What the paired pixel shader of a linked mesh shader reads, and the
/// layout both stages declare ([`plan_layout`]).
#[derive(Debug)]
pub(crate) struct KeptOutputs {
    /// Semantic -> 4-bit absolute channel mask of the arbitrary (`kind ==
    /// 0`) inputs the pixel shader reads.
    reads: FxHashMap<Semantic, u8>,
    layout: Layout,
    vertex_semantics: FxHashSet<Semantic>,
}

impl KeptOutputs {
    pub(crate) fn plan(
        outputs: &[SigElement],
        inputs: &[SigElement],
        prims: &[SigElement],
        pixel_reads: &[SigElement],
        program: &crate::ir::Program,
        io: &crate::io::Io,
    ) -> Option<Self> {
        let mut vertex_semantics = FxHashSet::default();
        let mut reads = FxHashMap::default();
        for output in outputs.iter().filter(|e| e.kind == 0) {
            let key = semantic(output);
            if !vertex_semantics.insert(key.clone())
                || prims.iter().any(|e| e.kind == 0 && semantic(e) == key)
            {
                return None;
            }
            let mut live = pixel_reads
                .iter()
                .filter(|e| e.kind == 0 && e.usage != 0 && semantic(e) == key);
            if let Some(read) = live.next() {
                let mut matching = inputs.iter().filter(|e| e.kind == 0 && semantic(e) == key);
                let input = matching.next()?;
                if matching.next().is_some()
                    || live.next().is_some()
                    || output.row.is_none()
                    || input.row.is_none()
                    || (output.comp, output.half, output.col, output.cols)
                        != (input.comp, input.half, input.col, input.cols)
                {
                    return None;
                }
                let mask = (read.usage << read.col) & span(output);
                if mask != (read.usage << read.col) {
                    return None;
                }
                reads.insert(key, mask);
            }
        }
        let live_clip = if pixel_reads_clip(pixel_reads) {
            Vec::new()
        } else {
            idle_clip(program, io, outputs)
        };
        let pixel: Vec<_> = inputs
            .iter()
            .filter(|e| {
                e.kind != 0
                    || !vertex_semantics.contains(&semantic(e))
                    || reads.contains_key(&semantic(e))
            })
            .cloned()
            .collect();
        let mut layout = plan_layout(&reads, outputs, &pixel, &live_clip);
        // A primitive's semantic also shares the fragment input namespace.
        if prims.iter().any(|e| {
            [MERGED_NAME, PART_NAME]
                .iter()
                .any(|n| e.name.eq_ignore_ascii_case(n))
        }) {
            return None;
        }
        // Select the smaller record if a split introduces extra padding.
        let packed = |layout: &Layout| {
            let mut mesh = outputs.to_vec();
            prune_unread(&mut mesh, &reads);
            layout.apply(&mut mesh);
            vertex_bytes(&mesh)
        };
        if !layout.split.is_empty() {
            let unsplit = fit_layout(
                Layout {
                    split: Vec::new(),
                    ..layout.clone()
                },
                outputs,
                &reads,
            );
            if packed(&unsplit) < packed(&layout) {
                layout = unsplit;
            }
        }
        Some(Self {
            reads,
            layout,
            vertex_semantics,
        })
    }

    pub(super) fn apply_mesh(&self, elements: &mut Vec<SigElement>) {
        prune_unread(elements, &self.reads);
        self.layout.apply(elements);
    }

    pub(super) fn apply_pixel(&self, elements: &mut Vec<SigElement>) {
        // Per-primitive inputs are outside the vertex layout.
        elements.retain(|e| {
            e.kind != 0
                || !self.vertex_semantics.contains(&semantic(e))
                || self.reads.contains_key(&semantic(e))
        });
        trim_read_span(elements, &self.reads);
        self.layout.apply(elements);
    }
}

/// How the two stages of a linked pair declare the mesh shader's vertex
/// outputs so that Metal's size of them ([`mesh_size`]) is smallest without
/// a value changing. Made from the mesh program's outputs and the paired
/// pixel shader's inputs by [`plan_layout`] and applied by [`KeptOutputs`].
///
/// After halfwave50's `VICTORY_MERGE_MESH_ROWS` levels 6 and 8
/// (halfwave50/VIctory-macOS-halfwave50 df9aab4, dc3e48b and 2beb020,
/// GPL-3.0), keyed by semantic rather than by register here: the stages'
/// signatures name the same semantics. Keep each stage's registers so the
/// existing input and export lowering can still address every live channel.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Layout {
    /// Elements that share a console row, of one component type and mode,
    /// each group declared as one element `VROW<n>` (`n` its place here)
    /// over their columns. An `xyz` and a `w` element take 16 + 4 bytes
    /// after a `float4` and up to 28 elsewhere, one `float4` 16.
    merged: Vec<Vec<Semantic>>,
    /// Elements (after merging) the pixel shader reads with a gap, as the
    /// absolute columns it reads: declared as one element `VPART<4j + c>`
    /// per run of them (`j` the place here, `c` the run's first column). A
    /// component nothing reads costs 4 bytes only while an element spans it.
    split: Vec<(Semantic, u8)>,
    /// Clip distance elements with distances that never clip
    /// ([`idle_clip`]), as the absolute columns that can: declared as those
    /// only, or not at all where none can.
    live_clip: Vec<(Semantic, u8)>,
    /// The order of the elements that may go anywhere after the position
    /// (arbitrary ones and distances), smallest by the measured rule
    /// ([`fitted_order`]).
    order: Vec<Semantic>,
}

fn pixel_reads_clip(inputs: &[SigElement]) -> bool {
    inputs.iter().any(|e| e.kind == 6 && e.usage != 0)
}

fn vertex_bytes(elements: &[SigElement]) -> u32 {
    mesh_size::record_bytes(
        elements
            .iter()
            .filter(|e| e.row.is_some())
            .map(|e| (e.kind, e.cols)),
        true,
    )
}

fn semantic(e: &SigElement) -> Semantic {
    (e.name.to_ascii_uppercase(), e.index)
}

/// The columns an element spans, as an absolute mask.
fn span(e: &SigElement) -> u8 {
    ((1u8 << e.cols) - 1) << e.col
}

/// Elements a layout may place anywhere after the position: arbitrary ones,
/// and clip and cull distances, which Metal lays out as values too.
fn movable(e: &SigElement) -> bool {
    matches!(e.kind, 0 | 6 | 7) && e.row.is_some()
}

/// Drops vertex varyings unreferenced by the pixel shader.
fn prune_unread(elements: &mut Vec<SigElement>, reads: &FxHashMap<Semantic, u8>) {
    elements.retain(|e| e.kind != 0 || reads.contains_key(&semantic(e)));
    trim_read_span(elements, reads);
}

fn trim_read_span(elements: &mut [SigElement], reads: &FxHashMap<Semantic, u8>) {
    for e in elements.iter_mut().filter(|e| e.kind == 0) {
        let rel = (reads.get(&semantic(e)).copied().unwrap_or(0) & span(e)) >> e.col;
        if rel == 0 {
            continue;
        }
        let first = rel.trailing_zeros() as u8;
        e.col += first;
        e.cols = (u8::BITS - rel.leading_zeros()) as u8 - first;
        e.usage = (e.usage >> first) & ((1 << e.cols) - 1);
    }
}

/// The order without a [`Layout`]: system values first (stable), then
/// arbitrary elements and distances by size.
fn by_size(e: &SigElement) -> (u8, u8, String, u32, u8) {
    if !matches!(e.kind, 0 | 6 | 7) {
        (0u8, 0u8, String::new(), 0u32, 0u8)
    } else {
        let size_rank = match e.cols {
            4 => 0,
            2 => 1,
            1 => 2,
            _ => 3,
        };
        (1u8, size_rank, e.name.to_ascii_uppercase(), e.index, e.col)
    }
}

impl Layout {
    /// Declares `elements` (pruned) as the layout says. Elements it does
    /// not name (system values, a pixel shader's per-primitive inputs) keep
    /// their places, system values first.
    fn apply(&self, elements: &mut Vec<SigElement>) {
        for (n, group) in self.merged.iter().enumerate() {
            let members: Vec<usize> = (0..elements.len())
                .filter(|&i| elements[i].kind == 0 && group.contains(&semantic(&elements[i])))
                .collect();
            if members.len() != group.len() {
                continue;
            }
            let col = members.iter().map(|&i| elements[i].col).min().unwrap_or(0);
            let end = members
                .iter()
                .map(|&i| elements[i].col + elements[i].cols)
                .max()
                .unwrap_or(0);
            let usage = members
                .iter()
                .fold(0, |u, &i| u | elements[i].usage << (elements[i].col - col));
            let first = &mut elements[members[0]];
            first.name = MERGED_NAME.to_string();
            first.index = n as u32;
            (first.col, first.cols, first.usage) = (col, end - col, usage);
            for &i in members[1..].iter().rev() {
                elements.remove(i);
            }
        }
        for (j, (key, read)) in self.split.iter().enumerate() {
            let Some(at) = elements
                .iter()
                .position(|e| e.kind == 0 && &semantic(e) == key)
            else {
                continue;
            };
            let e = elements.remove(at);
            let read = read & span(&e);
            let mut parts = Vec::new();
            let mut col = e.col;
            while col < e.col + e.cols {
                if read >> col & 1 == 0 {
                    col += 1;
                    continue;
                }
                let cols = (read >> col).trailing_ones() as u8;
                let mut part = e.clone();
                part.name = PART_NAME.to_string();
                part.index = 4 * j as u32 + u32::from(col);
                (part.col, part.cols) = (col, cols);
                part.usage = (e.usage >> (col - e.col)) & ((1 << cols) - 1);
                parts.push(part);
                col += cols;
            }
            elements.splice(at..at, parts);
        }
        elements.retain_mut(|e| {
            let live = self
                .live_clip
                .iter()
                .find(|c| e.kind == 6 && c.0 == semantic(e));
            let Some(live) = live.map(|c| c.1 & span(e)) else {
                return true;
            };
            if live == 0 {
                return false;
            }
            let col = live.trailing_zeros() as u8;
            let cols = (live >> col).trailing_ones() as u8;
            e.usage = (e.usage >> (col - e.col)) & ((1 << cols) - 1);
            (e.col, e.cols) = (col, cols);
            true
        });
        // Elements the order does not name (a pixel shader's per-primitive
        // inputs, a mesh shader's primitive outputs) by size after it.
        let rank = |e: &SigElement| {
            let named = movable(e).then(|| self.order.iter().position(|k| *k == semantic(e)));
            match named {
                None => (0, 0, by_size(e)),
                Some(Some(at)) => (1, at, by_size(e)),
                Some(None) => (2, 0, by_size(e)),
            }
        };
        elements.sort_by_key(rank);
    }
}

/// The semantic of merged elements; its index is the group's place.
const MERGED_NAME: &str = "VROW";
/// The semantic of a part of a split element; its index is four times the
/// element's place plus the part's first column.
const PART_NAME: &str = "VPART";

/// The layout of a linked pair: the mesh program's `outputs` and the pixel
/// program's `inputs` (their console signatures), pruned to what the pixel
/// shader reads (`reads`), with `live_clip` from [`idle_clip`] (empty where
/// the pixel shader reads a clip distance). Each step is taken only where
/// both stages declare the elements alike, so they declare the same thing.
pub(crate) fn plan_layout(
    reads: &FxHashMap<Semantic, u8>,
    outputs: &[SigElement],
    inputs: &[SigElement],
    live_clip: &[(Semantic, u8)],
) -> Layout {
    let (mut mesh, mut pixel) = (outputs.to_vec(), inputs.to_vec());
    prune_unread(&mut mesh, reads);
    trim_read_span(&mut pixel, reads);
    // The pixel shader declares an element as the mesh shader does.
    let alike = |e: &SigElement, pixel: &[SigElement]| {
        pixel.iter().any(|p| {
            semantic(p) == semantic(e)
                && (p.kind, p.comp, p.half, p.col, p.cols)
                    == (e.kind, e.comp, e.half, e.col, e.cols)
        })
    };
    let mut layout = Layout::default();
    // Generated semantics must not alias any pre-existing ones.
    let reserved = |name: &str| {
        [MERGED_NAME, PART_NAME]
            .iter()
            .any(|n| name.eq_ignore_ascii_case(n))
    };
    let can_rename = !outputs.iter().chain(inputs).any(|e| reserved(&e.name));
    let mut rows: Vec<u32> = mesh
        .iter()
        .filter(|e| e.kind == 0)
        .filter_map(|e| e.row)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    for r in rows {
        let members: Vec<&SigElement> = mesh
            .iter()
            .filter(|e| e.kind == 0 && e.row == Some(r))
            .collect();
        let first = members[0];
        let same = members
            .iter()
            .all(|e| (e.comp, e.half, e.interp) == (first.comp, first.half, first.interp));
        // In the pixel shader too, the members share one row.
        let pixel_rows: Vec<Option<u32>> = members
            .iter()
            .map(|m| {
                pixel
                    .iter()
                    .find(|p| semantic(p) == semantic(m))
                    .and_then(|p| p.row)
            })
            .collect();
        let one_row = pixel_rows
            .iter()
            .all(|r| r.is_some() && *r == pixel_rows[0]);
        let mask = members.iter().fold(0, |mask, e| mask | span(e));
        let disjoint = mask.count_ones() == members.iter().map(|e| u32::from(e.cols)).sum();
        let lo = mask.trailing_zeros();
        let hi = u8::BITS - mask.leading_zeros();
        let merged_span = ((1 << (hi - lo)) - 1) << lo;
        let room = |fields: &[SigElement], row| {
            fields
                .iter()
                .filter(|e| e.row == row && span(e) & merged_span != 0)
                .all(|e| {
                    members
                        .iter()
                        .any(|m| e.kind == 0 && semantic(m) == semantic(e))
                })
        };
        if can_rename
            && members.len() > 1
            && same
            && one_row
            && disjoint
            && members.iter().all(|m| alike(m, &pixel))
            && room(&mesh, Some(r))
            && room(&pixel, pixel_rows[0])
        {
            layout
                .merged
                .push(members.iter().map(|m| semantic(m)).collect());
        }
    }
    layout.apply(&mut mesh);
    layout.apply(&mut pixel);
    // The columns read of each arbitrary element, merged ones by their
    // members' semantics.
    for e in mesh.iter().filter(|e| can_rename && e.kind == 0) {
        let read = if e.name == MERGED_NAME {
            let group = &layout.merged[e.index as usize];
            let console = |k: &Semantic| outputs.iter().find(|o| o.kind == 0 && semantic(o) == *k);
            group.iter().fold(0, |m, k| {
                m | console(k).map_or(0, |o| reads.get(k).copied().unwrap_or(0) & span(o))
            })
        } else {
            reads.get(&semantic(e)).copied().unwrap_or(0)
        } & span(e);
        if read != span(e) && read != 0 && alike(e, &pixel) {
            layout.split.push((semantic(e), read));
        }
    }
    // Distances that never clip, where the pixel shader declares the
    // element alike or has no corresponding declaration.
    for (key, live) in live_clip {
        let e = mesh.iter().find(|e| e.kind == 6 && semantic(e) == *key);
        if e.is_some_and(|e| alike(e, &pixel) || !pixel.iter().any(|p| semantic(p) == *key)) {
            layout.live_clip.push((key.clone(), *live));
        }
    }
    fit_layout(layout, outputs, reads)
}

fn fit_layout(mut layout: Layout, outputs: &[SigElement], reads: &FxHashMap<Semantic, u8>) -> Layout {
    let mut mesh = outputs.to_vec();
    prune_unread(&mut mesh, reads);
    layout.order.clear();
    layout.apply(&mut mesh);
    let mut free: Vec<&SigElement> = mesh.iter().filter(|e| movable(e)).collect();
    free.sort_by_key(|e| by_size(e));
    let widths: Vec<u8> = free.iter().map(|e| e.cols).collect();
    let fixed = mesh.iter().filter(|e| e.row.is_some()).map(|e| e.kind);
    let start = mesh
        .iter()
        .filter(|e| e.row.is_some() && e.kind != 3 && !movable(e))
        .fold(mesh_size::fixed_bytes(fixed), |at, e| {
            mesh_size::after(at, e.cols)
        });
    layout.order = fitted_order(start, &widths)
        .into_iter()
        .map(|i| semantic(free[i]))
        .collect();
    layout
}

/// The order of elements of these `widths` (components, in a preferred
/// order) in which a vertex is smallest by the measured rule, placed from
/// `start`: indices into `widths`. Only an element's width matters, and
/// alignments are 4, 8, 12 and 16 bytes, so the offset modulo 48; among
/// equal orders the one that keeps the given order longest is taken.
pub(crate) fn fitted_order(start: u32, widths: &[u8]) -> Vec<usize> {
    fn least(at: u32, left: &mut [usize; 5], memo: &mut FxHashMap<(u32, [usize; 5]), u32>) -> u32 {
        if left.iter().all(|&n| n == 0) {
            return 0;
        }
        let key = (at % 48, *left);
        if let Some(&known) = memo.get(&key) {
            return known;
        }
        let mut best = u32::MAX;
        for w in 1..=4 {
            if left[w] == 0 {
                continue;
            }
            left[w] -= 1;
            let n = mesh_size::after(at % 48, w as u8) - at % 48;
            best = best.min(n + least(at + n, left, memo));
            left[w] += 1;
        }
        memo.insert(key, best);
        best
    }
    let mut left = [0usize; 5];
    for &w in widths {
        left[usize::from(w.clamp(1, 4))] += 1;
    }
    let mut memo = FxHashMap::default();
    let mut taken = vec![false; widths.len()];
    let mut order = Vec::with_capacity(widths.len());
    let mut at = start;
    while order.len() < widths.len() {
        let goal = least(at, &mut left, &mut memo);
        // The first element, in the given order, of a width that reaches it.
        let next = (0..widths.len()).filter(|&i| !taken[i]).find(|&i| {
            let w = usize::from(widths[i].clamp(1, 4));
            left[w] -= 1;
            let n = mesh_size::after(at % 48, w as u8) - at % 48;
            let reaches = n + least(at + n, &mut left, &mut memo) == goal;
            left[w] += 1;
            reaches
        });
        let i = next.expect("an element reaches the least size");
        let w = usize::from(widths[i].clamp(1, 4));
        left[w] -= 1;
        taken[i] = true;
        order.push(i);
        at = mesh_size::after(at, w as u8);
    }
    order
}

/// The clip distance elements of a mesh program's console signature with
/// distances that never clip, as (semantic, absolute columns that can clip):
/// a distance every export of it writes as a constant that is not negative
/// (a `v_mov_b32` of +0.0 or more for every lane, a VGPR nothing set on
/// entry, which is lowered as zero, or a phi of such values). The clipper
/// removes only what is under zero, so such a distance removes nothing. The
/// title's ground materials write three of their four so. Only elements
/// alone in their row, whose other columns are one run (or none), are
/// named. After halfwave50's `lower::idle_clip` (2beb020).
pub(crate) fn idle_clip(
    p: &crate::ir::Program,
    io: &crate::io::Io,
    outputs: &[SigElement],
) -> Vec<(Semantic, u8)> {
    use crate::gfx10::Fields;
    use crate::io::Target;
    use crate::ir::{Reg, Value};
    use crate::native::Usage;
    fn idle(p: &crate::ir::Program, io: &crate::io::Io, v: Value, seen: &mut Vec<Value>) -> bool {
        if seen.contains(&v) {
            return true;
        }
        seen.push(v);
        if let Some(phi) = p.blocks.iter().flat_map(|b| &b.phis).find(|f| f.value == v) {
            return seen.len() < 64 && phi.args.iter().all(|&a| idle(p, io, a, seen));
        }
        if p.inputs
            .iter()
            .any(|i| i.1 == v && matches!(i.0, Reg::V(_)))
        {
            return !io.inputs.iter().any(|i| i.0 == v);
        }
        let writer = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.writes.iter().any(|w| w.1 == v));
        writer.is_some_and(|i| match &i.fields {
            Fields::Valu(f)
                if i.name() == "v_mov_b32"
                    && f.neg == 0
                    && f.abs == 0
                    && f.dpp.is_none()
                    && f.sdwa.is_none()
                    && !f.clamp
                    && f.omod == 0 =>
            {
                f.src
                    .first()
                    .and_then(|&o| match o {
                        crate::gfx10::Operand::Const(code) => crate::resource::inline(code),
                        crate::gfx10::Operand::Literal(bits) => Some(bits),
                        _ => None,
                    })
                    .is_some_and(|bits| bits <= 0x7F80_0000)
            }
            _ => false,
        })
    }
    // The distance channels in the order the position exports carry them.
    let mut dists: Vec<&SigElement> = outputs
        .iter()
        .filter(|e| matches!(e.kind, 6 | 7) && e.row.is_some())
        .collect();
    dists.sort_by_key(|e| (e.kind, e.index));
    let flat: Vec<(u32, u8)> = dists
        .iter()
        .flat_map(|e| (0..e.cols).map(move |c| (e.row.unwrap_or(0), e.col + c)))
        .collect();
    let mut found = Vec::new();
    for e in dists.iter().filter(|e| e.kind == 6) {
        let Some(r) = e.row else { continue };
        if outputs.iter().filter(|o| o.row == Some(r)).count() != 1 {
            continue;
        }
        let mut live = 0u8;
        for col in e.col..e.col + e.cols {
            let Some(k) = flat.iter().position(|&at| at == (r, col)) else {
                continue;
            };
            // What writes the channel: its position export, and a parameter
            // export of the same row.
            let (mut writes, mut all_idle) = (0, true);
            for x in &io.exports {
                let ch = match x.target {
                    Target::Position(n) if usize::from(n) == 1 + k / 4 => k % 4,
                    // A zeroed mesh export resolves to an arbitrary row during lowering.
                    Target::Param { row, usage }
                        if usage != Usage::Other(0) && u32::from(row) == r =>
                    {
                        usize::from(col)
                    }
                    _ => continue,
                };
                if let Some(v) = x.values[ch] {
                    writes += 1;
                    all_idle &= idle(p, io, v, &mut Vec::new());
                }
            }
            if writes == 0 || !all_idle {
                live |= 1 << col;
            }
        }
        let low = live >> live.trailing_zeros().min(7);
        let run = live == 0 || low & (low + 1) == 0;
        if live != span(e) && run {
            found.push((semantic(e), live));
        }
    }
    found
}

/// Where the clip and cull distance channel `k` of a mesh or vertex
/// program's position exports (pos1, pos2) is declared: the element of
/// `declared` and its column. The channels are the console signature's
/// (`console`) distances in semantic order; one a [`Layout`] left out (a
/// distance that never clips) is declared nowhere.
pub(super) fn distance_channel(
    console: &[SigElement],
    declared: &[SigElement],
    k: usize,
) -> Option<(usize, u8)> {
    let mut dists: Vec<&SigElement> = console.iter().filter(|o| matches!(o.kind, 6 | 7)).collect();
    dists.retain(|o| o.row.is_some());
    dists.sort_by_key(|o| (o.kind, o.index));
    let (e, c) = dists
        .iter()
        .flat_map(|o| (0..o.cols).map(move |c| (*o, o.col + c)))
        .nth(k)?;
    let id = declared
        .iter()
        .position(|o| (o.kind, o.index) == (e.kind, e.index) && c >= o.col && c < o.col + o.cols)?;
    Some((id, c - declared[id].col))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element(name: &str, index: u32, kind: u8, row: u32, col: u8, cols: u8) -> SigElement {
        SigElement {
            name: name.to_string(),
            index,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col,
            cols,
            usage: (1 << cols) - 1,
            half: false,
        }
    }

    /// The outputs of the title's two 4-layer ground mesh programs (as
    /// halfwave50 found them): the position, four clip distances, and 16
    /// rows of arbitrary elements (three elements in row 5, two in row 7).
    /// The pixel shader reads all but the third component of row 15 and,
    /// with `seven` false, the fourth of row 7.
    fn ground_shape(seven: bool) -> (Vec<SigElement>, FxHashMap<Semantic, u8>) {
        let mut outputs = vec![
            element("SV_Position", 0, 3, 0, 0, 4),
            element("SV_ClipDistance", 0, 6, 1, 0, 4),
        ];
        let mut shape: Vec<(u32, u8, u8)> = vec![
            (2, 0, 4),
            (3, 0, 4),
            (4, 0, 4),
            (5, 0, 1),
            (5, 1, 2),
            (5, 3, 1),
            (6, 0, 4),
            (7, 0, 3),
            (7, 3, 1),
        ];
        shape.extend((8..14).map(|r| (r, 0, 3)));
        shape.extend([(14, 0, 2), (15, 0, 4), (16, 0, 3), (17, 0, 3)]);
        let mut reads = FxHashMap::default();
        for (n, (row, col, cols)) in shape.into_iter().enumerate() {
            let e = element("TEXCOORD", n as u32, 0, row, col, cols);
            let read = match (row, col) {
                (15, _) => 0xB,
                (7, 3) if !seven => 0,
                _ => span(&e),
            };
            if read != 0 {
                reads.insert(semantic(&e), read);
            }
            outputs.push(e);
        }
        (outputs, reads)
    }

    /// Both stages of a pair as a [`Layout`] declares them: the mesh
    /// shader's outputs, and the pixel shader's inputs, which list the same
    /// elements backwards and without the position.
    fn linked(seven: bool, live_clip: &[(Semantic, u8)]) -> (Vec<SigElement>, Vec<SigElement>) {
        let (outputs, reads) = ground_shape(seven);
        let pixel: Vec<SigElement> = outputs[1..].iter().rev().cloned().collect();
        let keep = KeptOutputs {
            layout: plan_layout(&reads, &outputs, &pixel, live_clip),
            vertex_semantics: outputs
                .iter()
                .filter(|e| e.kind == 0)
                .map(semantic)
                .collect(),
            reads,
        };
        let (mut mesh, mut ps) = (outputs, pixel);
        keep.apply_mesh(&mut mesh);
        keep.apply_pixel(&mut ps);
        (mesh, ps)
    }

    fn shape(elements: &[SigElement]) -> Vec<(String, u32, u8, u8, u8)> {
        elements
            .iter()
            .map(|e| (e.name.clone(), e.index, e.kind, e.col, e.cols))
            .collect()
    }

    /// The ground shapes as halfwave50's levels 6 and 8 make them, by the
    /// measured rule: the rows of several elements merged, the element read
    /// at x, y and w declared as its two parts, the smallest order. The
    /// first then fits Metal's 256 bytes a vertex exactly, the second is 4
    /// over (the probe measured both: `mesh_size::MEASURED`, 256 and 260);
    /// with the three distances their programs write as 0 left out, they
    /// are 244 and 248, and with none that can clip 16 + 4 * 53. The pixel
    /// shader declares the same elements in the same order.
    #[test]
    fn ground_shapes_fit_as_the_measured_rule_counts_them() {
        let clip = ("SV_CLIPDISTANCE".to_string(), 0);
        for (seven, live, bytes) in [
            (false, None, 256),
            (true, None, 260),
            (false, Some(0b0001), 244),
            (true, Some(0b0001), 248),
            (true, Some(0), 16 + 4 * 53),
        ] {
            let live_clip: Vec<(Semantic, u8)> =
                live.map(|m| (clip.clone(), m)).into_iter().collect();
            let (mesh, pixel) = linked(seven, &live_clip);
            assert_eq!(vertex_bytes(&mesh), bytes, "seven {seven}, live {live:?}");
            assert_eq!(
                shape(&pixel),
                shape(&mesh[1..]),
                "seven {seven}, live {live:?}"
            );
            let distances: Vec<(u8, u8)> = mesh
                .iter()
                .filter(|e| e.kind == 6)
                .map(|e| (e.col, e.cols))
                .collect();
            let expected = match live {
                None => vec![(0, 4)],
                Some(0) => vec![],
                Some(_) => vec![(0, 1)],
            };
            assert_eq!(distances, expected);
        }
        // Row 5's three elements are one, row 15's element two parts in
        // its register: x and y, and w.
        let (mesh, _) = linked(false, &[]);
        let merged: Vec<(u8, u8, u8)> = mesh
            .iter()
            .filter(|e| e.name == MERGED_NAME)
            .map(|e| (e.col, e.cols, e.usage))
            .collect();
        assert_eq!(merged, vec![(0, 4, 0xF)]);
        let parts: Vec<(u8, u8, Option<u32>)> = mesh
            .iter()
            .filter(|e| e.name == PART_NAME)
            .map(|e| (e.col, e.cols, e.row))
            .collect();
        assert_eq!(parts, vec![(0, 2, Some(15)), (3, 1, Some(15))]);
    }

    /// Elements of one row are merged only where the pixel shader declares
    /// them alike in one row too, and of one component type.
    #[test]
    fn rows_merge_only_where_both_stages_share_them() {
        let outputs = vec![
            element("SV_Position", 0, 3, 0, 0, 4),
            element("TEXCOORD", 0, 0, 1, 0, 3),
            element("TEXCOORD", 1, 0, 1, 3, 1),
            element("TEXCOORD", 2, 0, 2, 0, 3),
            element("COLOR", 0, 0, 2, 3, 1),
        ];
        let mut outputs = outputs;
        outputs[4].comp = 5;
        let reads: FxHashMap<Semantic, u8> = outputs[1..]
            .iter()
            .map(|e| (semantic(e), span(e)))
            .collect();
        let layout = plan_layout(&reads, &outputs, &outputs[1..], &[]);
        assert_eq!(
            layout.merged,
            vec![vec![
                ("TEXCOORD".to_string(), 0),
                ("TEXCOORD".to_string(), 1)
            ]]
        );
        // The pixel shader has TEXCOORD1 in a row of its own.
        let mut pixel = outputs[1..].to_vec();
        pixel[1].row = Some(7);
        pixel[1].col = 3;
        assert!(plan_layout(&reads, &outputs, &pixel, &[]).merged.is_empty());
    }

    #[test]
    fn idle_clip_is_removed_only_when_the_pixel_shader_does_not_read_it() {
        use crate::native::{HwStage, MeshIo, NativeProgram, StageIo};

        let outputs = [
            element("SV_Position", 0, 3, 0, 0, 4),
            element("SV_ClipDistance", 0, 6, 1, 0, 2),
        ];
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_02F3,    // v_mov_b32 v1, -1.0
            0xF800_08D3,    // exp pos1 v0, v1, off, off done
            0x0000_0100,
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ms(MeshIo {
                outputs: vec![],
                clip_cntl: 0,
                threads: 32,
                max_vertices: 32,
                max_primitives: 32,
                topology: 2,
                lds_bytes: 0,
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            float_mode: None,
        };
        let program = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let io = crate::io::raise(&program, &native).unwrap();
        assert_eq!(
            idle_clip(&program, &io, &outputs),
            [(semantic(&outputs[1]), 0b10)]
        );

        let unread = SigElement {
            usage: 0,
            ..outputs[1].clone()
        };
        let inputs = [unread.clone()];
        let keep = KeptOutputs::plan(&outputs, &inputs, &[], &inputs, &program, &io).unwrap();
        let mut mesh = outputs.to_vec();
        let mut pixel = inputs.to_vec();
        keep.apply_mesh(&mut mesh);
        keep.apply_pixel(&mut pixel);
        assert_eq!((mesh[1].col, mesh[1].cols), (1, 1));
        assert_eq!((pixel[0].col, pixel[0].cols), (1, 1));
        assert_eq!(distance_channel(&outputs, &mesh, 0), None);
        assert_eq!(distance_channel(&outputs, &mesh, 1), Some((1, 0)));

        let read = SigElement { usage: 1, ..unread };
        let keep = KeptOutputs::plan(&outputs, &inputs, &[], &[read], &program, &io).unwrap();
        let mut mesh = outputs.to_vec();
        keep.apply_mesh(&mut mesh);
        assert_eq!(mesh, outputs);

        let mut all_idle = native;
        all_idle.code[4..8].copy_from_slice(&0x7E02_0280u32.to_le_bytes()); // v_mov_b32 v1, 0
        let program = crate::ir::build(&all_idle.code, all_idle.wave64, all_idle.vgprs).unwrap();
        let io = crate::io::raise(&program, &all_idle).unwrap();
        let keep = KeptOutputs::plan(&outputs, &inputs, &[], &inputs, &program, &io).unwrap();
        let mut mesh = outputs.to_vec();
        keep.apply_mesh(&mut mesh);
        assert_eq!(mesh, outputs[..1]);
        assert_eq!(vertex_bytes(&mesh), 16);
    }

    /// The order found is the smallest of all orders, and among those it
    /// keeps the given order of equal widths.
    #[test]
    fn the_fitted_order_is_the_smallest() {
        fn orders(n: usize) -> Vec<Vec<usize>> {
            fn go(k: usize, a: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
                if k <= 1 {
                    out.push(a.clone());
                    return;
                }
                for i in 0..k {
                    go(k - 1, a, out);
                    a.swap(if k.is_multiple_of(2) { i } else { 0 }, k - 1);
                }
            }
            let mut out = Vec::new();
            go(n, &mut (0..n).collect(), &mut out);
            out
        }
        let size = |start: u32, widths: &[u8], order: &[usize]| {
            order
                .iter()
                .fold(start, |at, &i| mesh_size::after(at, widths[i]))
        };
        let cases: [(u32, &[u8]); 6] = [
            (16, &[4, 3, 3, 2]),
            (32, &[4, 4, 3, 3, 3, 2, 1, 2]),
            (32, &[4, 3, 3, 1, 2, 1, 1]),
            (16, &[3, 4, 4, 1]),
            (0, &[3, 4, 1, 2, 3, 4]),
            (32, &[3, 3, 3, 4, 1, 2, 2]),
        ];
        for (start, widths) in cases {
            let order = fitted_order(start, widths);
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(
                sorted,
                (0..widths.len()).collect::<Vec<usize>>(),
                "{order:?}"
            );
            let least = orders(widths.len())
                .iter()
                .map(|o| size(start, widths, o))
                .min()
                .expect("an order");
            assert_eq!(
                size(start, widths, &order),
                least,
                "{start} {widths:?}: {order:?}"
            );
            for (i, a) in order.iter().enumerate() {
                for b in &order[i + 1..] {
                    assert!(widths[*a] != widths[*b] || a < b, "{order:?}");
                }
            }
        }
        // Widths that waste nothing in the given order keep it.
        assert_eq!(fitted_order(16, &[4, 4, 2, 1, 1]), vec![0, 1, 2, 3, 4]);
    }
}
