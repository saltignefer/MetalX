//! The PC container around emitted DXIL: feature flags (`SFI0`), the
//! signatures (`ISG1`, `OSG1`), pipeline state validation (`PSV0`) and the
//! program (`DXIL`), laid out as validator version 1.6 lays them out, plus
//! the container hash that D3D12 checks.

/// One signature element: one row (D3D12 links stages by semantic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SigElement {
    pub name: String,
    pub index: u32,
    /// DXIL semantic kind (0 arbitrary, 1 vertex id, 3 position, 16 target...).
    pub kind: u8,
    /// DXIL component type (4 i32, 5 u32, 9 f32, 1 i1).
    pub comp: u8,
    /// DXIL interpolation mode (0 for none).
    pub interp: u8,
    /// Start row, if the element has a register.
    pub row: Option<u32>,
    pub col: u8,
    pub cols: u8,
    /// Components read (inputs) or written (outputs), relative to `col`.
    pub usage: u8,
    /// 16-bit on the console (declared 32-bit here).
    pub half: bool,
}

impl SigElement {
    fn system_value(&self) -> u32 {
        match self.kind {
            1 => 6,  // vertex id
            2 => 8,  // instance id
            3 => 1,  // position
            4 => 4,  // render target array index
            5 => 5,  // viewport array index
            6 => 2,  // clip distance
            7 => 3,  // cull distance
            10 => 7, // primitive id
            12 => 10,
            13 => 9, // front face
            14 => 66,
            15 => 70,
            16 => 64, // target
            17 => 65, // depth
            18 => 68,
            19 => 67,
            20 => 69,
            28 => 23, // barycentrics
            30 => 25, // cull primitive
            _ => 0,
        }
    }

    fn sig_comp(&self) -> u32 {
        match self.comp {
            1 | 5 => 1, // bool and u32
            4 => 2,
            9 => 3,
            _ => 0,
        }
    }

    fn mask(&self) -> u8 {
        ((1u8 << self.cols) - 1) << self.col
    }
}

/// Orders mesh output members from widest to narrowest. Metal Shader
/// Converter keeps their order in the generated mesh type, where placing a
/// narrow member before a vector can add alignment padding to every vertex.
/// The semantic and register coordinates used for stage linkage stay intact.
pub(crate) fn order_mesh_outputs(outputs: &mut [SigElement]) {
    outputs.sort_by_key(|element| std::cmp::Reverse(element.cols));
}

/// Orders the remaining fields to minimize the measured Metal record size.
pub(crate) fn pack_metal_mesh_outputs(outputs: &mut [SigElement], vertex: bool) {
    use super::mesh_size;
    let fixed = |e: &SigElement| e.row.is_none() || vertex && e.kind == 3;
    let start = if vertex {
        mesh_size::fixed_bytes(outputs.iter().filter(|e| e.row.is_some()).map(|e| e.kind))
    } else {
        0
    };
    let fields: Vec<_> = outputs.iter().filter(|e| !fixed(e)).cloned().collect();
    let widths: Vec<_> = fields.iter().map(|e| e.cols).collect();
    let order = super::lower::fitted_order(start, &widths);
    for (element, index) in outputs.iter_mut().filter(|e| !fixed(e)).zip(order) {
        *element = fields[index].clone();
    }
}

fn same_varying(a: &SigElement, b: &SigElement) -> bool {
    a.kind == 0 && b.kind == 0 && a.index == b.index && a.name.eq_ignore_ascii_case(&b.name)
}

pub(crate) struct ChannelTrim {
    original: SigElement,
    runs: Vec<ChannelRun>,
}

struct ChannelRun {
    first: u8,
    width: u8,
    name: String,
    index: u32,
}

/// Keep exactly the user channels the fragment reads. Disjoint runs have
/// distinct semantics so neither the producer nor the consumer needs to
/// declare the intervening channels. Original register coordinates still
/// identify the guest's exports and interpolations during lowering.
pub(crate) fn mesh_channel_trims(
    outputs: &[SigElement],
    pixel: &[SigElement],
) -> Vec<ChannelTrim> {
    let mut name = "VICTORY_MESH_CHANNEL".to_owned();
    while outputs.iter().chain(pixel).any(|e| e.name.eq_ignore_ascii_case(&name)) {
        name.push('_');
    }
    let mut next_index = 0;
    let mut trims = Vec::new();
    for output in outputs {
        if outputs.iter().filter(|e| same_varying(output, e)).count() != 1 {
            continue;
        }
        let mut matches = pixel.iter().filter(|e| same_varying(output, e));
        let Some(input) = matches.next() else { continue };
        if matches.next().is_some() || input.cols > output.cols || input.comp != output.comp {
            continue;
        }
        let full = (1u8 << output.cols) - 1;
        if input.usage == full || input.usage & !full != 0 {
            continue;
        }
        let mut live = input.usage;
        let mut runs = Vec::new();
        while live != 0 {
            let first = live.trailing_zeros() as u8;
            let width = (live >> first).trailing_ones() as u8;
            live &= !(((1u8 << width) - 1) << first);
            let (name, index) = if runs.is_empty() && live == 0 {
                (output.name.clone(), output.index)
            } else {
                let index = next_index;
                next_index += 1;
                (name.clone(), index)
            };
            runs.push(ChannelRun { first, width, name, index });
        }
        trims.push(ChannelTrim { original: output.clone(), runs });
    }
    trims
}

pub(crate) fn trim_channels(elements: &mut Vec<SigElement>, trims: &[ChannelTrim]) {
    for element in std::mem::take(elements) {
        let Some(trim) = trims.iter().find(|trim| same_varying(&element, &trim.original)) else {
            elements.push(element);
            continue;
        };
        elements.extend(trim.runs.iter().map(|run| SigElement {
            name: run.name.clone(),
            index: run.index,
            col: element.col + run.first,
            cols: run.width,
            usage: (element.usage >> run.first) & ((1u8 << run.width) - 1),
            ..element.clone()
        }));
    }
}

/// Drop user varyings the paired pixel shader never reads. Keep system values
/// for the rasterizer, and preserve the semantic and component numbering of
/// every varying the pixel shader reads.
pub(crate) fn prune_mesh_outputs(outputs: &mut Vec<SigElement>, pixel_inputs: &[SigElement]) {
    outputs.retain(|output| {
        output.kind != 0 || pixel_inputs.iter().any(|input| {
            input.usage != 0 && same_varying(input, output)
        })
    });
}

/// Gives the elements of a row whose interpolation mode nothing decided
/// (float elements, unless `read` and read) the mode the row's other
/// elements agree on: DXIL wants one mode per row, and the console's
/// signature, packed by the source's modes, had one (an int or a system
/// value beside a float means the float was `nointerpolation`).
/// (After VIctory 13091f6e.)
pub(crate) fn same_mode_per_row(elements: &mut [SigElement], read: bool) {
    let free = |e: &SigElement| e.kind == 0 && e.comp == 9 && !(read && e.usage != 0);
    let mut rows: Vec<u32> = elements.iter().filter_map(|e| e.row).collect();
    rows.sort_unstable();
    rows.dedup();
    for row in rows {
        let decided = |e: &&SigElement| e.row == Some(row) && !free(e) && e.interp != 0;
        let mut modes = elements.iter().filter(decided).map(|e| e.interp);
        let Some(mode) = modes.next() else { continue };
        if modes.any(|m| m != mode) {
            continue;
        }
        let undecided = |e: &&mut SigElement| e.row == Some(row) && free(e);
        for e in elements.iter_mut().filter(undecided) {
            e.interp = mode;
        }
    }
}

/// `ISG1`/`OSG1`: 32-byte rows, then the names.
pub(crate) fn signature(elements: &[SigElement], input: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((elements.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    // Validator 1.6 writes one name per element in element order, repeats
    // included, except that system values share theirs (it keys names by
    // the semantic's string, which is one static string per system value);
    // the rows sorted by register (unallocated last).
    let mut offsets: Vec<u32> = Vec::new();
    let mut next = 8 + 32 * elements.len() as u32;
    let mut names = Vec::new();
    for (i, e) in elements.iter().enumerate() {
        let shared = (e.kind != 0)
            .then(|| (0..i).find(|&j| elements[j].kind == e.kind))
            .flatten();
        match shared {
            Some(j) => offsets.push(offsets[j]),
            None => {
                offsets.push(next);
                next += e.name.len() as u32 + 1;
                names.push(&e.name);
            }
        }
    }
    let mut order: Vec<usize> = (0..elements.len()).collect();
    order.sort_by_key(|&i| (elements[i].row.unwrap_or(u32::MAX), offsets[i]));
    for i in order {
        let (e, offset) = (&elements[i], offsets[i]);
        let used = e.usage << e.col;
        let rw = if input { used } else { !used & 0xf };
        for v in [
            0,
            offset,
            e.index,
            e.system_value(),
            e.sig_comp(),
            e.row.unwrap_or(u32::MAX),
        ] {
            out.extend(v.to_le_bytes());
        }
        out.extend([e.mask(), rw, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    for name in names {
        out.extend(name.as_bytes());
        out.push(0);
    }
    out
}

/// Color targets with at least one written component in an OSG1 signature.
pub(crate) fn color_targets(data: &[u8]) -> Option<u8> {
    let word = |offset| crate::dxbc::u32_at(data, offset).ok();
    let count = word(0)? as usize;
    let base = word(4)? as usize;
    let rows = data.get(base..)?.get(..count.checked_mul(32)?)?;
    let mut targets = 0;
    for row in rows.chunks_exact(32) {
        let kind = crate::dxbc::u32_at(row, 12).ok()?;
        let index = crate::dxbc::u32_at(row, 8).ok()?;
        // In an output signature the second mask names unwritten components.
        if kind == 64 && index < 8 && row[24] & !row[25] != 0 {
            targets |= 1 << index;
        }
    }
    Some(targets)
}

/// The most a mesh shader's outputs may take, in bytes (D3D12).
pub(crate) const MESH_OUTPUT_LIMIT: u64 = 32 * 1024;

/// A mesh shader's output size as the DXIL validator measures it against
/// [`MESH_OUTPUT_LIMIT`]: 4 bytes per component of every vertex element
/// and primitive element, times the maxima rounded up to multiples of 32.
pub(crate) fn mesh_output_bytes(
    vertex: &[SigElement],
    primitive: &[SigElement],
    max_vertices: u32,
    max_primitives: u32,
) -> u64 {
    let scalars = |els: &[SigElement]| els.iter().map(|e| u64::from(e.cols)).sum::<u64>();
    let align = |n: u32| u64::from(n).next_multiple_of(32);
    4 * (scalars(vertex) * align(max_vertices) + scalars(primitive) * align(max_primitives))
}

/// AGX mesh storage from MSC's AIR output order.
pub(crate) fn metal_mesh_output_bytes(
    vertex: &[SigElement],
    primitive: &[SigElement],
    max_vertices: u32,
    max_primitives: u32,
) -> u64 {
    use super::mesh_size;
    let record = |elements: &[SigElement], vertex| {
        let allocated = elements
            .iter()
            .filter(|e| e.row.is_some())
            .map(|e| (e.kind, e.cols));
        mesh_size::record_bytes(allocated, vertex)
    };
    mesh_size::total_bytes(
        record(vertex, true),
        record(primitive, false),
        max_vertices,
        max_primitives,
    )
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 4 raw SRV, 7 raw UAV.
    pub kind: u32,
    pub space: u32,
    pub register: u32,
    /// DXIL resource kind (13 cbuffer, 14 sampler).
    pub dxil_kind: u32,
}

pub(crate) struct Psv<'a> {
    /// PSV shader kind: 0 pixel, 1 vertex, 2 geometry, 5 compute.
    pub stage: u8,
    /// Vertex: writes `SV_Position`. Pixel: writes depth.
    pub flag: bool,
    pub inputs: &'a [SigElement],
    pub outputs: &'a [SigElement],
    /// Mesh: per-primitive outputs.
    pub prims: &'a [SigElement],
    /// Mesh: its state and the group-shared bytes it declares.
    pub mesh: Option<(super::shader::Mesh, u32)>,
    /// Geometry (triangles in, triangle strips out on stream 0): its
    /// maximum vertex count. `flag`: writes `SV_Position`.
    pub geometry: Option<u32>,
    pub bindings: &'a [Binding],
    /// Compute: thread-group size and required wave size.
    pub threads: [u32; 3],
    pub wave_size: Option<u32>,
}

/// `PSV0` with runtime info version 2 (validator 1.6).
pub(crate) fn psv(p: &Psv) -> Vec<u8> {
    let vectors = |els: &[SigElement]| {
        els.iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0)
    };
    let (in_vectors, out_vectors) = (vectors(p.inputs), vectors(p.outputs));
    let mut out = Vec::new();
    let u32s = |out: &mut Vec<u8>, vs: &[u32]| {
        for v in vs {
            out.extend(v.to_le_bytes());
        }
    };
    u32s(&mut out, &[48]);
    let mut info = [0u8; 48];
    info[0] = u8::from(p.flag);
    if p.stage == 0 {
        // PSInfo.SampleFrequency: an input interpolated per sample, or the
        // sample index.
        info[1] = u8::from(
            p.inputs
                .iter()
                .any(|e| matches!(e.interp, 6 | 7) || e.kind == 12),
        );
    }
    let (min, max) = p.wave_size.map_or((0, u32::MAX), |n| (n, n));
    info[16..20].copy_from_slice(&min.to_le_bytes());
    info[20..24].copy_from_slice(&max.to_le_bytes());
    info[24] = p.stage;
    for (k, n) in p.threads.into_iter().enumerate() {
        info[36 + 4 * k..40 + 4 * k].copy_from_slice(&n.to_le_bytes());
    }
    info[28] = p.inputs.len() as u8;
    info[29] = p.outputs.len() as u8;
    info[31] = in_vectors as u8;
    info[32] = out_vectors as u8;
    if let Some((mesh, shared)) = p.mesh {
        info[0..4].copy_from_slice(&shared.to_le_bytes());
        info[12..14].copy_from_slice(&(mesh.max_vertices as u16).to_le_bytes());
        info[14..16].copy_from_slice(&(mesh.max_primitives as u16).to_le_bytes());
        info[26] = vectors(p.prims) as u8;
        info[27] = mesh.topology;
        info[30] = p.prims.len() as u8;
    }
    if let Some(max_vertices) = p.geometry {
        // Input primitive (3: triangles), output topology (5: triangle
        // strips), stream mask, position written; the vertex maximum.
        info[0..4].copy_from_slice(&3u32.to_le_bytes());
        info[4..8].copy_from_slice(&5u32.to_le_bytes());
        info[8..12].copy_from_slice(&1u32.to_le_bytes());
        info[12] = u8::from(p.flag);
        info[26..28].copy_from_slice(&(max_vertices as u16).to_le_bytes());
    }
    out.extend(info);
    u32s(&mut out, &[p.bindings.len() as u32]);
    if !p.bindings.is_empty() {
        u32s(&mut out, &[24]);
        for b in p.bindings {
            u32s(
                &mut out,
                &[b.kind, b.space, b.register, b.register, b.dxil_kind, 0],
            );
        }
    }
    // Names of arbitrary semantics (system values use ""), then indices.
    let mut strings = vec![0u8];
    let mut indices: Vec<u32> = Vec::new();
    let mut elements = Vec::new();
    for e in p.inputs.iter().chain(p.outputs).chain(p.prims) {
        let name = if e.kind == 0 {
            let needle: Vec<u8> = e.name.bytes().chain([0]).collect();
            match find(&strings, &needle) {
                Some(at) => at,
                None => {
                    strings.extend(&needle);
                    strings.len() - needle.len()
                }
            }
        } else {
            0
        };
        let index = match indices.iter().position(|&i| i == e.index) {
            Some(at) => at,
            None => {
                indices.push(e.index);
                indices.len() - 1
            }
        };
        let (start, alloc) = match e.row {
            Some(r) => (r as u8, 0x40 | (e.col << 4)),
            None => (0, 0),
        };
        elements.push((name as u32, index as u32, start, e.cols | alloc, e));
    }
    strings.resize(strings.len().next_multiple_of(4), 0);
    u32s(&mut out, &[strings.len() as u32]);
    out.extend(&strings);
    u32s(&mut out, &[indices.len() as u32]);
    u32s(&mut out, &indices);
    if !elements.is_empty() {
        u32s(&mut out, &[16]);
        for (name, index, start, cols, e) in elements {
            u32s(&mut out, &[name, index]);
            out.extend([1, start, cols, e.kind, e.sig_comp() as u8, e.interp, 0, 0]);
        }
    }
    // Input-to-output dependencies, as the view-id state declares them:
    // every output scalar on every input scalar.
    if in_vectors > 0 && out_vectors > 0 {
        let scalars = |els: &[SigElement]| {
            els.iter()
                .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                .max()
                .unwrap_or(0)
        };
        let (ni, no) = (scalars(p.inputs), scalars(p.outputs));
        let per = (out_vectors * 4).div_ceil(32);
        for i in 0..in_vectors * 4 {
            for k in 0..per {
                let bits = if i < ni {
                    no.saturating_sub(32 * k).min(32)
                } else {
                    0
                };
                let mask = if bits == 32 {
                    u32::MAX
                } else {
                    (1u32 << bits) - 1
                };
                u32s(&mut out, &[mask]);
            }
        }
    }
    out
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// The container: parts in order, hashed.
pub(crate) fn build(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend(b"DXBC");
    out.extend([0; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend((offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in parts {
        out.extend(*fourcc);
        out.extend((d.len() as u32).to_le_bytes());
        out.extend(*d);
    }
    let digest = hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    out
}

/// The container hash D3D12 checks: MD5 whose last block carries the bit
/// count first and `2 × bytes + 1` last instead of standard padding.
pub(crate) fn hash(data: &[u8]) -> [u8; 16] {
    let len = data.len();
    let left = len % 64;
    let mut tail = Vec::with_capacity(128);
    if left < 56 {
        tail.extend(((len as u32) << 3).to_le_bytes());
        tail.extend(&data[len - left..]);
        tail.push(0x80);
        tail.resize(60, 0);
    } else {
        tail.extend(&data[len - left..]);
        tail.push(0x80);
        tail.resize(64, 0);
        tail.extend(((len as u32) << 3).to_le_bytes());
        tail.resize(124, 0);
    }
    tail.extend(((len as u32) << 1 | 1).to_le_bytes());
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    for block in data[..len - left]
        .as_chunks::<64>()
        .0
        .iter()
        .chain(tail.as_chunks::<64>().0)
    {
        md5_block(&mut state, block);
    }
    let mut out = [0; 16];
    for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        o.copy_from_slice(&s.to_le_bytes());
    }
    out
}

/// The `HASH` part D3DMetal keys its compiled shader cache on: 4 zero flag
/// bytes followed by the 16-byte container MD5 digest of the `DXIL` payload.
pub(crate) fn shader_hash(dxil: &[u8]) -> [u8; 20] {
    let mut out = [0u8; 20];
    out[4..20].copy_from_slice(&hash(dxil));
    out
}

fn md5_block(state: &mut [u32; 4], block: &[u8; 64]) {
    const S: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
    let x: Vec<u32> = block
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let [mut a, mut b, mut c, mut d] = *state;
    for i in 0..64 {
        let (f, g) = match i / 16 {
            0 => ((b & c) | (!b & d), i),
            1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let k = ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
        let rotated = a
            .wrapping_add(f)
            .wrapping_add(k)
            .wrapping_add(x[g])
            .rotate_left(S[(i / 16) * 4 + i % 4]);
        (a, b, c, d) = (d, b.wrapping_add(rotated), b, c);
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d]) {
        *s = s.wrapping_add(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_vertex_outputs_preserve_name_order_and_declared_interpolation() {
        let integer = SigElement {
            name: "TEXCOORD".into(),
            index: 1,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(0),
            col: 2,
            cols: 2,
            usage: 3,
            half: false,
        };
        let flat_float = SigElement {
            name: "COLOR".into(),
            index: 0,
            comp: 9,
            col: 0,
            ..integer.clone()
        };
        let smooth_float = SigElement {
            index: 2,
            row: Some(1),
            interp: 2,
            comp: 9,
            ..integer.clone()
        };
        let outputs = [integer, flat_float, smooth_float];
        let mut recovered = super::super::signature(&signature(&outputs, false)).unwrap();
        // DXC orders the row by semantic-name offset even though TEXCOORD
        // occupies z/w and COLOR occupies x/y.
        assert_eq!(recovered[0].name, "TEXCOORD");
        assert_eq!(recovered[1].name, "COLOR");
        // PSV records can be in a different order again.
        let psv = psv(&Psv {
            stage: 1,
            flag: false,
            inputs: &[],
            outputs: &[outputs[2].clone(), outputs[1].clone(), outputs[0].clone()],
            prims: &[],
            mesh: None,
            geometry: None,
            bindings: &[],
            threads: [0; 3],
            wave_size: None,
        });
        recovered[1].interp = 2;
        super::super::vertex_output_interpolation(&psv, &mut recovered).unwrap();
        assert_eq!(recovered.iter().map(|e| e.interp).collect::<Vec<_>>(), [1, 1, 2]);
        assert!(super::super::vertex_output_interpolation(&psv[..psv.len() - 1], &mut recovered)
            .is_err());
    }

    fn el(name: &str, kind: u8, comp: u8, interp: u8, row: u32, col: u8, usage: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col,
            cols: 1,
            usage,
            half: false,
        }
    }

    #[test]
    fn color_targets_only_include_written_render_targets() {
        let outputs = [
            el("SV_Target", 16, 9, 0, 0, 0, 1),
            SigElement { index: 1, ..el("SV_Target", 16, 9, 0, 1, 2, 1) },
            SigElement { index: 2, ..el("SV_Target", 16, 9, 0, 2, 0, 0) },
            el("SV_Depth", 17, 9, 0, 3, 0, 1),
        ];
        let sig = signature(&outputs, false);
        assert_eq!(color_targets(&sig), Some(0b11));
        assert_eq!(color_targets(&sig[..8]), None);
    }

    #[test]
    fn mesh_outputs_put_wide_members_first_and_keep_linkage() {
        let make = |i, cols| SigElement {
            index: i,
            cols,
            ..el("TEXCOORD", 0, 9, 2, i, 0, (1 << cols) - 1)
        };
        let original = [make(0, 1), make(1, 4), make(2, 2), make(3, 4), make(4, 3)];
        let mut ordered = original.clone();
        order_mesh_outputs(&mut ordered);
        assert_eq!(ordered, [1, 3, 4, 2, 0].map(|i| original[i].clone()));
        // The name table can move, but the decoded DXBC rows stay the same.
        let read = |elements: &[SigElement]| super::super::signature(&signature(elements, false)).unwrap();
        assert_eq!(read(&ordered), read(&original));
    }

    #[test]
    fn metal_mesh_budget_includes_padding_and_preserves_the_pixel_interface() {
        let varying = |index, cols| SigElement {
            index,
            cols,
            ..el("TEXCOORD", 0, 9, 2, index + 1, 0, 0)
        };
        let mut outputs = vec![SigElement {
            cols: 4,
            ..el("SV_Position", 3, 9, 4, 0, 0, 0)
        }];
        let widths = [4, 4, 4, 4, 3, 1, 3, 1, 3, 1, 4, 3, 1, 3, 1, 4, 4, 3, 1];
        outputs.extend(
            widths.into_iter().enumerate().map(|(i, w)| varying(i as u32, w)),
        );
        assert_eq!(mesh_output_bytes(&outputs, &[], 128, 128), 28_672);
        assert_eq!(metal_mesh_output_bytes(&outputs, &[], 128, 128), 35_840);
        order_mesh_outputs(&mut outputs);
        assert_eq!(metal_mesh_output_bytes(&outputs, &[], 128, 128), 29_184);
        assert_eq!(metal_mesh_output_bytes(&outputs, &[], 143, 128), 32_832);
        let primitive = [varying(0, 4), varying(1, 3), varying(2, 2), varying(3, 1)];
        assert_eq!(metal_mesh_output_bytes(&outputs, &primitive, 128, 127), 35_788);

        let mut live = varying(5, 1);
        live.name = "texcoord".into();
        live.usage = 1;
        let position = outputs[0].clone();
        let kept = outputs.iter()
            .find(|e| e.kind == 0 && e.index == 5)
            .unwrap()
            .clone();
        prune_mesh_outputs(&mut outputs, &[live]);
        assert_eq!(outputs, [position, kept]);
    }

    #[test]
    fn mesh_budget_accounts_for_clip_distance_storage_and_record_rounding() {
        let vertex = [
            SigElement { cols: 4, ..el("SV_Position", 3, 9, 4, 0, 0, 0xf) },
            SigElement { cols: 3, ..el("SV_ClipDistance", 6, 9, 2, 1, 0, 7) },
            SigElement { cols: 2, ..el("TEXCOORD", 0, 9, 2, 2, 0, 3) },
        ];
        let primitive = [
            SigElement { cols: 3, ..el("TEXCOORD", 0, 9, 1, 0, 0, 7) },
            el("SV_PrimitiveID", 10, 5, 1, 0, 3, 1),
        ];
        // DXIL rounds both counts to 32. AGX stores a 16-byte clip header
        // after position, aligns the clip field, and rounds vertices to 4.
        assert_eq!(mesh_output_bytes(&vertex, &primitive, 5, 7), 1_664);
        assert_eq!(metal_mesh_output_bytes(&vertex, &primitive, 5, 7), 560);
        assert_eq!(metal_mesh_output_bytes(&vertex, &primitive, 4, 7), 336);
    }

    #[test]
    fn mesh_varyings_keep_system_values_and_the_fragments_live_components() {
        let texture = SigElement { cols: 4, ..el("TEXCOORD", 0, 9, 2, 1, 0, 0xf) };
        let dead = SigElement { index: 1, ..texture.clone() };
        let clip = el("SV_ClipDistance", 6, 9, 0, 0, 0, 1);
        let mut primary = vec![texture.clone(), dead.clone(), clip.clone()];
        let mut pixel = vec![
            SigElement { name: "texcoord".into(), usage: 0b1000, ..texture },
            SigElement { usage: 0, ..dead },
        ];
        let trims = mesh_channel_trims(&primary, &pixel);
        prune_mesh_outputs(&mut primary, &pixel);
        trim_channels(&mut primary, &trims);
        trim_channels(&mut pixel, &trims);

        assert_eq!(primary.len(), 2);
        assert_eq!(primary[1], clip);
        assert_eq!((primary[0].col, primary[0].cols, primary[0].usage), (3, 1, 1));
        assert_eq!((pixel[0].col, pixel[0].cols, pixel[0].usage), (3, 1, 1));
        assert_eq!(pixel.len(), 1);
    }

    #[test]
    fn compact_mesh_preserves_every_live_channel_across_different_registers() {
        let varying = SigElement {
            cols: 4,
            ..el("TEXCOORD", 0, 9, 2, 7, 0, 0xf)
        };
        let primitive = SigElement {
            index: 1,
            interp: 1,
            ..varying.clone()
        };
        let position = SigElement { cols: 4, ..el("SV_Position", 3, 9, 4, 0, 0, 0xf) };
        let primitive_id = el("SV_PrimitiveID", 10, 5, 1, 1, 0, 1);
        for usage in 0..16u8 {
            let mut vertex = vec![position.clone(), varying.clone()];
            let mut prims = vec![primitive_id.clone(), primitive.clone()];
            let mut inputs = vec![
                SigElement { row: Some(2), usage, ..varying.clone() },
                SigElement { row: Some(3), usage, ..primitive.clone() },
                primitive_id.clone(),
            ];
            let all = [vertex.clone(), prims.clone()].concat();
            let trims = mesh_channel_trims(&all, &inputs);
            trim_channels(&mut vertex, &trims);
            trim_channels(&mut prims, &trims);
            trim_channels(&mut inputs, &trims);
            assert_eq!(vertex[0], position);
            assert_eq!(prims[0], primitive_id);
            assert_eq!(inputs.last(), Some(&primitive_id));
            for (output, input_row) in [(&vertex[1..], 2), (&prims[1..], 3)] {
                let mask = output.iter().fold(0, |mask, e| mask | e.mask());
                assert_eq!(mask, usage);
                assert_eq!(output.iter().map(|e| u32::from(e.cols)).sum::<u32>(), usage.count_ones());
                for e in output {
                    let input = inputs.iter().find(|i| same_varying(i, e)).unwrap();
                    assert_eq!((input.row, input.col, input.cols, input.usage, input.comp, input.interp),
                               (Some(input_row), e.col, e.cols, e.usage, e.comp, e.interp));
                }
            }
        }
    }

    #[test]
    fn compact_mesh_removes_holes_and_fits_exactly_at_the_host_limit() {
        let varying = |index, cols| SigElement {
            index, cols,
            ..el("TEXCOORD", 0, 9, 2, index + 1, 0, (1 << cols) - 1)
        };
        let mut vertex = vec![SigElement {
            cols: 4,
            ..el("SV_Position", 3, 9, 4, 0, 0, 0xf)
        }];
        // 60 user scalars + position + primitive float2 exceeds the budget.
        vertex.extend((0..15).map(|index| varying(index, 4)));
        let mut prims = vec![varying(15, 2)];
        let mut inputs = vertex[1..].to_vec();
        inputs.extend(prims.clone());
        inputs[0].usage = 0b0101;
        assert_eq!(mesh_output_bytes(&vertex, &prims, 128, 128), 33_792);
        assert_eq!(metal_mesh_output_bytes(&vertex, &prims, 128, 128), 33_792);
        let trims = mesh_channel_trims(&[vertex.clone(), prims.clone()].concat(), &inputs);
        trim_channels(&mut vertex, &trims);
        trim_channels(&mut prims, &trims);
        pack_metal_mesh_outputs(&mut vertex, true);
        pack_metal_mesh_outputs(&mut prims, false);
        assert_eq!(mesh_output_bytes(&vertex, &prims, 128, 128), MESH_OUTPUT_LIMIT);
        assert_eq!(metal_mesh_output_bytes(&vertex, &prims, 128, 128), MESH_OUTPUT_LIMIT);
        assert!(metal_mesh_output_bytes(&vertex, &prims, 129, 128) > MESH_OUTPUT_LIMIT);
    }

    #[test]
    fn compact_mesh_uses_the_consumers_width_and_avoids_semantic_name_collisions() {
        let mut output = SigElement { cols: 4, ..el("TEXCOORD", 0, 9, 2, 4, 0, 0xf) };
        let mut input = SigElement { cols: 3, usage: 0b101, row: Some(5), ..output.clone() };
        let collision = el("victory_mesh_channel", 0, 9, 2, 6, 0, 1);
        let trims = mesh_channel_trims(&[output.clone(), collision.clone()], &[input.clone(), collision]);
        let mut outputs = vec![output.clone()];
        let mut inputs = vec![input.clone()];
        trim_channels(&mut outputs, &trims);
        trim_channels(&mut inputs, &trims);
        assert_eq!(outputs.iter().map(|e| e.col).collect::<Vec<_>>(), [0, 2]);
        assert!(outputs.iter().all(|e| !e.name.eq_ignore_ascii_case("victory_mesh_channel")));
        assert_ne!(outputs[0].index, outputs[1].index);
        assert!(outputs.iter().zip(&inputs).all(|(o, i)| same_varying(o, i)));
        // An ambiguous or differently typed semantic must be left intact.
        output.comp = 5;
        assert!(mesh_channel_trims(&[output.clone()], &[input.clone()]).is_empty());
        input.comp = 5;
        assert!(mesh_channel_trims(&[output.clone(), output], &[input]).is_empty());
    }

    #[test]
    fn mesh_field_order_fills_alignment_gaps_without_moving_signature_rows() {
        let element = |row, cols| SigElement { cols, ..el("TEXCOORD", 0, 9, 2, row, 0, 0) };
        let mut fields = vec![
            SigElement { cols: 4, ..el("SV_Position", 3, 9, 4, 0, 0, 0) },
            element(1, 4), element(2, 3), element(3, 2), element(4, 1),
        ];
        let original = fields.clone();
        let end = |els: &[SigElement]| els.iter().fold(0u32, |at, e| {
            let width = u32::from(e.cols);
            at.next_multiple_of(width) + width
        });
        assert_eq!(end(&fields), 15);
        pack_metal_mesh_outputs(&mut fields, true);
        assert_eq!(end(&fields), 14);
        fields.sort_by_key(|e| e.row);
        assert_eq!(fields, original);
    }

    /// An unread float beside the front face (constant) takes the row's
    /// mode; a read float keeps its own in an input signature; a row whose
    /// decided elements disagree, and other rows, are left alone.
    #[test]
    fn a_row_keeps_one_interpolation_mode() {
        let mut inputs = vec![
            el("TEXCOORD", 0, 9, 2, 0, 0, 0),
            el("SV_IsFrontFace", 13, 5, 1, 0, 1, 1),
            el("TEXCOORD", 0, 9, 2, 1, 0, 1),
            el("SV_IsFrontFace", 13, 5, 1, 1, 1, 1),
            el("COLOR", 0, 9, 2, 2, 0, 0),
            el("COLOR", 0, 4, 1, 2, 1, 1),
            el("COLOR", 0, 5, 4, 2, 2, 1),
            el("NORMAL", 0, 9, 2, 3, 0, 1),
        ];
        same_mode_per_row(&mut inputs, true);
        let modes: Vec<u8> = inputs.iter().map(|e| e.interp).collect();
        assert_eq!(modes, [1, 1, 2, 1, 2, 1, 4, 2]);
        // Outputs: what is written does not decide.
        let mut outputs = vec![el("TEXCOORD", 0, 9, 2, 0, 0, 1), el("TEXCOORD", 0, 5, 1, 0, 1, 1)];
        same_mode_per_row(&mut outputs, false);
        assert_eq!(outputs.iter().map(|e| e.interp).collect::<Vec<_>>(), [1, 1]);
    }

    #[test]
    fn md5_core_matches_the_standard() {
        // Standard MD5 of "abc" with standard padding, through md5_block.
        let mut block = b"abc".to_vec();
        block.push(0x80);
        block.resize(56, 0);
        block.extend(24u64.to_le_bytes());
        let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        md5_block(&mut state, block.as_slice().try_into().unwrap());
        let hex: String = state
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hex, "900150983cd24fb0d6963f7d28e17f72");
    }
}
