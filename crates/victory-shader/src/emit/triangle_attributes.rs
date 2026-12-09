use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::rect::load_vertex_channel;
use super::shader::{Geometry, Shader};
use super::{HostShader, read_pixel_inputs, signature, vertex_output_interpolation};
use crate::{Container, FourCC, ShaderError};

const PREFIX: &str = "VICTORYAVV_";
const MAX_ROWS: u32 = 32;

/// The fragment and geometry DXIL for one specific vertex shader. The
/// geometry stage copies each requested channel from vertex 0, 1, or 2
/// into a flat varying shared by all three emitted vertices.
pub struct TriangleAttributeShaders {
    pub fragment: HostShader,
    pub geometry_dxil: Vec<u8>,
}

pub(super) fn is_linked_semantic(name: &str) -> bool {
    name.get(..PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(PREFIX))
}

pub(super) fn link_input(
    inputs: &mut Vec<SigElement>,
    source: usize,
    vertex: u8,
) -> Result<usize, &'static str> {
    let input = &inputs[source];
    if input.kind != 0 || !matches!(input.comp, 4 | 5 | 9) {
        return Err("per-vertex input is not a 32-bit user varying");
    }
    let name = format!("{PREFIX}{}", input.name);
    let index = input
        .index
        .checked_mul(3)
        .and_then(|index| index.checked_add(u32::from(vertex)))
        .ok_or("per-vertex semantic index overflows")?;
    if let Some(id) = inputs
        .iter()
        .position(|e| e.name == name && e.index == index)
    {
        if inputs[id].cols != input.cols || inputs[id].comp != input.comp {
            return Err("conflicting per-vertex inputs for one semantic");
        }
        return Ok(id);
    }

    let row = inputs
        .iter()
        .filter_map(|e| e.row)
        .max()
        .map_or(0, |row| row.saturating_add(1));
    if row >= MAX_ROWS {
        return Err("per-vertex inputs exceed the fragment signature limit");
    }
    let id = inputs.len();
    inputs.push(SigElement {
        name,
        index,
        kind: 0,
        comp: input.comp,
        interp: 1,
        row: Some(row),
        col: 0,
        cols: input.cols,
        usage: 0,
        half: false,
    });
    Ok(id)
}

pub(super) fn link(
    vertex: &HostShader,
    fragment: HostShader,
) -> Result<TriangleAttributeShaders, ShaderError> {
    let vertex = Container::parse(&vertex.dxil)?;
    let pixel = Container::parse(&fragment.dxil)?;
    let outputs = vertex.part(FourCC::OSG1).ok_or(ShaderError::Malformed(
        "vertex shader has no output signature",
    ))?;
    let inputs = pixel.part(FourCC::ISG1).ok_or(ShaderError::Malformed(
        "fragment shader has no input signature",
    ))?;
    let mut outputs = signature(outputs.data)?;
    let inputs = read_pixel_inputs(inputs.data)?;
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    if inputs.iter().any(|e| e.kind == 10 && e.usage != 0) {
        return Err(unsupported("primitive ID in a triangle attribute pipeline"));
    }
    if !outputs
        .iter()
        .any(|e| e.kind == 3 && e.comp == 9 && e.col == 0 && e.cols == 4)
    {
        return Err(unsupported(
            "triangle stage without a four-component vertex position",
        ));
    }
    for e in &mut outputs {
        if e.row.is_none_or(|row| row >= MAX_ROWS) || is_linked_semantic(&e.name) {
            return Err(unsupported(
                "vertex shader output cannot feed the triangle stage",
            ));
        }
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
        e.usage = (1 << e.cols) - 1;
    }
    if let Some(psv) = vertex.part(FourCC::PSV0) {
        vertex_output_interpolation(psv.data, &mut outputs)?;
    }

    let mut s = Shader::new(false);
    s.geometry = Some(Geometry { max_vertices: 3 });
    s.inputs = outputs.clone();
    let mut linked = Vec::new();
    let mut row = outputs.iter().filter_map(|e| e.row).max().unwrap_or(0) + 1;
    for input in &inputs {
        let Some(name) = input.name.strip_prefix(PREFIX) else {
            continue;
        };
        let index = input.index / 3;
        let mut matches =
            s.inputs.iter().enumerate().filter(|(_, e)| {
                e.kind == 0 && e.name.eq_ignore_ascii_case(name) && e.index == index
            });
        let Some((source, element)) = matches.next() else {
            return Err(unsupported(
                "vertex shader lacks the requested per-vertex semantic",
            ));
        };
        if matches.next().is_some() || element.comp != input.comp || element.cols < input.cols {
            return Err(unsupported(
                "vertex shader output does not match the per-vertex semantic",
            ));
        }
        if row >= MAX_ROWS {
            return Err(unsupported(
                "per-vertex outputs exceed the geometry signature limit",
            ));
        }
        linked.push((source, input.index % 3));
        outputs.push(SigElement {
            row: Some(row),
            interp: 1,
            usage: (1 << input.cols) - 1,
            ..input.clone()
        });
        row += 1;
    }
    if linked.is_empty() {
        return Err(unsupported(
            "fragment shader has no per-vertex input to link",
        ));
    }
    s.outputs = outputs;
    let block = s.entry;
    let stream = s.m.i8(0);
    for vertex in 0..3 {
        let channels = (0..s.inputs.len())
            .map(|id| (id, vertex))
            .chain(linked.iter().copied());
        for (id, (source, vertex)) in channels.enumerate() {
            let name = if s.outputs[id].comp == 9 {
                "storeOutput.f32"
            } else {
                "storeOutput.i32"
            };
            for col in 0..s.outputs[id].cols {
                let value = load_vertex_channel(&mut s, source, col, vertex);
                let args = [s.m.i32(id as u32), s.m.i32(0), s.m.i8(col), value];
                s.op(block, name, Attr::NoUnwind, s.t.void, 5, &args);
            }
        }
        s.op(block, "emitStream", Attr::NoUnwind, s.t.void, 97, &[stream]);
    }
    s.m.terminate(block, Term::Ret);
    Ok(TriangleAttributeShaders {
        fragment,
        geometry_dxil: s.finish(),
    })
}
