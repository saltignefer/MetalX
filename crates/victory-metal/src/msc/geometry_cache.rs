//! Keys and disk records for MSC's triangle geometry emulation.

use super::{
    Converted, ConvertedGeometry, ConvertedGeometryVertex, ConvertedVertex, GeometryConfig,
    RawParam, RootParam, Stage, StaticSampler, VertexInput,
};

const MAGIC: &[u8; 8] = b"VMSG0001";

fn key(stage: Stage, dxil: &[u8], options: &[u8; 32]) -> blake3::Hasher {
    let mut hash = blake3::Hasher::new();
    hash.update(MAGIC);
    hash.update(options);
    words(&mut hash, [stage as u32]);
    bytes(&mut hash, dxil);
    hash
}

fn words(hash: &mut blake3::Hasher, values: impl IntoIterator<Item = u32>) {
    for word in values {
        hash.update(&word.to_le_bytes());
    }
}

fn bytes(hash: &mut blake3::Hasher, value: &[u8]) {
    hash.update(&(value.len() as u64).to_le_bytes());
    hash.update(value);
}

pub fn object_key(
    dxil: &[u8],
    params: &[RootParam],
    samplers: &[StaticSampler],
    inputs: &[VertexInput<'_>],
) -> blake3::Hash {
    object_key_with_options(dxil, params, samplers, inputs, super::converter_fingerprint().as_bytes())
}

fn object_key_with_options(
    dxil: &[u8],
    params: &[RootParam],
    samplers: &[StaticSampler],
    inputs: &[VertexInput<'_>],
    options: &[u8; 32],
) -> blake3::Hash {
    let mut hash = key(Stage::Vertex, dxil, options);
    words(&mut hash, [params.len() as u32]);
    for &param in params {
        let p = RawParam::from(param);
        words(
            &mut hash,
            [p.kind, p.shader_register, p.space, p.num_32bit_values],
        );
    }
    words(&mut hash, [samplers.len() as u32]);
    for s in samplers {
        words(
            &mut hash,
            [
                s.filter,
                s.address_u,
                s.address_v,
                s.address_w,
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison_func,
                s.border_color,
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
                s.shader_register,
                s.register_space,
            ],
        );
    }
    words(&mut hash, [inputs.len() as u32]);
    for i in inputs {
        bytes(&mut hash, i.semantic.as_bytes());
        words(
            &mut hash,
            [
                i.semantic_index,
                i.format,
                i.slot,
                i.offset,
                u32::from(i.instance_step_rate.is_some()),
                i.instance_step_rate.unwrap_or(0),
            ],
        );
    }
    hash.finalize()
}

/// The rectangle GS has an empty root signature. The object output size
/// selects the linked draw configuration carried by the mesh record.
pub fn mesh_key(dxil: &[u8], vertex_output_size: u32) -> blake3::Hash {
    let mut hash = key(Stage::Geometry, dxil, super::converter_fingerprint().as_bytes());
    words(&mut hash, [vertex_output_size]);
    hash.finalize()
}

const OBJECT: u8 = 1;
const MESH: u8 = 2;

fn encode(tag: u8, fields: &[u32], stage_in: &[u8], shader: &Converted) -> Vec<u8> {
    let shader = shader.to_bytes();
    let mut out =
        Vec::with_capacity(MAGIC.len() + 32 + 1 + fields.len() * 4 + stage_in.len() + shader.len());
    out.extend_from_slice(MAGIC);
    let checksum_start = out.len();
    out.extend_from_slice(&[0; 32]);
    let body_start = out.len();
    out.push(tag);
    for value in fields {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(stage_in);
    out.extend_from_slice(&shader);
    let checksum = blake3::hash(&out[body_start..]);
    out[checksum_start..body_start].copy_from_slice(checksum.as_bytes());
    out
}

fn body(bytes: &[u8], tag: u8) -> Option<&[u8]> {
    let (checksum, body) = bytes.strip_prefix(MAGIC)?.split_at_checked(32)?;
    if checksum != blake3::hash(body).as_bytes() {
        return None;
    }
    body.strip_prefix(&[tag])
}

fn word(bytes: &mut &[u8]) -> Option<u32> {
    let (head, tail) = bytes.split_at_checked(4)?;
    *bytes = tail;
    Some(u32::from_le_bytes(head.try_into().ok()?))
}

fn shader(bytes: &[u8]) -> Option<Converted> {
    let shader = Converted::from_bytes(bytes)?;
    (!shader.metallib.is_empty() && !shader.entry.is_empty()).then_some(shader)
}

impl ConvertedGeometryVertex {
    pub fn to_bytes(&self) -> Vec<u8> {
        encode(
            OBJECT,
            &[self.vertex_output_size, self.shader.stage_in.len() as u32],
            &self.shader.stage_in,
            &self.shader.shader,
        )
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut body = body(bytes, OBJECT)?;
        let vertex_output_size = word(&mut body)?;
        let stage_in_len = word(&mut body)? as usize;
        if vertex_output_size == 0 || stage_in_len == 0 {
            return None;
        }
        let (stage_in, converted) = body.split_at_checked(stage_in_len)?;
        let shader = ConvertedVertex {
            shader: shader(converted)?,
            stage_in: stage_in.to_vec(),
        };
        Some(Self {
            shader,
            vertex_output_size,
        })
    }
}

impl ConvertedGeometry {
    pub fn to_bytes(&self) -> Vec<u8> {
        encode(
            MESH,
            &[
                self.config.vertex_output_size,
                self.config.max_input_primitives,
                self.config.max_payload_size,
            ],
            &[],
            &self.shader,
        )
    }

    pub fn from_bytes(bytes: &[u8], vertex_output_size: u32) -> Option<Self> {
        let mut body = body(bytes, MESH)?;
        let config = GeometryConfig {
            vertex_output_size: word(&mut body)?,
            max_input_primitives: word(&mut body)?,
            max_payload_size: word(&mut body)?,
        };
        if config.vertex_output_size != vertex_output_size {
            return None;
        }
        config.object_vertex_stride()?;
        Some(Self {
            shader: shader(body)?,
            config,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Location, ResourceType, TopLevel};

    fn converted(entry: &str) -> Converted {
        Converted {
            metallib: vec![1, 2, 3, 4],
            entry: entry.into(),
            threadgroup: [8, 2, 1],
            top_level: TopLevel::new(
                vec![Location {
                    kind: ResourceType::Constant,
                    space: 1,
                    slot: 2,
                    offset: 0,
                    size: 8,
                }],
                8,
            ),
            needs_draw_params: true,
            payload_memory_length: 128,
            vertex_inputs: vec![super::super::VertexInputInfo {
                name: "POSITION".into(),
                attribute_index: 1,
            }],
        }
    }

    fn object() -> ConvertedGeometryVertex {
        ConvertedGeometryVertex {
            shader: ConvertedVertex {
                shader: converted("object"),
                stage_in: vec![9, 8, 7],
            },
            vertex_output_size: 16,
        }
    }

    fn mesh() -> ConvertedGeometry {
        ConvertedGeometry {
            shader: converted("mesh"),
            config: GeometryConfig {
                vertex_output_size: 16,
                max_input_primitives: 8,
                max_payload_size: 4096,
            },
        }
    }

    #[test]
    fn object_round_trip_preserves_stage_in_and_reflection() {
        let expected = object();
        let entry = ConvertedGeometryVertex::from_bytes(&expected.to_bytes()).unwrap();
        assert_eq!(entry.vertex_output_size, 16);
        assert_eq!(entry.shader.stage_in, [9, 8, 7]);
        assert_eq!(
            entry.shader.shader.to_bytes(),
            expected.shader.shader.to_bytes()
        );
    }

    #[test]
    fn mesh_round_trip_validates_the_linked_object() {
        let expected = mesh();
        let bytes = expected.to_bytes();
        let entry = ConvertedGeometry::from_bytes(&bytes, 16).unwrap();
        assert_eq!(entry.shader.to_bytes(), expected.shader.to_bytes());
        assert_eq!(entry.config.max_input_primitives, 8);
        assert_eq!(entry.config.max_payload_size, 4096);
        assert!(ConvertedGeometry::from_bytes(&bytes, 32).is_none());
        let mut invalid = mesh();
        invalid.config.max_payload_size = 0;
        assert!(ConvertedGeometry::from_bytes(&invalid.to_bytes(), 16).is_none());
    }

    #[test]
    fn rejects_wrong_versions_record_types_and_corrupted_bytes() {
        let encoded = object().to_bytes();
        assert!(ConvertedGeometry::from_bytes(&encoded, 16).is_none());
        for end in 0..encoded.len() {
            assert!(ConvertedGeometryVertex::from_bytes(&encoded[..end]).is_none());
        }
        let mut wrong_version = encoded.clone();
        wrong_version[7] = b'2';
        assert!(ConvertedGeometryVertex::from_bytes(&wrong_version).is_none());

        let mut corrupt = encoded;
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(ConvertedGeometryVertex::from_bytes(&corrupt).is_none());
    }

    #[test]
    fn keys_cover_converter_options_and_ordered_inputs() {
        let first = VertexInput {
            semantic: "POSITION",
            semantic_index: 0,
            format: 1,
            slot: 0,
            offset: 0,
            instance_step_rate: None,
        };
        let second = VertexInput {
            semantic: "COLOR",
            offset: 16,
            ..first
        };
        let object = |inputs: &[VertexInput<'_>], options| {
            object_key_with_options(b"VS", &[], &[], inputs, options)
        };
        let original = object(&[first, second], &[1; 32]);
        for inputs in [
            [second, first],
            [
                first,
                VertexInput {
                    offset: 20,
                    ..second
                },
            ],
            [
                VertexInput {
                    instance_step_rate: Some(0),
                    ..first
                },
                second,
            ],
        ] {
            assert_ne!(original, object(&inputs, &[1; 32]));
        }
        assert_ne!(original, object(&[first, second], &[2; 32]));
        let original = object_key(b"VS", &[], &[], &[first, second]);
        assert_ne!(
            original,
            object_key(
                b"VS",
                &[RootParam::Cbv {
                    register: 0,
                    space: 0
                }],
                &[],
                &[first, second]
            )
        );
        let sampler = StaticSampler::default();
        assert_ne!(
            original,
            object_key(b"VS", &[], &[sampler], &[first, second])
        );
        assert_ne!(
            object_key(b"VS", &[], &[sampler], &[first, second]),
            object_key(
                b"VS",
                &[],
                &[StaticSampler {
                    mip_lod_bias: -0.0,
                    ..sampler
                }],
                &[first, second]
            ),
        );
        assert_ne!(mesh_key(b"GS", 16), mesh_key(b"GS", 32));
        assert_ne!(mesh_key(b"GS", 16), mesh_key(b"other GS", 16));
    }
}
